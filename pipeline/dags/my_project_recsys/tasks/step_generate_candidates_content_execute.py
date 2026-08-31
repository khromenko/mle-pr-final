"""
Этап пайплайна - Stage.GENERATE_CANDIDATES_CONTENT_EXECUTE - расчет рекомендаций для пользователей на основе близости профиля пользователя и актуальных векторов объектов

Алгоритм работы:
- вычисление близких объектов для пользовательских профилей выполняется с использованием библиотеки faiss:
    - faiss позволяет сначала построить индекс близости объектов, разбить их на кластеры и затем осуществлять поиск похожих по этим кластерам, что существенно ускоряет вычисления

Результирующие файлы:
- content_recommendations - [новый] сгенерированные рекомендации (кандидаты)

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_content - хранение контентных рекомендаций 
                - /v_2015.xx.xx - хранилище для запусков в дату xxx
"""

import numpy as np
from datetime import date, timedelta
import pandas as pd
from scipy import sparse
from typing import Tuple
import time
import faiss

# local imports
from my_project_recsys.utils import pipeline_utils, logging_config
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.GENERATE_CANDIDATES_CONTENT_PREPARE
CURRENT_STAGE = Stage.GENERATE_CANDIDATES_CONTENT_EXECUTE

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    items2category_csr = pipeline_utils.data_load_csr_matrix(CURRENT_STAGE, 'items2category_available_csr', current_date)
    
    itemid_encoder, itemid_reverse_encoder = pipeline_utils.data_load_id_encoder(CURRENT_STAGE,  'category_itemid_available_encoder', current_date)

    # формируем индекс
    index = create_index(items2category_csr)

    # запускаем расчет
    user_profile_df = pipeline_utils.data_load_dataset(CURRENT_STAGE, DatasetName.USER_CATEGORY_PROFILE, current_date)

    item_indices, item_scores = calculate_similar_items(index, user_profile_df)

    # оформляет результат в виде датасета
    content_recommendations = make_result_dataset(item_indices, item_scores, itemid_reverse_encoder, user_profile_df)

    # сохраним результаты
    pipeline_utils.data_save_dataset(CURRENT_STAGE, content_recommendations, DatasetName.CONTENT_RECOMMENDATIONS, current_date)
    
def create_index(items2category_csr: sparse.csr_matrix) -> faiss.IndexIVFFlat:
    '''
    Создание индекса (inner product - для вычисления косинусной близости) для items2category матрицы
    '''
    log.debug(f'create_index() items2category_csr size = {items2category_csr.shape[0]:,}')

    start_time = time.time()

    # зададим возможность многопоточности - 4 ядра CPU на ВМ
    faiss.omp_set_num_threads(4) 
    # [REVIEW] - Можно лучше - Жестко задано количество потоков. Лучше вынести в переменную окружения.

    # 1 - подготовка индекса элементов (items)
    # приведение к dense-массивам явно требуется для faiss
    items2category_dense = np.ascontiguousarray(items2category_csr.toarray().astype('float32'))

    # 2 - нормализация векторов (тогда косинусная близость становится матричным произведением)
    faiss.normalize_L2(items2category_dense)

    dimensions = items2category_dense.shape[1] # 1669

    # 3 - создание индекса IVFFlat
    # задаем параметры кластеризации
    # количество корзин
    n_list = 900 # рекомендуется задавать количество как 4 * sqrt(N) = 4 * sqrt(48.000) = 876
    # создаем квантизатор для распределения объектов по корзинам
    quantizer = faiss.IndexFlatIP(dimensions)
    index = faiss.IndexIVFFlat(quantizer, dimensions, n_list, faiss.METRIC_INNER_PRODUCT)
    # [REVIEW] - Отлично - Верно

    # ограничиваем количество итераций на кластеризацию до 5 (вместо 20)
    # для малого объема объектов этот параметр можно и оставить по умолчанию 20
    index.cp.niter = 5

    # ограничиваем выборку для обучения - для 4000 кластеров достаточно 900 * 39 > 35.000 строк
    # в целом у нас и так каталог на 48.000 записей, поэтому это сэмплирование можно и отключить .. но пока оставим для универсальности
    n_items_sample = 40000

    rnd_indices = np.random.choice(items2category_dense.shape[0], size=n_items_sample, replace=False)
    items_train_set = np.ascontiguousarray(items2category_dense[rnd_indices])

    # обучение индекса - займет 18 сек
    log.debug('start index train')
    
    index.train(items_train_set)

    log.debug(f'done index train - {(time.time()-start_time):.0f} sec')

    log.debug('add items to index')
    start_time = time.time()

    # добавление индекса - займет 22 sec
    index.add(items2category_dense)

    # nprobe - сколько соседних кластеров проверять: 1 - быстро, но точность ниже, 64 - оптимально - быстро и 99% точности
    index.nprobe = 64

    log.debug(f'done add index - rows added = {index.ntotal}, total time = {(time.time()-start_time):.0f} sec')

    return index

def calculate_similar_items(index: faiss.IndexIVFFlat, user_profile_df: pd.DataFrame) -> Tuple[list, list]:
    '''
    Расчет ближайших топ-100 объектов для матрицы профилей пользователя по построенному индексу.

    Занимает примерно 10 минут для базы из 850.000 пользователей.

    Return 
        - indices - индексы найденных объектов
        - scores - оценки близости
    '''
    log.debug(f'calculate_similar_items()')
    start_time = time.time()

    # параметры генерации
    top_n = 100
    user_batch_size = 50000 # for memory optimization 

    # ограничим для тестирования размер пользователей
    #users_sample = 1000
    users = np.ascontiguousarray(
                np.vstack(user_profile_df['category_vector']) #.head(users_sample))
            )
    # списки для сбора результатов
    all_distances = []
    all_indices = []

    num_users = users.shape[0]
    log.debug(f'start search - total user rows = {num_users:,}')

    # запуска расчета по пользователям пачками    
    for i in range(0, num_users, user_batch_size):
        search_time = time.time()
        log.debug(f'bacth num: {i}')

        # отбор пачки
        user_batch = users[i:i + user_batch_size]
        
        # нормализация
        faiss.normalize_L2(user_batch)

        # поиск топ-n похожих объектов
        distances, indices = index.search(user_batch, top_n)

        all_distances.append(distances)
        all_indices.append(indices)

        batch_time = time.time() - search_time
        log.debug(f'time spent: {batch_time:.2f} сек')

    # объединение результата
    final_distances = np.vstack(all_distances)
    final_indices = np.vstack(all_indices)

    total_time = time.time() - start_time

    log.debug(f'Расчет завершен, размер матрица индексов - {final_indices.shape}, дистанций - {final_distances.shape}')

    log.debug(f'Затраченное время: {total_time:.2f} сек')
    log.debug(f'Реальная скорость: {(num_users / total_time):.0f} пользователей/сек')    

    return final_indices, final_distances

def make_result_dataset(item_indices: list, item_scores: list, item_id_reverse_encoder, user_profile_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Формирует результат вычисления ближайших объектов в табличую форму рекомендаций

    Return 
        - dataset - [userid, itemid, score]
    '''
    log.debug('make_result_dataset()')
    
    # оптимизация кодировщика в виде быстрого поиска по массиву
    item_reverse_encoder_array = convert_id_reverse_encoder(item_id_reverse_encoder)
    
    # получаем изначальные идентификаторы объектов
    item_ids = item_reverse_encoder_array[item_indices]

    # пользователи
    user_ids = user_profile_df['userid']

    content_recommendations = pd.DataFrame({
        'userid': user_ids,
        'itemid': list(item_ids), 
        'score': list(item_scores)
        }) 

    content_recommendations = content_recommendations.explode(['itemid', 'score'], ignore_index=True)

    # очистка пустых рекомендаций
    content_recommendations.dropna(subset=['itemid'], inplace=True)

    content_recommendations = content_recommendations.astype({
            'userid': 'int32',
            'itemid': 'int32',
            'score': 'float32'
        }) \
        .reset_index(drop=True)

    log.debug(f"content_recommendations size: {content_recommendations.shape[0]:,}")

    return content_recommendations


def convert_id_reverse_encoder(item_id_reverse_encoder: dict) -> np.ndarray:
    '''
    Оптимизация кодировщика для быстрого поиска по массиву вместо словаря.

    Позволит выполнять конвертацию напрямую - reverse_encoder[item_indices]    
    '''
    log.debug('make_result_dataset()')

    item_max_indx = max(item_id_reverse_encoder.keys())
    item_reverse_encoder_array = np.empty(item_max_indx + 1, dtype=object)
    for k, v in item_id_reverse_encoder.items():
        item_reverse_encoder_array[k] = v    

    return item_reverse_encoder_array