"""
Этап пайплайна - Stage.GENERATE_CANDIDATES_CONTENT_PREPARE - подготовка данных для генерации кандидатов контентных рекомендаций на основе профиля пользователя

Алгоритм работы:
- формирование профилей всех пользователей - векторное представление взвешенного разложения иерархических категорий объектов пользователя
    - для вычисления необходимо сформировать вектора всех объектов на текущем временном окне, включая неактуальные на текущую дату
    - профиль формируется на основе истории взаимодействия с рейтингами для взвешивания со всеми объектами 
    - далее профиль для каждого пользователя объединяется с векторами категорий, нормируется и усредняется
    
    - [Важно] во время вычисления профиля пользователя логируются объекты без актуальной категории в истории пользователя - они исключаются из расчета
        - такие объекты свидетельствую о наличии ошибки в данных
        - очистка на начальном этапе пайплайна не выполняется, для того чтобы насытить персональные рекомендации (implicit ALS) максимальным количеством информации
           
- отбор и подготовка векторов объектов для дальнейшего вычисления косинусного сходства с профилем пользователя
    - отбор должен происходить только на актуальных объектах каталога (чтобы в рекомендации не попали отсутсвующие объекты)
    - выполняется фильтровация по актуальному продуктовому каталоге
 

Результирующие файлы:
- user_category_profile_df - [новый] датасет с рассчитанными пользовательскими профилями
- user_profile_itemid_encoder - [новый] кодировщик itemid, на котором была сформирована матрица item2category для пользовательского профиля
- items2category_available_csr - [новый] матрица разложения items2category на актуальном продуктовом каталоге для поиска ближайших к пользовательским профилям
- category_itemid_available_encoder - [новый] кодировщик itemid, на котором была сформирована матрица items2category_available

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_content - хранение контентных рекомендаций
                - /v_2015.xx.xx - хранилище для запусков в дату xxx
"""

from datetime import date, timedelta
import pandas as pd
from scipy import sparse
from typing import Tuple


# local imports
import model_utils
from pipeline.dags.utils import logging_config, pipeline_utils
from pipeline.dags.utils.pipeline_utils import Stage, DatasetName

######## Logging setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.FILTER_CANDIDATES_ALS
CURRENT_STAGE = Stage.GENERATE_CANDIDATES_CONTENT_PREPARE

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # 1 - формируем профиль пользователя по категориям согласно его истории взаимодействия с объектами (время 5-6 мин)
    user_profile_df, user_profile_itemid_encoder = make_user_category_profile(current_date)
    
    # 2 - формируем матрицу разложения объектов по категориям с фильтрацией только доступных объектов из каталога
    items2category_available_csr, items2category_available_itemid_encoder = make_items2category_available_items(current_date)

    #########
    # сохраним результаты
    pipeline_utils.data_save_dataset(CURRENT_STAGE, user_profile_df, DatasetName.USER_CATEGORY_PROFILE, current_date)
    pipeline_utils.data_save_id_encoder(CURRENT_STAGE, user_profile_itemid_encoder, 'user_profile_itemid_encoder', current_date)

    pipeline_utils.data_save_csr_matrix(CURRENT_STAGE, items2category_available_csr, 'items2category_available_csr', current_date)
    pipeline_utils.data_save_id_encoder(CURRENT_STAGE, items2category_available_itemid_encoder, 'category_itemid_available_encoder', current_date)

def make_user_category_profile(current_date: date) -> Tuple[pd.DataFrame, dict]:
    '''
    Формирование профиля пользователя по его категориям:
    - для каждого пользователя и истории его объектов, считаем усредненный вектор категорий, взвешенный на значение рейтинга

    Время работы около 7 минут.

    Return
        - user_category_profile_df - датасет профиля категорий пользователя ['userid', 'category_vector']    
        - itemid_encoder - кодировщик itemid, для обратного поиска itemid из матрицы items2category_csr
    '''
    log.debug('make_user_category_profile()')

    # 1 - формируем матрицу разложения объектов по категориям (по всем объектам, включая неактуальные)
    # загрузим категории объектов
    items_category_df = get_item_category_df(current_date)
    items2category_csr, itemid_encoder = make_items2category_csr_matrix(current_date, items_category_df)
    
    # 2 - формируем матрицу рейтингов объектов по истории пользователей
    events_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.EVENT, current_date)
    events_train, _ = model_utils.event_train_test_split_window(events_df, pipeline_utils.calc_train_test_split_back_date(current_date))
    user_item_ratings = model_utils.calc_user_item_ratings(events_train)

    # дополняем кодирование itemid кодировщиком, который закодировал объекты для категорий
    user_item_ratings['itemid_enc'] = user_item_ratings['itemid'].map(itemid_encoder)
    log.debug(f'user_item_ratings size = {user_item_ratings.shape[0]:,}')

    # проверка целостности - все ли объекты в истории имеют категорию (закодированы кодировщиком от категорий объектов)
    # возможно есть битые объекты, у которых не установлена категория?
    # если есть - то их надо будет почистить 
    check_items_without_category = user_item_ratings['itemid_enc'].isna().sum()
    if check_items_without_category > 0:
        log.warning(f'user_item_ratings - items_without_category size = {check_items_without_category} - check for items in events without actual category')
        log.warning(f'first 5 rows for debugging:\n {user_item_ratings[user_item_ratings["itemid_enc"].isna()].head(5)}')

        # убираем эти записи
        user_item_ratings = user_item_ratings.dropna(subset=['itemid_enc'])
        log.debug(f'user_item_ratings cleaned size = {user_item_ratings.shape[0]:,}')

    # расчет профиля по всем пользователям - 5.5 мин
    log.debug('start all users profile calculation ..')

    user_profile_vectors = (user_item_ratings
        .groupby('userid')[['rating', 'itemid_enc']]
        .apply(lambda user_items: model_utils.calc_user_cat_profile(user_items, items2category_csr))
    )
    log.debug(f'done user_profile calculation - size = {user_profile_vectors.shape[0]:,}')

    user_profile_df = user_profile_vectors.reset_index()
    user_profile_df.columns = ['userid', 'category_vector']    

    return user_profile_df, itemid_encoder

def make_items2category_csr_matrix(current_date: date, items_category: pd.DataFrame) -> Tuple[sparse.csr_matrix, dict]:
    '''
    Формирование (разреженной) матрицы разложения объектов по иерархическим категориям

    Return
        - items2category_csr
        - itemid_encoder
    '''
    log.debug(f'make_items2category_csr_matrix() - items_category size = {items_category.shape[0]:,}')
    
    # 1 - подготовим кодированные, разложенные по коэффициентам, нормированные вектора категорий
    # загрузим подготовленный датасет с разложенными категориями
    category_levels_ohe = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.CATEGORY_LEVEL_OHE, current_date)
    
    # 2 - выполним взвешивание по уровням и нормирование
    category_levels_ohe_decay_norm = model_utils.make_categories_levels_ohe_norm_decay(category_levels_ohe)

    # 3 - соединим полученные вектора категорий с объектами, чтобы сформировать векторное представление объектов item2category
    # дополним полученное разложение категорий к объектам 
    items_category_ohe_decay = items_category.merge(category_levels_ohe_decay_norm, on='categoryid', how='inner')
    log.debug(f'items_category_ohe_decay size = {items_category_ohe_decay.shape[0]:,}')

    # 4 - подготовим кодировщики для разреженной матрицы items2category
    itemid_encoder, _ = model_utils.make_id_encoders(items_category_ohe_decay['itemid'])
    log.debug(f'itemid encoder for category items2category size = {len(itemid_encoder):,}')
    
    # 5 - сформируем разреженную матрицу item2category - преобразуем pandas-матрицу в scipy csr-разреженную
    items2category_csr = (items_category_ohe_decay
                        .drop(columns=['itemid', 'categoryid'])
                        .astype(pd.SparseDtype(dtype=float, fill_value=0.0))
                        .sparse.to_coo()
                        .tocsr()
    )
    log.debug(f'items2category_csr size = {len(itemid_encoder):,}')

    return items2category_csr, itemid_encoder


def get_item_category_df(current_date: date) -> pd.DataFrame:
    '''
    Выполняет операции для подготовки датасета категорий объектов:
    - загрузка подготовленного датасета категорий объектов
    - отсечение значений в соответсвии с датой разделения train-test
    - исключение всех исторических значений, чтобы остались только актуальные значения
    
    '''
    log.debug('get_item_category_df()')

    item_category_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATEGORY, current_date)
    split_date = pipeline_utils.calc_train_test_split_back_date(current_date)

    item_category_df = item_category_df[item_category_df['timestamp'] < pd.to_datetime(split_date)] 
    log.debug(f'item_category_df on split date ({split_date}) size = {item_category_df.shape[0]:,}')

    # 2 - оставим только последние актуальные значения категории
    item_category_df = (item_category_df
        .sort_values(by=['itemid', 'timestamp'], ascending=(True, True)) 
        .groupby(by=['itemid']) 
        .tail(1) # берем последнее значение
        .reset_index() 
        [['itemid', 'categoryid']]
    )
    log.debug(f'item_category_df for actual category size = {item_category_df.shape[0]:,}')

    return item_category_df

def make_items2category_available_items(current_date: date) -> Tuple[sparse.csr_matrix, dict]:
    ''' 
    Формирование векторов разложения объектов по категориям и фильтрация только доступными объектами из каталога
    
    Return
        - items2category_available_csr - матрица разложения объектов, только доступные объекты из каталога
        - itemid_encoder - itemid кодировщик для матрицы
    '''
    log.debug('make_items2category_available_items()')

    # загрузим актуальный каталог
    item_catalog = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATALOG, current_date)
    
    # подготовим актуальные категории объектов
    item_category = get_item_category_df(current_date)
    
    # фильтруем только актуальными объектами
    item_category_available = item_category[item_category['itemid'].isin(set(item_catalog['itemid'])) ]

    # создаем матрицу items2category_available_csr на доступных объектах
    items2category_available_csr, itemid_encoder = make_items2category_csr_matrix(current_date, item_category_available)

    return items2category_available_csr, itemid_encoder
