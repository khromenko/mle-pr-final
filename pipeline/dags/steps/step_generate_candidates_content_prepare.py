"""
Этап пайплайна - Stage.GENERATE_CANDIDATES_CONTENT_PREPARE - подготовка данных для генерации кандидатов контентных рекомендаций на основе профиля пользователя

Алгоритм работы:
- формируем профиль пользователя - векторное представление взвешенного разложения иерархических категорий объектов пользователя
    - профиль формируется на основе взаимодействия со всеми объектами, в том числе неактуальными на данный момент для усреднения по категориям
- вычисление косинусного сходства профиля пользователя со всеми доступными объектами в каталоге и отбор топ-100 ближайших (похожих)
    - разложение всех объектов по категориям выполнено на этапе Stage.TRANSFORM
    - необходимо убедиться (или выполнить фильтровацию), что поиск ближайших объектов выполняется на актуальном продуктовом каталоге
 
Результирующие файлы:
-  - [новый] сгенерированные кандидаты (без фильтрации)

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_als - хранение рекомендаций ALS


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
CURRENT_STAGE = Stage.GENERATE_CANDIDATES_CONTENT

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # 1 - формируем матрицу разложения объектов по категориям
    items2category_csr, cat_item_encoder, items_category = make_items2category_csr_matrix(current_date)
    
    log.debug(f'items2category_csr shape = {items2category_csr.shape}')

    # 2 - формируем профиль пользователя по категориям согласно его истории взаимодействия с объектами (время 5-6 мин)
    user_cat_profile_df = make_user_category_profile(current_date, cat_item_encoder, items2category_csr)
    
    # - и далее по этой матрице, для каждого пользователя вычисляем косинусную близость - это и будут рекомендации в порядке убывания значения этого расстояния (user2categories x item2categories)

    # 3 - Фильтрация только доступных объектов из каталога
    #- необходимо ограничить поиск похожих объектов только среди доступных объектов
    #- поэтому матрицу items2category_csr для поиска косинусного сходства надо отфильтровать

    items2category_available_csr, cat_item_available_encoder = filter_item_category_available_items(current_date, cat_item_encoder, items_category)

    #########
    # сохраним результаты
    pipeline_utils.data_save_dataset(CURRENT_STAGE, user_cat_profile_df, DatasetName.USER_CATEGORY_PROFILE, current_date)
                                     
    pipeline_utils.data_save_csr_matrix(CURRENT_STAGE, items2category_available_csr, 'items2category_available_csr', current_date)

    pipeline_utils.data_save_id_encoder(CURRENT_STAGE, cat_item_available_encoder, 'category_item_available_encoder', current_date)
    
def get_item_category(current_date: date) -> pd.DataFrame:
    '''
    Выполняет операции для подготовки датасета категорий объектов:
    - загрузка подготовленного датасета категорий объектов
    - отсечение значений в соответсвии с датой разделения train-test
    - исключение всех исторических значений, чтобы остались только актуальные значения
    
    '''
    log.debug('get_item_category()')

    item_category_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATEGORY, current_date)
    split_date = pipeline_utils.calc_train_test_split_back_date(current_date)

    item_category_df = item_category_df[item_category_df['timestamp'] < split_date]        

    # 2 - оставим только последние актуальные значения категории
    item_category_df = (item_category_df
        .sort_values(by=['itemid', 'timestamp'], ascending=(True, True)) 
        .groupby(by=['itemid']) 
        .tail(1) # берем последнее значение
        .reset_index() 
        [['itemid', 'categoryid']]
    )
    return item_category_df

def make_items2category_csr_matrix(current_date: date) -> Tuple[sparse.csr_matrix, dict, pd.DataFrame]:
    '''
    Формирование (разреженной) матрицы разложения объектов по иерархическим категориям
    '''

    # 1 - загрузим категории объектов и дополнительно отсечем значения в соответсвии с датой разделения train-test
    items_category = get_item_category(current_date)
    
    log.debug(f'items_category size = {items_category.shape[0]:,}')

    # 2 - подготовим кодированные, разложенные по коэффициентам, нормированные вектора категорий
    # загрузим подготовленный датасет с разложенными категориями
    category_levels_ohe = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.CATEGORY_LEVEL_OHE, current_date)
    
    # выполним взвешивание по уровням и нормирование
    category_levels_ohe_decay_norm = model_utils.make_categories_levels_ohe_norm_decay(category_levels_ohe)

    # 3 - соединим полученные вектора категорий с объектами, чтобы сформировать векторное представление объектов item2category
    # дополним полученное разложение категорий к объектам 
    items_category_ohe_decay = items_category.merge(category_levels_ohe_decay_norm, on='categoryid')
    
    #4 - подготовим кодировщики для разреженной матрицы items2category
    cat_item_encoder, cat_item_reverse_encoder = model_utils.make_id_encoders(items_category_ohe_decay['itemid'])

    log.debug(f'category items mapping size = {len(cat_item_encoder)}')
    
    # 5 - сформируем разреженную матрицу item2category - преобразуем pandas-матрицу в scipy csr-разреженную
    items2category_csr = (items_category_ohe_decay
                        .drop(columns=['itemid', 'categoryid'])
                        .astype(pd.SparseDtype(dtype=float, fill_value=0.0))
                        .sparse.to_coo()
                        .tocsr()
    )
    return items2category_csr, cat_item_encoder, items_category

def make_user_category_profile(current_date: date, cat_item_encoder: dict, items2category_csr: sparse.csr_matrix):
    '''
    Формирование профиля пользователя по его категориям:
    - для каждого пользователя и истории его объектов, считаем усредненный вектор категорий, взвешенный на значение рейтинга
    - в результате строим разреженную матрицу user2categories    
    '''

    # матрица рейтингов объектов по пользователям
    events_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.EVENT, current_date)
    events_train, events_test = model_utils.event_train_test_split_window(events_df, pipeline_utils.calc_train_test_split_back_date())
    user_item_ratings = model_utils.calc_user_item_ratings(events_train)

    # дополняем кодирование itemid кодировщиком, который закодировал объекты для категорий
    user_item_ratings['itemid_enc'] = user_item_ratings['itemid'].map(cat_item_encoder)
    
    # проверка, что все записи закодированы кодировщиком от категорий объектов
    check_items_without_category = user_item_ratings['itemid_enc'].isna().sum()
    if check_items_without_category > 0:
        log.warning(f'items_without_category size = {check_items_without_category} - check data for inconsistency')

    # расчет профиля по всем пользователям - 5.5 мин
    user_profile_vectors = (user_item_ratings
        .groupby('userid')[['rating', 'itemid_enc']]
        .apply(lambda user_items: model_utils.calc_user_cat_profile(user_items, items2category_csr))
    )
    
    user_cat_profile_df = user_profile_vectors.reset_index()
    user_cat_profile_df.columns = ['userid', 'category_vector']    

    return user_cat_profile_df

def filter_item_category_available_items(current_date: date, cat_item_encoder: dict, item_category: pd.DataFrame) -> sparse.csr_matrix:
    ''' 
    Фильтрация только доступных объектов из каталога
    - необходимо ограничить поиск похожих объектов только среди доступных объектов
    - поэтому матрицу items2category_csr для поиска косинусного сходства надо отфильтровать
    '''
    log.debug('filter_item_category_available_items()')

    # загрузим актуальный каталог
    item_catalog = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATALOG, current_date)

    # добавим закодированный itemid для дальнейшей фильтрации матрицы items2category_csr
    item_catalog['itemid_enc'] = item_catalog['itemid'].map(cat_item_encoder)

    # очистим объекты, у которых не установлена категория на дату разделения 
    # - это в целом некая ошибка с этими объектами
    check_item_catalog_without_category = item_catalog['itemid_enc'].isna().sum()
    if check_item_catalog_without_category > 0:
        log.warning(f'check_item_catalog_without_category = {check_item_catalog_without_category} - check data for inconsistency')
        
        item_catalog = item_catalog[item_catalog['itemid_enc'].notna()]
        item_catalog['itemid_enc'] = item_catalog['itemid_enc'].astype('int')
        
    # просто так отфильтровать матрицу объектов items2category_csr не получится, так как будет потерена индексация и связь с cat_item_encoder
    # - поэтому правильнее пересоздать матрицу заново на изначально очищенных объектах

    # фильтруем только актуальными объектами
    item_category_available = item_category[item_category['itemid'].isin(set(item_catalog['itemid'])) ]

    # загружаем разложение категорий по иерархии
    category_levels_ohe = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.CATEGORY_LEVEL_OHE, current_date)

    # выполняем взвешивание по уровням и нормирование
    category_levels_ohe_decay_norm = model_utils.make_categories_levels_ohe_norm_decay(category_levels_ohe)

    # объединям объект с разложением категорий
    items_category_available_ohe_decay = item_category_available.merge(category_levels_ohe_decay_norm, on='categoryid')
    items_category_available_ohe_decay

    log.debug(f'items_category_available_ohe_decay size = {items_category_available_ohe_decay.shape[0]:,}')

    # формируем специальный кодировщик для актуальной матрицы
    cat_item_available_encoder, cat_item_available_reverse_encoder = model_utils.make_id_encoders(items_category_available_ohe_decay['itemid'])
    
    log.debug(f'cat_item_available_encoder size = {len(cat_item_available_encoder)}')

    # 4 - создаем новую матрицу items2category_available_csr
    items2category_available_csr = (items_category_available_ohe_decay
        .drop(columns=['itemid', 'categoryid'])
        .astype(pd.SparseDtype(dtype=float, fill_value=0.0))
        .sparse.to_coo()
        .tocsr()
    )
    log.debug(f'items2category_available_csr size = {items2category_available_csr.shape}')

    return items2category_available_csr, cat_item_available_encoder
