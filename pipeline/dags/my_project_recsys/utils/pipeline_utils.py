'''
Вспомогательные процедуры/методы для работы пайплайна
'''
import os
import pandas as pd
import polars as pl
import numpy as np
import json
from scipy import sparse
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Union, Tuple
from implicit.als import AlternatingLeastSquares
from catboost import CatBoostClassifier

# local imports
from my_project_recsys.utils import utils, model_utils, logging_config

log = logging_config.create_logger(__name__)

######## Common contstants 
RANDOM_STATE = 19
class Stage(Enum):
    '''
    Обозначение этапа пайплайна
    '''
    EXTRACT = 'EXTRACT'
    CLEAN = 'CLEAN'
    TRANSFORM = 'TRANSFORM'
    GENERATE_CANDIDATES_ALS = 'GENERATE_CANDIDATES_ALS'
    FILTER_CANDIDATES_ALS = 'FILTER_CANDIDATES_ALS'
    GENERATE_SIMILAR_ITEMS = 'GENERATE_SIMILAR_ITEMS'
    GENERATE_CANDIDATES_CONTENT_PREPARE = 'GENERATE_CANDIDATES_CONTENT_PREPARE'
    GENERATE_CANDIDATES_CONTENT_EXECUTE = 'GENERATE_CANDIDATES_CONTENT_EXECUTE'
    GENERATE_CANDIDATES_TOP_100_POPULAR = 'GENERATE_CANDIDATES_TOP_100_POPULAR'
    GENERATE_RANK_FEATURES = 'GENERATE_RANK_FEATURES'
    RANK_TRAIN = 'RANK_TRAIN'
    RANK_METRICS = 'RANK_METRICS'
    RANK_QUALITY_GATE = 'RANK_QUALITY_GATE'
    RANK_GENERATE = 'RANK_GENERATE'
    RELEASE_MODEL = 'RELEASE_MODEL'
    RELEASE_MLFLOW = 'RELEASE_MLFLOW'
            
class DatasetName(Enum):
    '''
    Обозначение названий файлов для хранения датасетов
    '''
    CATEGORY = 'category_df'
    CATEGORY_LEVEL = 'category_level_df'
    CATEGORY_LEVEL_OHE = 'category_level_ohe_df'
    
    ITEM_PROPERTIES = 'item_props_df'
    ITEM_CATEGORY = 'item_category_df'
    ITEM_CATEGORY_LEVEL = 'item_category_level_df'
    ITEM_CATALOG = 'item_catalog_df'

    EVENT = 'event_df'

    ALS_RECOMMENDATIONS_RAW = 'als_recommendations_raw'
    ALS_RECOMMENDATIONS = 'als_recommendations'
    SIMILAR_RECOMMENDATIONS = 'similar_recommendations'
    USER_CATEGORY_PROFILE = 'user_category_profile_df'
    CONTENT_RECOMMENDATIONS = 'content_recommendations'
    TOP_100_POPULAR_RECOMMENDATIONS = 'top_100_popular_recommendations'
    ITEMS_TOP_100_POPULAR = 'items_top_100_popular'

    FEATURES_FOR_RANK = 'features_for_rank'
    FEATURES_TO_SAMPLE = 'features_to_sample'

    CANDIDATES_RANKED = 'candidates_ranked'

    RECOMMENDATIONS_PERSONAL_DETAIL = 'recommendations_personal_detail'
    RECOMMENDATIONS_PERSONAL = 'recommendations_personal'

# признаки для ранжирования
rank_feature_cols = ['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']

def fake_schedule_get_current_run_date() -> date:
    '''
    Имитация текущей даты запуска.
    
    Не применять вместе с Airflow, только для локального тестирования
    '''
    return date(2015, 8, 26)

def fake_schedule_get_last_run_date() -> date:
    '''
    Имитация предыдущей дата выполнения пайплайна.
    
    Не применять вместе с Airflow, только для локального тестирования.
    '''
    return date(2015, 8, 16)

def schedule_check_next_run_interval(current_date: date, last_run_date: date, schedule_pipeline_days_delta: int) -> bool:
    '''
    Проверка что прошло ровно 10 дней, чтобы запустить новый пайплайн обучения
    '''
    days_past = (current_date - last_run_date).days
    log.debug(f'days_past = {days_past}')

    return days_past == schedule_pipeline_days_delta

def data_get_current_storage_directory(stage: Stage, current_date: date):
    '''
    Создание/проверка директории для хранения данных текущего запуска.
    Родительская директория задана переменной окружения ML_DATA_PATH_{Stage} (см .env-файл).
    Формат текущей директории - v_{current_date} (пример - v_2015-08-26)

    Если `current_date == None`, то формирование пути в корне директории
    '''

    parent = utils._get_path(f'ML_DATA_PATH_{stage.value}')
    if current_date != None:
        path = f'{parent}/v_{current_date.isoformat()}'
    else:
        path = parent

    os.makedirs(path, exist_ok=True)
    return path 

def data_save_dataset(stage: Stage, df: pd.DataFrame, name: Union[DatasetName, str], current_date: date):
    '''
    Сохранение файла датасета в локальное хранилище согласно текущей дате.
    Правила расположения и именования описаны в step_extract_new_data.
    '''

    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    if isinstance(name, DatasetName):
        name = name.value

    log.debug(f'[{name}] rows save = {df.shape[0]:,}')

    # сохраняем в parquet локально
    df.to_parquet(f'{path}/{name}.parquet')

def data_load_dataset(stage: Stage, name: Union[DatasetName, str], current_date: date) -> pd.DataFrame:
    '''
    Загрузка файла датасета из локального хранилища согласно текущей дате.
    Правила расположения и именования описаны в step_extract_new_data.
    '''
    log.debug(f'{name} loading ..')
    
    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    if isinstance(name, DatasetName):
        name = name.value
    
    # загружаем датасет из файла
    df = pd.read_parquet(f'{path}/{name}.parquet')    
    
    log.debug(f'[{name}] rows loaded = {df.shape[0]:,}')

    return df
    
def data_save_pl_dataset(stage: Stage, lf: pl.LazyFrame, name: Union[DatasetName, str], current_date: date):
    '''
    Сохранение файла polars датасета в локальное хранилище согласно текущей дате.
    '''
    log.debug(f'[{name}] save ..')

    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    if isinstance(name, DatasetName):
        name = name.value

    log.debug(f'[{name}] rows save = {lf.select(pl.len()).collect().item():,}')

    lf.sink_parquet(f'{path}/{name}.parquet')

def data_load_pl_dataset(stage: Stage, name: Union[DatasetName, str], current_date: date) -> pl.LazyFrame:
    '''
    Загрузка polars lazy датасета из локального хранилища согласно текущей дате.
    '''
    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    if isinstance(name, DatasetName):
        name = name.value

    lf = pl.scan_parquet(f'{path}/{name}.parquet')

    log.debug(f'[{name}] rows lazy loaded = {lf.select(pl.len()).collect().item():,}')

    return lf

def format_info_msg_delta_rows(comment, len_original, len_modified):
    '''
    Вывод в лог информации об изменении размера датасета для логирования
    '''
    log.debug(f'{comment} = {(len_original - len_modified):,}, ratio =  {100-100*len_modified/len_original:.2f}%')    

def calc_train_test_split_back_date(current_date: date) -> date:
    '''
    Возвращает дату разделения на train-test согласно регламенту 
        - 15 дней назад - начало тестового периода
        - еще 90 дней назад - начало обучающего периода
    '''
    split_delta = timedelta(days=15) 
    split_date = current_date - split_delta
    return split_date

def split_events(current_date: date, events_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Разделение данных на train/test.
    Временное окно на тестирование - 15 дней назад, на обучение - 90 дней назад от тестирования

    Return
        - events_train, events_test        
    '''
    # определяем дату разделения и разделяем выборки
    split_date = calc_train_test_split_back_date(current_date)

    events_train, events_test = model_utils.event_train_test_split_window(events_df, split_date)

    log.debug(f'events train/test split date = {split_date}')

    # визуальная проверка соотношения количества записей
    train_count, test_count = len(events_train), len(events_test)
    log.debug(f'train count = {train_count:,d}, test count = {test_count:,d}, train/test ratio {100*train_count/(train_count+test_count):.2f}%')

    log.debug(f'train start date = {events_train["date"].min()}, train end date = {events_train["date"].max()}')
    log.debug(f'test start date = {events_test["date"].min()}, test end date = {events_test["date"].max()}')      

    return events_train, events_test

def data_save_csr_matrix(stage: Stage, data_matrix_csr: sparse.csr_matrix, name, current_date: date):
    '''
    Сохранение файла датасета в локальное хранилище согласно текущей дате.
    '''
    path = data_get_current_storage_directory(stage, current_date)
    
    log.debug(f'[{name}] rows save = {data_matrix_csr.shape[0]:,}')

    sparse.save_npz(f'{path}/{name}.npz', data_matrix_csr)   

def data_load_csr_matrix(stage: Stage, name, current_date: date) -> sparse.csr_matrix:
    '''
    Загрузка файла датасета из локального хранилища согласно текущей дате.
    '''

    path = data_get_current_storage_directory(stage, current_date)
    data_matrix_csr = sparse.load_npz(f'{path}/{name}.npz').astype('float32')
    
    log.debug(f'{name} rows loaded = {data_matrix_csr.shape[0]:,}')

    return data_matrix_csr

def data_save_id_encoder(stage: Stage, id_encoder: dict, name, current_date: date):
    '''
    Сохранение id-кодировщика в виде json-файла в локальное хранилище согласно текущей дате.
    '''    

    path = data_get_current_storage_directory(stage, current_date)

    log.debug(f'[{name}] rows save = {len(id_encoder):,}')

    model_utils._dump_json(id_encoder, path, name)

def data_load_id_encoder(stage: Stage, name, current_date: date) -> Tuple[dict, dict]:
    '''
    Загрузка id-кодировщика из json-файла локального хранилища согласно текущей дате.
    '''    

    path = data_get_current_storage_directory(stage, current_date)
    
    id_encoder = model_utils._load_json(path, name)    
    
    # cast back to int from str
    id_encoder = {int(id): idx for id, idx in id_encoder.items()}
    
    # cast back to int from str
    id_reverse_encoder = {idx: id for id, idx in id_encoder.items()}
    
    log.debug(f'[{name}] rows loaded = {len(id_encoder):,}')

    return id_encoder, id_reverse_encoder


def model_save_als(stage: Stage, model_als: AlternatingLeastSquares, current_date: date):
    '''
    Сохранение обученной ALS-модели (наполненной латентными факторами) в файл `model_als.npz` в локальное хранилище согласно текущей дате.

    Важно - матрица user-2-items не хранится в модели.
    '''
    log.debug(f'model_save_als() model_als = {model_als}')

    path = data_get_current_storage_directory(stage, current_date)
    model_als.save(f'{path}/model_als.npz')

def model_load_als(stage: Stage, current_date: date) -> AlternatingLeastSquares:
    '''
    Загрузка обученной ALS-модели (наполненной латентыми факторами) из файла `model_als.npz` из в локального хранилища согласно текущей дате.

    Важно - матрица user-2-items не хранится в модели.
    '''

    path = data_get_current_storage_directory(stage, current_date)
    model_als = AlternatingLeastSquares().load(f'{path}/model_als.npz')    

    log.debug(f'model_als loaded = {model_als}')

    return model_als    

def model_save_catboost(stage: Stage, model_cb: CatBoostClassifier, current_date: date):
    '''
    Сохранение обученной catboost-модели (`CatBoostClassifier`) в файл `model_catboost_clsf.cbm` в локальное хранилище согласно текущей дате.
    '''
    log.debug(f'model_save_catboost() model_cb = {model_cb}')

    path = data_get_current_storage_directory(stage, current_date)
    model_cb.save_model(f'{path}/model_catboost_clsf.cbm')

def model_load_catboost(stage: Stage, current_date: date):
    '''
    Загрузка обученной catboost-модели (`CatBoostClassifier`) из файла `model_catboost_clsf.cbm` в локальное хранилище согласно текущей дате.
    '''

    path = data_get_current_storage_directory(stage, current_date)

    model_cb = CatBoostClassifier().load_model(f'{path}/model_catboost_clsf.cbm')

    log.debug(f'model_load_catboost() model_cb = {model_cb}')

    return model_cb

def filter_dataset_by_actual_catalog(current_date: date, df_with_items: pd.DataFrame, field_name = 'itemid') -> pd.DataFrame:
    '''
    Фильтрация датасета `df_with_items`, содержащего itemid, чтобы остались только объекты, соответсвующие актуальному каталогу
    '''
    # загрузим актуальный каталог
    item_catalog = data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATALOG, current_date)

    # фильтруем только актуальными объектами
    df_with_items = df_with_items[df_with_items[field_name].isin(item_catalog['itemid'])]
    
    return df_with_items        

def get_item_category_df(current_date: date, only_item_available = False) -> pd.DataFrame:
    '''
    Формирует датасет с актуальной категорией объектов с учетом значения на дату разделения:
    - загрузка подготовленного датасета категорий объектов с этапа `Stage.TRANSFORM`
    - отсечение значений в соответсвии с датой разделения train-test (вычисляется по `current_date`)
    - исключение всех исторических значений, чтобы остались только актуальные значения
    
    Если `only_item_available == True`, то дополнительно фильтруются только актуальные объекты по каталогу
    '''
    log.debug('get_item_category_df()')

    item_category_df = data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATEGORY, current_date)
    split_date = calc_train_test_split_back_date(current_date)

    item_category_df = item_category_df[item_category_df['timestamp'] < pd.to_datetime(split_date)] 
    log.debug(f'[item_category_df] - split date ({split_date}) - rows = {item_category_df.shape[0]:,}')

    # 2 - оставим только последние актуальные значения категории
    item_category_df = (item_category_df
        .sort_values(by=['itemid', 'timestamp'], ascending=(True, True)) 
        .groupby(by=['itemid']) 
        .tail(1) # берем последнее значение
        .reset_index() 
        [['itemid', 'categoryid']]
    )
    log.debug(f'[item_category_df] - actual category - rows = {item_category_df.shape[0]:,}')

    if only_item_available:
        item_category_df = filter_dataset_by_actual_catalog(current_date, item_category_df)
        
        log.debug(f'[item_category_df] - available items - rows = {item_category_df.shape[0]:,}')

    return item_category_df

def data_save_json(stage: Stage, dict_data: dict, name: str, current_date: date):
    '''
    Сохранение json-файла в локальное хранилище согласно текущей дате.
    '''
    path = data_get_current_storage_directory(stage, current_date)
    
    log.debug(f'[{name}] save:\n{dict_data}')
              
    model_utils._dump_json(dict_data, path, name)

def data_load_json(stage: Stage, name: str, current_date: Union[date, None]) -> dict:
    '''
    Загрузка словаря из json-файла в локальном хранилище согласно текущей дате.
    
    Если `current_date == None`, то поиск файла в корне директории
    '''
    path = data_get_current_storage_directory(stage, current_date)
    
    dict_data = model_utils._load_json(path, name)
    
    log.debug(f'[{name}] load:\n{dict_data}')
    
    return dict_data

def check_quality_gate_passed() -> bool:
    '''
     Поверка, что quality-gate пройден:
     - `Stage.RANK_QUALITY_GATE` - артефакт `approval_result_new.json` в корне директории - параметр `release_approved` == True
     - во всех других случаях и ошибках проверка считается не пройденной
     '''

    release_approved = False
    try:
        approval_result_new = data_load_json(Stage.RANK_QUALITY_GATE, 'approval_result_new', None)
        release_approved = "true" == str(approval_result_new['release_approved']).lower()
    except (FileNotFoundError, ValueError):
        log.debug(f'Stage.RANK_QUALITY_GATE - file approval_result_new.json not found')
        release_approved = False
    
    return release_approved