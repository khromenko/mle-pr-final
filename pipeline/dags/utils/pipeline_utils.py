'''
Вспомогательные процедуры/методы для работы пайплайна
'''
import os
import pandas as pd
import numpy as np
from scipy import sparse
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Union, Tuple

# local imports
import utils, model_utils
from pipeline.dags.utils import logging_config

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
    GENERATE_CANDIDATES_CONTENT_PREPARE = 'GENERATE_CANDIDATES_CONTENT_PREPARE'
    GENERATE_CANDIDATES_CONTENT_EXECUTE = 'GENERATE_CANDIDATES_CONTENT_EXECUTE'
    GENERATE_CANDIDATES_TOP_100_POPULAR = 'GENERATE_CANDIDATES_TOP_100_POPULAR'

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

    USER_CATEGORY_PROFILE = 'user_category_profile_df'
    CONTENT_RECOMMENDATIONS = 'content_recommendations'

    TOP_100_POPULAR_RECOMMENDATIONS = 'top_100_popular_recommendations'


def schedule_get_current_run_date() -> date:
    '''
    Имитация текущей даты запуска
    '''
    return date(2015, 8, 26)

def schedule_get_last_run_date() -> date:
    '''
    Имитация предыдущей дата выполнения пайплайна
    '''
    return date(2015, 8, 16)

def schedule_check_next_run_interval(current_date: date, last_run_date: date, schedule_pipeline_days_delta: int) -> bool:
    '''
    Проверка что прошло достаточно времени, чтобы запустить новый пайплайн обучения
    '''
    days_past = current_date - last_run_date
    log.debug(f'days_past = {days_past}')

    return days_past >= timedelta(days=schedule_pipeline_days_delta)

def data_get_current_storage_directory(stage: Stage, current_date: date):
    '''
    Создание/проверка директории для хранения данных текущего запуска.
    Родительская директория задана переменной окружения ML_DATA_PATH_{Stage} (см .env-файл).
    Формат текущей директории - v_{current_date} (пример - v_2015-08-26)
    '''

    parent = utils._get_path(f'ML_DATA_PATH_{stage.value}')
    path = f'{parent}/v_{current_date.isoformat()}'
    
    os.makedirs(path, exist_ok=True)
    return path 

def data_save_dataset(stage: Stage, df: pd.DataFrame, name: Union[DatasetName, str], current_date: date):
    '''
    Сохранение файла датасета в локальное хранилище согласно текущей дате.
    Правила расположения и именования описаны в step_extract_new_data.
    '''

    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    # сохраняем в parquet локально
    if isinstance(name, DatasetName):
        name = name.value

    log.debug(f'[{name}] rows save = {df.shape[0]:,}')

    df.to_parquet(f'{path}/{name}.parquet')

def data_load_dataset(stage: Stage, name: Union[DatasetName, str], current_date: date) -> pd.DataFrame:
    '''
    Загрузка файла датасета из локального хранилища согласно текущей дате.
    Правила расположения и именования описаны в step_extract_new_data.
    '''
    log.debug(f'{name} loading ..')
    
    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    # загружаем датасет из файла
    if isinstance(name, DatasetName):
        name = name.value
    df = pd.read_parquet(f'{path}/{name}.parquet')    
    
    log.debug(f'{name} rows loaded = {df.shape[0]:,}')

    return df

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
