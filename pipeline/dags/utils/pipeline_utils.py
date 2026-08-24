'''
Вспомогательные процедуры/методы для работы пайплайна
'''
import os
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Union

# local imports
import utils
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

    # опеределяем директорию хранилище под данный запуск
    path = data_get_current_storage_directory(stage, current_date)

    # загружаем датасет из файла
    if isinstance(name, DatasetName):
        name = name.value
    df = pd.read_parquet(f'{path}/{name}.parquet')    
    
    return df

def _format_info_msg_delta_rows(comment, len_original, len_modified):
    '''
    Вывод в лог информации об изменении размера датасета для логирования
    '''
    log.debug(f'{comment} = {(len_original - len_modified):,}, ratio =  {100-100*len_modified/len_original:.2f}%')    