"""
Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /source - источники данных
                - /initial - исходный источник данных - ссылка на data/initial
                    - category_tree.csv
                    - events.csv
                    - item_properties_part1.csv
                    - item_properties_part2.csv
            - /v_2015.08.16 - первичные данные, на которых обучена начальная версия модели
"""
from datetime import date
import pandas as pd
import os

# local imports
import utils
import model_utils
from pipeline.dags.utils import logging_config

######## Logging setup
log = logging_config.create_logger(__name__)

def step_execute(current_date: date):
    log.debug(f'start extract data, current_date = {current_date}')

    # convert to pandas date for filtering
    current_date = pd.Timestamp(current_date)

    # готовим новую директорию-хранилище под данный запуск
    path = make_current_storage_directory(current_date)
    
    # категории
    categories_init_df = utils.load_categories_dataset_initial()
    extract_categories(current_date, categories_init_df)

    # объекты и свойства
    items_props_1_df, items_props_2_df = utils.load_item_parts_datasets_initial()
    extract_properties(current_date, path, items_props_1_df, items_props_2_df)

    # события
    events_df = utils.load_events_dataset_initial()
    extract_events(current_date, path, events_df)

def make_current_storage_directory(current_date: date):
    '''
    Создание директории для хранения данных текущего запуска.
    Родительская директория задана переменной окружения ML_DATA_SOURCE_PATH (см .env-файл).
    Формат текущей директории - v_{current_date} (пример - v_2015-08-16)

    pipeline
    - /artifacts
        - /data 
            - /source
                - v_{current_date}
    '''

    parent = utils._get_path('ML_DATA_SOURCE_PATH')
    path = f'{parent}/v_{current_date.date().isoformat()}'
    
    os.makedirs(path, exist_ok=True)
    return path 


def extract_categories(current_date: pd.Timestamp, categories_df: pd.DataFrame):
    """
    Согласно предоставленным данным набор категорий статичен.
    Пропускаем этот этап.
    """
    log.debug(f'extract_categories() - categories_df shape = {categories_df.shape}')
    pass

def extract_properties(current_date: pd.Timestamp, path: str, items_props_1_df: pd.DataFrame, items_props_2_df: pd.DataFrame):
    """
    Объединяем датасеты свойств, преобразуем дату из типа int в pd.datetime и фильтруем по дате
    """
    log.debug(f'extract_properties() items_props_1_df shape = {items_props_1_df.shape}, items_props_2_df shape = {items_props_2_df.shape}')
    
    items_props_df = pd.concat([items_props_1_df, items_props_2_df])
    items_props_df.sort_values(by=['timestamp', 'itemid'], inplace=True)

    # преобразуем сразу timestamp в дату, чтобы можно было выполнять операрации с датами, вместо чисел
    items_props_df = utils.transform_timestamp_int_to_datetime(items_props_df, truncate=True)

    items_props_actual = items_props_df[items_props_df['timestamp'] <= current_date]
    items_props_actual.to_parquet(f'{path}/item_props.parquet')

    log.debug(f'items_props_actual shape = {items_props_actual.shape}, max date = {items_props_actual["timestamp"].max()}')

def extract_events(current_date: pd.Timestamp, path: str, events_df: pd.DataFrame):
    """
    Загружаем события, преобразуем дату из типа int в pd.datetime и фильтруем по дате
    """
    log.debug(f'extract_events() events_df shape = {events_df.shape}')

    # преобразуем сразу timestamp в дату, чтобы можно было выполнять операрации с датами, вместо чисел
    events_df = utils.transform_timestamp_int_to_datetime(events_df)

    # переименуем visitorid в userid для удобства
    events_df = events_df.rename(columns={'visitorid': 'userid'})
    
    events_df_actual = events_df[events_df['timestamp'] <= current_date]
    events_df_actual.to_parquet(f'{path}/events_df.parquet')
    
    log.debug(f'events_df_actual shape = {events_df_actual.shape}, max date = {events_df_actual["timestamp"].max()}')