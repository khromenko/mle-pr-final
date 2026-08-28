"""
Этап пайплайна - Stage.EXTRACT - извлечение новой порции первичных данных.

Алгоритм работы:
- отбор данных 
    - категории 
        - без изменений (передаются как есть)
    - товары и свойства
        - объединяем датасеты свойств
        - преобразуем дату из типа int в pd.datetime 
        - фильтруем значения с датой <= "текущей" дате
     события
        - преобразуем дату из типа int в pd.datetime 
        - фильтруем значения с датой <= "текущей" дате

Результирующие файлы:
- категории
    - `categories_df` - [новый] датасет категорий
- свойства объектов
    - `item_props_df` - [новый] датасет свойства объектов
- события
    - `events_df` - [новый] датасет событий

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /source - источники данных
                - /initial_mirror - исходный источник данных - ссылка на data/initial
                    - category_tree.csv
                    - events.csv
                    - item_properties_part1.csv
                    - item_properties_part2.csv                
                - /v_2015.08.26 - хранилище для 1-ого запуска пайплайна дообучения
                - /v_2015.xx.xx - хранилище для последующих запусков
"""
from datetime import date
import pandas as pd

# local imports
import my_project_recsys.utils.utils as utils
from my_project_recsys.utils import logging_config
from my_project_recsys.utils import pipeline_utils
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

CURRENT_STAGE = Stage.EXTRACT

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # convert to pandas date for filtering
    current_date = pd.Timestamp(current_date)

    # категории
    extract_categories(current_date)
    extract_properties(current_date)
    extract_events(current_date)

def extract_categories(current_date: pd.Timestamp):
    """
    Выполняются процедуры:
    - просто сохраянем актуальную копию/снапшот категорий
    """
    log.debug(f'--- extract_categories()')

    categories_df = utils.load_categories_dataset_initial()
    
    # сохраняем категории как есть
    pipeline_utils.data_save_dataset(CURRENT_STAGE, categories_df, DatasetName.CATEGORY, current_date.date())

def extract_properties(current_date: pd.Timestamp):
    """
    Выполняются процедуры:
    - объединяем датасеты свойств
    - преобразуем дату из типа int в pd.datetime 
    - фильтруем по дате
    """
    log.debug(f'--- extract_properties()')

    items_props_1_df, items_props_2_df = utils.load_item_parts_datasets_initial()
    
    log.debug(f'[items_props_1_df] rows init = {items_props_1_df.shape[0]:,}, items_props_2_df rows init = {items_props_2_df.shape[0]:,}')
    
    # объединяем два источника в единый датасет
    items_props_df = pd.concat([items_props_1_df, items_props_2_df])
    items_props_df.sort_values(by=['timestamp', 'itemid'], inplace=True)

    # преобразуем сразу timestamp в дату, чтобы можно было выполнять операрации с датами, вместо чисел
    items_props_df = utils.transform_timestamp_int_to_datetime(items_props_df, truncate=True)

    # фильтруем
    items_props_actual = items_props_df[items_props_df['timestamp'] <= current_date]
    
    # сохраняем
    log.debug(f'[items_props_df] max date = {items_props_actual["timestamp"].max()}')    
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_props_actual, DatasetName.ITEM_PROPERTIES, current_date.date())

def extract_events(current_date: pd.Timestamp):
    """
    Выполняются процедуры:
    - загружаем события
    - преобразуем дату из типа int в pd.datetime 
    - фильтруем по дате
    """
    log.debug(f'--- extract_events()')
    
    events_df = utils.load_events_dataset_initial()
    
    log.debug(f'[events_df] rows init = {events_df.shape[0]:,}')

    # преобразуем сразу timestamp в дату, чтобы можно было выполнять операрации с датами, вместо чисел
    events_df = utils.transform_timestamp_int_to_datetime(events_df)

    # переименуем visitorid в userid для удобства
    events_df = events_df.rename(columns={'visitorid': 'userid'})
    
    # фильтруем
    events_df_actual = events_df[events_df['timestamp'] <= current_date]
    
    # сохраняем
    log.debug(f'[events_df] max date = {events_df_actual["timestamp"].max()}')
    
    pipeline_utils.data_save_dataset(CURRENT_STAGE, events_df_actual, DatasetName.EVENT, current_date.date())