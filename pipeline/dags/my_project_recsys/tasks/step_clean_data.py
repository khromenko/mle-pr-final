"""
Этап пайплайна - Stage.CLEAN - очистка первичных данных.

Алгоритм работы:
- категории 
    - очистка не требуется
- объекты и свойства
    - очистка дублей записи значений свойств - `utils.property_values_drop_duplicates()`
    - очистка несуществующих категорий (137 шт)
        - основой датасет по объектам-свойствам - `utils.property_values_drop_bad_category()`
        - датасет категорий объектов - `utils.property_item_category_drop_bad_category()`   
- события
    - удаление дублей
    - удаление событий с неверными связями на свойства объектов (битая ссылка)

Результирующие файлы:
- категории
    - `categories_df` - [без изменений] датасет категорий
- свойства объектов
    - `item_props_df` - [изменен] датасет свойства объектов
    - `items_categories` - [новый] датасет объектов и их категорией в виде явного признака
    - `err_item_props_bad_category` - [новый] датасет проблемных свойств объектов, которые имеют ссылку на несуществующую категорию
- события
    - `events_df` - [изменен] датасет событий

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /clean - хранение очищенных данных
                - /v_2015.08.26 - хранилище для 1-ого запуска пайплайна дообучения
                - /v_2015.xx.xx - хранилище для последующих запусков
"""


from datetime import date
import pandas as pd
import os

# local imports
import my_project_recsys.utils.utils as utils
from my_project_recsys.utils import logging_config
from my_project_recsys.utils import pipeline_utils
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.EXTRACT
CURRENT_STAGE = Stage.CLEAN

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    clean_categories(current_date)
    clean_properties(current_date)
    clean_events(current_date)

def clean_categories(current_date: date):
    """
    Очистка не требуется - переносим актуальный датасет
    """
    log.debug(f'--- clean_categories()')
    categories_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.CATEGORY, current_date)
    
    pipeline_utils.data_save_dataset(CURRENT_STAGE, categories_df, DatasetName.CATEGORY, current_date)

def clean_properties(current_date: date):
    """
    Выполняются процедуры:
    - очистка дублей записи значений свойств
    - очистка несуществующих категорий
        - основой датасет по объектам-свойствам 
        - датасет категорий объектов
    """
    log.debug(f'--- clean_properties()')
    
    items_props_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.ITEM_PROPERTIES, current_date)

    log.debug(f'[items_props_df] rows init = {items_props_df.shape[0]:,}')
    
    len_items_init = items_props_df.shape[0]

    # 1 - очистка дублей записи значений свойств
    items_props_df_cleaned_1 = utils.property_values_drop_duplicates(items_props_df)

    len_items_1_cleaned = items_props_df_cleaned_1.shape[0]
    pipeline_utils.format_info_msg_delta_rows('filter [items properties] - duplicates', len_items_init, len_items_1_cleaned)
    
    # 2 - очистка несуществующих категорий
    # выделяем объекты и их категории как отдельный датасет
    categories_df = pipeline_utils.data_load_dataset(CURRENT_STAGE, DatasetName.CATEGORY, current_date)
    
    items_categories = utils.property_extract_item_property(items_props_df_cleaned_1, prop='categoryid')
    len_cats_init = items_categories.shape[0]

    # фильтруем
    items_props_cleaned_df_2, items_categories_cleaned_df, items_bad_category = utils.property_values_drop_bad_category(items_props_df_cleaned_1, items_categories, categories_df)

    # сохраняем результат по свойствам
    len_items_2_cleaned = items_props_cleaned_df_2.shape[0]
    pipeline_utils.format_info_msg_delta_rows('filter [items properties] - bad category', len_items_1_cleaned, len_items_2_cleaned)
    
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_props_cleaned_df_2, DatasetName.ITEM_PROPERTIES, current_date)

    # сохраняем результат по категориям
    len_cats_cleaned = items_categories_cleaned_df.shape[0]

    pipeline_utils.format_info_msg_delta_rows('filter [items categories] - bad category', len_cats_init, len_cats_cleaned)
        
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_categories_cleaned_df, DatasetName.ITEM_CATEGORY, current_date)
    
    # сохраняем свойства и плохой категорией
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_bad_category, 'err_item_props_bad_category', current_date)

def clean_events(current_date: date):
    """
    Выполняются процедуры:
    - удаление дублей
    - удаление событий с неверными связями на свойства объектов (битая ссылка)
    """
    log.debug(f'--- clean_events()')

    events_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.EVENT, current_date)
    len_events_init = events_df.shape[0]

    log.debug(f'[events_df] rows init = {events_df.shape[0]:,}')

    # 1 - очистка дубликатов
    events_df_clean_1 = utils.events_remove_duplicates(events_df)
    len_events_cleaned_1 = events_df_clean_1.shape[0]

    pipeline_utils.format_info_msg_delta_rows('filter [events] - duplicates', len_events_init, len_events_cleaned_1)

    # 2 - удаление событий с неверными связями на свойства объектов (битая ссылка)
    items_props_df = pipeline_utils.data_load_dataset(CURRENT_STAGE, DatasetName.ITEM_PROPERTIES, current_date)
    events_df_clean_2 = utils.events_remove_bad_items(events_df_clean_1, items_props_df)

    len_events_cleaned_2 = events_df_clean_2.shape[0]

    pipeline_utils.format_info_msg_delta_rows('filter [events] - bad item lnk', len_events_cleaned_1, len_events_cleaned_2)

    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, events_df_clean_2, DatasetName.EVENT, current_date)