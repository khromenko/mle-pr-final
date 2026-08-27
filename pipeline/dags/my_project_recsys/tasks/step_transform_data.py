"""
Этап пайплайна - Stage.TRANSFORM - трансформация первичных данных.

Алгоритм работы:
- категории    
    - дополнение категорий признаками иерархической структуры дерева
    - формирование дополнительных датасетов с иерархической струкутурой категорий
        - развернутое представление с родителем на каждом уровне
        - развернутое one-hot-кодированное представление всех родителей на каждом уровне

- объекты и свойства
    - формирование датасета с объектами + категории + иерархия категорий
    - формирование датасета с продуктовым каталогом

- события
    - добавление вспомогательных полей (`месяц`, `дата`)
    - переименование 'visitorid' в 'userid'

Результирующие файлы:
- категории
    - `categories_df` - [изменен] датасет категорий с дополнением признаков структуры дерева
    - `categories_levels_df` - [новый] развернутое представление с родителем на каждом уровне
    - `categories_levels_ohe_df` - [новый] развернутое one-hot-кодированное представление всех родителей на каждом уровне

- свойства объектов
    - `item_props_df` - [без изменений] датасет свойства объектов
    - `items_categories` - [без изменений] датасет объектов и их категорией в виде явного признака
    - `items_categories_levels` - [без изменений] датасет объектов и их категории с уровнями иерархии
    - `items_catalog` - [новый] продуктовый каталог - объекты и историчность их статуса доступности

- события
    - `events_df` - [изменен] датасет событий


Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /transform - хранение очищенных данных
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

PREV_STAGE = Stage.CLEAN
CURRENT_STAGE = Stage.TRANSFORM

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    transform_categories(current_date)
    transform_properties(current_date)
    transform_events(current_date)

def transform_categories(current_date: date):
    """
    Выполняются процедуры:
    - дополнение категорий признаками иерархической структуры дерева

    - формирование дополнительных датасетов с иерархической струкутурой категорий
        - развернутое представление с родителем на каждом уровне
        - развернутое one-hot-кодированное представление всех родителей на каждом уровне

    """
    log.debug(f'--- transform_categories()')
    
    # загружаем подготовленный датасет с прошлого этапа
    categories_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.CATEGORY, current_date)
    
    # 1 - дополнение признаков структуры дерева 
    categories_df_transformed = utils.categories_add_tree_structure_features(categories_df)
    
    # 2 - отдельный признак для родительской категории на каждом уровне
    categories_levels_df = utils.category_transform_to_levels_wide(categories_df_transformed)

    # 3 - развернутая разреженная one-hot кодированная структура для каждого уровня
    categories_levels_ohe_df = utils.category_transform_to_levels_wide_ohe(categories_levels_df)

    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, categories_df_transformed, DatasetName.CATEGORY, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, categories_levels_df, DatasetName.CATEGORY_LEVEL, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, categories_levels_ohe_df, DatasetName.CATEGORY_LEVEL_OHE, current_date)

def transform_properties(current_date: date):
    """
    Выполняются процедуры:
    - формирование датасета с объектами + категории + иерархия категорий
    - формирование датасета с продуктовым каталогом
    """
    log.debug(f'--- transform_properties()')
    
    items_props_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.ITEM_PROPERTIES, current_date)
    items_categories_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.ITEM_CATEGORY, current_date)
    categories_levels_df = pipeline_utils.data_load_dataset(CURRENT_STAGE, DatasetName.CATEGORY_LEVEL, current_date)

    # 1 - формируем представление с объектами + категории + иерархия категорий    
    items_categories_level = pd.merge(items_categories_df, categories_levels_df, how='inner', on='categoryid')

    # 2 - формируем продуктовый каталог
    items_catalog_df = utils.property_extract_items_catalog(items_props_df)
    
    # оставим только действующие объекты
    items_catalog_df = items_catalog_df[
        (items_catalog_df['last_status'] == 1) & 
        (items_catalog_df['available'] == 1)]

    # сохраним результаты
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_props_df, DatasetName.ITEM_PROPERTIES, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_categories_df, DatasetName.ITEM_CATEGORY, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_categories_level, DatasetName.ITEM_CATEGORY_LEVEL, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_catalog_df, DatasetName.ITEM_CATALOG, current_date)
   
def transform_events(current_date: date):
    """
    Выполняются процедуры:
    - добавление вспомогательных полей (`месяц`, `дата`) 
    - переименование 'visitorid' в 'userid'
    """
    log.debug(f'--- transform_events()')

    events_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.EVENT, current_date)

    # добавление вспомогательных полей (`месяц`, `дата`)
    events_df_tf = utils.events_add_month_date_features(events_df)

    # переименуем visitorid в userid для удобства
    events_df_tf = utils.events_make_final_features(events_df_tf)

    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, events_df_tf, DatasetName.EVENT, current_date)