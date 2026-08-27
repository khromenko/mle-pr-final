"""
Этап пайплайна - Stage.GENERATE_RANK_FEATURES - генерация признаков для ранжирования кандидатов.
Важно - требуется около 27 Gb памяти на слияние кандидатов - требуется выполнять на максимально разгруженной инфраструктуре.

Алгоритм работы:
- в качестве признаков для ранжирующей модели будем использовать
    - 3 оценки от кандидато-генераторов
        - персональные ALS
        - контнетные по категориям
        - топ-популярных
    - иерархические метрики категории объекта - это даст возможность модели отделять массовые товары от нишевых
        - текущий уровень (level)
    - событийные признаки категорий
        - количество объектов в категориии

Результирующие файлы:
- features_for_rank - [новый] совмещенный датасет скоров кандидатов и признаков объектов для ранжирования

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_rank_features - признаки для ранжирования
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

from datetime import date, timedelta
import pandas as pd
import polars as pl
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from typing import Tuple

# local imports
import model_utils
from pipeline.utils import pipeline_utils
from pipeline.utils.pipeline_utils import Stage, DatasetName
from pipeline.utils import logging_config

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.GENERATE_CANDIDATES_TOP_100_POPULAR
CURRENT_STAGE = Stage.GENERATE_RANK_FEATURES

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # кандидаты от моделей рекомендаций
    candidates_features = collect_candidates(current_date)
    
    # признаки объектов
    items_features = pl.LazyFrame(collect_item_features(current_date))

    log.debug('join candidates and item features ..')
    # сливаем в единый датасет
    joint_features = (candidates_features
        .join(
            items_features, 
            on=['itemid'], 
            how='inner'
        )
    )
    # сохраняем результат
    pipeline_utils.data_save_pl_dataset(CURRENT_STAGE, joint_features, DatasetName.FEATURES_FOR_RANK, current_date)  

def collect_candidates(current_date: date) -> pl.LazyFrame:
    '''
    Агрегация признаков (скоров) от кандидато-генераторов - ALS / content / top popular
    '''
    log.debug('collect_candidates()')

    # 1 - Загружаем модели и подготавливаем универсальную структуру датасетов для объединения
    recommendations_als = (pipeline_utils.data_load_pl_dataset(Stage.FILTER_CANDIDATES_ALS, DatasetName.ALS_RECOMMENDATIONS, current_date)
        .select(['userid', 'itemid', 'score'])
        .rename({'score': 'score_als'})
        .with_columns(
            pl.col('userid').cast(pl.Int32),
            pl.col('itemid').cast(pl.Int32),
            pl.col('score_als').cast(pl.Float32)
        )
    )
    recommendations_content = (pipeline_utils.data_load_pl_dataset(Stage.GENERATE_CANDIDATES_CONTENT_EXECUTE, DatasetName.CONTENT_RECOMMENDATIONS, current_date)
        .select(['userid', 'itemid', 'score'])
        .rename({'score': 'score_content'})
        .with_columns(
            pl.col('userid').cast(pl.Int32),
            pl.col('itemid').cast(pl.Int32),
            pl.col('score_content').cast(pl.Float32),
        )
    )
    recommendations_top_100_pop = (pipeline_utils.data_load_pl_dataset(Stage.GENERATE_CANDIDATES_TOP_100_POPULAR, DatasetName.TOP_100_POPULAR_RECOMMENDATIONS, current_date)
        .select(['userid', 'itemid', 'score'])
        .rename({"score": 'score_popular'})
        .with_columns(
            pl.col('userid').cast(pl.Int32),
            pl.col('itemid').cast(pl.Int32),
            pl.col('score_popular').cast(pl.Float32)
        )
    )
    log.debug(f'merging all candidates ..')
    
    # 2 - Собираем все уникальные пары (userid, itemid) из всех источников 
    user_items = (pl.concat([
            recommendations_als.select(['userid', 'itemid']),
            recommendations_content.select(['userid', 'itemid']),
            recommendations_top_100_pop.select(['userid', 'itemid'])
        ])
        .unique(subset=['userid', 'itemid'])
    )
    
    log.debug(f'[user_items] collected rows = {user_items.select(pl.len()).collect().item():,}')

    # 3 - добавляем скоры от всех моделей
    candidates = (user_items
        .join(recommendations_als, on=['userid', 'itemid'], how='left')
        .join(recommendations_content, on=['userid', 'itemid'], how='left')
        .join(recommendations_top_100_pop, on=['userid', 'itemid'], how='left')
    )
    log.debug(f'[candidates] merged rows = {candidates.select(pl.len()).collect().item():,}')
        
    return candidates

def collect_item_features(current_date: date) -> pd.DataFrame:
    '''
    Сбор признаков объектов и категорий
    - уровень категории объекта
    - количество объектов в категории    
    '''
    log.debug('collect_item_features()')

    # загрузка категорий, преобразование к int для слияния 
    category_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.CATEGORY, current_date)
    
    # оставим актуальные объекты 
    items_category_available = pipeline_utils.get_item_category_df(current_date, only_item_available=True)

    # добавим признаки категории к объектам - уровень (level)
    items_category_features = items_category_available.join(
        category_df.set_index(['categoryid'])[['level']], 
        on='categoryid') \
        .rename(columns={'level': 'cat_level'})

    # добавим количество объектов в категории
    items_category_features['cat_items_count'] = items_category_features.groupby('categoryid')['itemid'].transform('count')

    # теперь все типы только int32 и int16
    items_category_features = (items_category_features
        .drop(columns=['categoryid'])
        .astype({
            'itemid': 'int32',
            'cat_level':'int16', 
            'cat_items_count': 'int16'
        })
    )

    log.debug(f'[items_category_features] collected rows = {items_category_features.shape[0]:,}')

    return items_category_features