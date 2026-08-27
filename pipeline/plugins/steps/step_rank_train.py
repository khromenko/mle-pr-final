"""
Этап пайплайна - Stage.RANK_TRAIN - обучение модели ранжирования рекомендаций

Алгоритм работы:
- разделение данных на train-test для ранжирования - 15 дней, отданных на тестирование кандидатов, разбиваются на 10 и 5 дней для обучения и тестирования ранжирования
- добавление таргета
- негативное сэмплирование таргета, чтобы оставить пропорцию 4:1
- обучение ранжирующей модели catboost классификатор

Результирующие файлы:
- features_to_sample - [новый] сэмплированный датасет обучения модели ранжирования 
- model_catboost_clsf - [новый] обученная модель CatBoostClassifier

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /rank_train - результаты обучения модели ранжирования
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

from datetime import date, timedelta
import pandas as pd
import polars as pl
from scipy import sparse
from typing import Tuple
from catboost import CatBoostClassifier

# local imports
import model_utils
from pipeline.utils import pipeline_utils
from pipeline.utils.pipeline_utils import Stage, DatasetName
from pipeline.utils import logging_config

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.GENERATE_RANK_FEATURES
CURRENT_STAGE = Stage.RANK_TRAIN

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # разделяем train-test для ранжирования
    events_train_rank, _ = train_test_split_events(current_date)

    # добавляем таргет
    features_with_target = add_target(current_date, events_train_rank)

    # выполняем негативное сэмплирование, чтобы сбаланировать пропорцию таргетов как 4:1 (отрицательные vs положительные)
    features_to_sample = make_balanced_train_set(features_with_target)

    # обучаем модель
    model_cb = train_model(features_to_sample)

    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, features_to_sample, DatasetName.FEATURES_TO_SAMPLE, current_date)  
    pipeline_utils.model_save_catboost(CURRENT_STAGE, model_cb, current_date)

def train_test_split_events(current_date: date) -> Tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Разделение `events_test_df` на тренировочную и тестовые части для модели ранжирования, согласно окну тестирования в `train_period` дней.
    - предполагается соглашение, что `events_test_df` содержит данные за 15 дней
    - поэтому `train_period` равен 10 дней по-умолчанию - данные попадают в `events_rank_train`
    - оставшиеся дни (5 дней) попадают в `events_rank_test`

    Return 
        - events_train_rank, events_test_rank
    '''
    log.debug('train_test_split_events()')

    # вычисляем тестовый период для кандидатов
    events_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.EVENT, current_date)
    events_train, events_test = pipeline_utils.split_events(current_date, events_df)
    
    # отделяем от него данные для ранжирования
    events_train_rank, events_test_rank =  model_utils.event_train_test_rank_split(events_test)

    log.debug(f'[events_train_rank] size = {events_train_rank.shape[0]:,}, [events_test_rank] size = {events_test_rank.shape[0]:,}')
    log.debug(f'train dates = {events_train_rank["date"].min()} - {events_train_rank["date"].max()}')
    log.debug(f'test dates = {events_test_rank["date"].min()} - {events_test_rank["date"].max()}')

    return events_train_rank, events_test_rank

def add_target(current_date: date, events_train_rank: pd.DataFrame) -> pl.LazyFrame:
    '''
    Добавление таргета (целевого признака)
    - таргетом является совершенное событие пользователя с объектом - то есть все события в тестовой выборке (а точнее, в ее обучающей подвыборке) являются целевыми
    - необходимо разметить полученные признаки-кандидаты-рекомендации целевым признаком - для этого сделаем пересечение датасетов признаков и целевых событий   

    Return
        - features_with_target - polars LazyFrame
    '''
    log.debug('add_target()')

    # добавляем целевой признак (target = 1) к обучающей выборке для ранжирования
    events_train_rank_pl = (
        pl.LazyFrame(events_train_rank)
        .with_columns(
            pl.lit(1, pl.Boolean).alias('target')
        )
    )

    # загрузка признаков
    features = pipeline_utils.data_load_pl_dataset(PREV_STAGE, DatasetName.FEATURES_FOR_RANK, current_date)

    # соединяем с целевыми событиями для маркировки таргетом
    features_with_target = (
        features.join(
            events_train_rank_pl.select(['userid', 'itemid', 'target']), 
            on=['userid', 'itemid'], 
            how='left')
        .with_columns(
            pl.col('target').fill_null(0).cast(pl.Boolean)
        )
    )
    log.debug(f'[features_with_target] rows = {features_with_target.select(pl.len()).collect().item():,}')

    return features_with_target

def make_balanced_train_set(features_with_target: pl.LazyFrame) -> pd.DataFrame:
    '''
    Формирование сбалансированной выборки для обучения, так как отицательных таргетов гораздо больше (в 30-40 раз больше)
    - отсечем пользователей, которые не содержат ни одного положительного таргета
    - оставим не более 4-х отрицательные кандидатов на пользователя 
    '''
    log.debug('make_balanced_train_set()') 

    features_to_sample_pl = (features_with_target
        # убираем тех, кто без target = "1" - применяем оконную функцию over() как аналого группировки
        .filter(
            pl.col('target').sum().over('userid') >= 1
        )
        # для фильтрации 0 и 1 в соотношении 4:1 добавим дополнительные временные признаки
        .with_columns([
            # считаем сколько 1 у каждого пользователя (pos_count)
            pl.col('target').sum().over('userid').alias('pos_count'),
            # добавляем индекс строки (row_idx), чтобы применить порядковое ранжирование далее
            pl.int_range(0, pl.len(), dtype=pl.Int32).alias('row_idx')
        ])
        # 3. добавляем порядок негативных примеров для пользователя (neg_rank) - ранжируем добавленный индекс (row_idx) для строк с target = 0 на основе случайного перемешивания
        .with_columns(
            pl.when(pl.col('target') == 0)
                .then(pl.col('row_idx').shuffle(seed=pipeline_utils.RANDOM_STATE).rank(method='random').over('userid'))
                .otherwise(None)
                .alias("neg_rank")
        )
        # 4. оставляем 1 и те 0, где ранг находится в пределах 4:1
        .filter(
            (pl.col("target") == 1) | 
            (
                (pl.col("target") == 0) & 
                (pl.col("neg_rank") <= pl.col("pos_count") * 4)
            )
        )
        # 5. убираем временные признаки
        .drop(["pos_count", "row_idx", "neg_rank"])
    )

    log.debug(f'[features_to_sample] rows = {features_to_sample_pl.select(pl.len()).collect().item():,}')

    # преобразуем к pandas
    features_to_sample = features_to_sample_pl.collect().to_pandas()
    
    value_counts = features_to_sample['target'].value_counts()
    log.debug(f'[features_to_sample] target counts: \n{value_counts}')

    return features_to_sample

def train_model(features_to_sample: pd.DataFrame) -> CatBoostClassifier:
    '''
    Обучение ранжирующей модели catboost классификатор.

    Return 
        - model_cb
    '''
    log.debug('train_model()') 

    #['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']
    feature_cols = pipeline_utils.rank_feature_cols
    
    X = features_to_sample[feature_cols]
    y = features_to_sample['target']

    # [TODO] get from repo/metadata - гиперпараметры со стадии разработки модели 
    # - фиксированы - не меняются каждый раз
    model_params = {
        'n_iterations': 1000,       # default = 500
        'learning_rate': 0.1,       # default = 0.03
        'depth': 6,                 # default = 6
        #'l2_leaf_reg': 3.0         # default = 3.0
        'loss_function': 'Logloss', # defualt = Logloss
        'verbose': 1000,
        'random_state': pipeline_utils.RANDOM_STATE
    }    

    # создаем модель
    model_cb = CatBoostClassifier(
        iterations=model_params['n_iterations'],
        learning_rate=model_params['learning_rate'], 
        depth=model_params['depth'], 
        loss_function=model_params['loss_function'],
        verbose=model_params['verbose'], 
        random_state=model_params['random_state'])
        
    # запускаем обучение
    model_cb.fit(X=X, y=y)    

    # посмотрим важность признаков
    feature_importance = (pd.DataFrame(
            model_cb.get_feature_importance(),
            index=feature_cols,
            columns=['feature_importance']
        ).sort_values(by='feature_importance', ascending=False)
    )

    log.debug(f'feature_importance = \n{feature_importance}')

    return model_cb
