"""
Этап пайплайна - Stage.RANK_METRICS - сбор метрик модели ранжирования рекомендаций.

Алгоритм работы:
- отбор рекомендаций для тестирования
    - ограничение набора рекомендаций только теми пользователями, которые совершили действие в тестовом периоде (`events_test_rank`)
- выполнение ранжирования на тестовом наборе
- сбор метрик для @100 и @10
        - precision / recall
        - NDCG
        - coverage
        - novelty    

Результирующие файлы:
- candidates_ranked - [новый] датасет с кандидатами и рассчитанной оценкой ранжирования, на котором был выполнен сбор метрик
- metrics_at_100 - [новый] словарь с метриками @100
- metrics_at_10 - [новый] словарь с метриками @10

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /rank_metrics - результаты сбора метрик модели ранжирования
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

PREV_STAGE = Stage.RANK_TRAIN
CURRENT_STAGE = Stage.RANK_METRICS

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # разделяем train-test для ранжирования    
    events_df = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.EVENT, current_date)
    events_train, events_test = pipeline_utils.split_events(current_date, events_df)
    events_train_rank, events_test_rank =  model_utils.event_train_test_rank_split(events_test)    
    
    # загружаем признаки-кандидаты
    features_for_rank = pipeline_utils.data_load_dataset(Stage.GENERATE_RANK_FEATURES, DatasetName.FEATURES_FOR_RANK, current_date)  

    # выберем кандидаты для ранжирования из тех пользователей, которые есть в тестовом датасете
    candidates_to_rank = features_for_rank[features_for_rank['userid'].isin(set(events_test_rank['userid']))].copy()
    
    log.debug(f'[candidates_to_rank] rows = {candidates_to_rank.shape[0]:,}')
    
    # выполнение ранжирования    
    model_cb = pipeline_utils.model_load_catboost(PREV_STAGE, current_date)
    candidates_ranked = rank_execute(candidates_to_rank, model_cb)

    # расчет метрик
    metrics_at_100, metrics_at_10 = calc_metrics(current_date, events_test_rank, events_train, candidates_ranked)
               
    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, candidates_ranked, DatasetName.CANDIDATES_RANKED, current_date)
    pipeline_utils.data_save_json(CURRENT_STAGE, metrics_at_100, 'metrics_at_100', current_date)
    pipeline_utils.data_save_json(CURRENT_STAGE, metrics_at_10, 'metrics_at_10', current_date)

def rank_execute(candidates_to_rank: pd.DataFrame, model_cb: CatBoostClassifier) -> pd.DataFrame:
    '''
    Выполнение ранжирования тестовых рекомендаций
    - генерация оценок cb-модели
    - отбор топ-100 рекомендаций с высшей оценкой
    '''
    log.debug('rank_execute()')

    # ['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']
    feature_cols = pipeline_utils.rank_feature_cols
    X = candidates_to_rank[feature_cols]
    
    predictions = model_cb.predict_proba(X)
    
    # дополним датасет оценкой ранжирования и добавим ранг как порядок самых важных объектов 
    candidates_to_rank['score_cb_rank'] = predictions[:,1]
    candidates_to_rank = candidates_to_rank.sort_values(by=['userid', 'score_cb_rank'], ascending=[True, False])
    
    # сформируем ранг в порядке сортировки полученной cb-оценки
    candidates_to_rank['rank'] = candidates_to_rank.groupby(by='userid').cumcount()+1

    # оставим не более топ-100 рекомендаций для пользователя
    candidates_to_rank = candidates_to_rank[candidates_to_rank['rank'] <= 100]    

    return candidates_to_rank

def calc_metrics(current_date: date, events_test_rank: pd.DataFrame, events_train: pd.DataFrame, candidates_ranked) -> Tuple[dict, dict]:
    '''
    Расчет 2-х вариантов метрик для @k = 100 и @k = 10:
        - precision
        - recall
        - NDCG
        - coverage
        - novelty
    
    Return
        - metrics_at_100, metrics_at_10

    '''
    log.debug('calc_metrics()')

    # загрузим актуальный каталог для расчета coverage
    item_catalog = pipeline_utils.data_load_dataset(Stage.TRANSFORM, DatasetName.ITEM_CATALOG, current_date)

    # выделение оценки (score) для вычисления матрицы ошибок
    candidates_ranked_for_metrics = candidates_ranked[['userid', 'itemid', 'score_cb_rank']].rename(columns={'score_cb_rank': 'score'})
    
    # запуск процедуру расчета метрик для @k = 100
    top_k = 100
    metrics_at_100 = model_utils.gather_metrics_for_recomendations(events_test_rank, events_train, candidates_ranked_for_metrics, item_catalog, top_k)

    # запуск процедуру расчета метрик для @k = 100
    top_k = 10
    metrics_at_10 = model_utils.gather_metrics_for_recomendations(events_test_rank, events_train, candidates_ranked_for_metrics, item_catalog, top_k)

    return metrics_at_100, metrics_at_10
