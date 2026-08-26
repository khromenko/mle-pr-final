"""
Этап пайплайна - Stage.RANK_GENERATE - подготовка финальных рекомендаци (ранжирование на новой модели)

Алгоритм работы:
- проверка, что оценка новой версии пайплайна прошла успешно на шаге Stage.RANK_QUALITY_GATE
- формирование итогового результата рекомендаций 
    - ранжирование подготовленного набора признаков-кандидатов 
    - отбор топ-100 кандидатов

Результирующие файлы:
- recommendations_personal_detail - [новый] датасет с детальными данными по ранжированию
- recommendations_personal - [новый] итоговый датасет с персональными рекомендациями

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /rank_generate - финальные отранжированные рекомендации
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

from datetime import date
import numpy as np
import pandas as pd
import polars as pl

# local imports
import model_utils
from pipeline.dags.utils import logging_config, pipeline_utils
from pipeline.dags.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.RANK_QUALITY_GATE
CURRENT_STAGE = Stage.RANK_GENERATE

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # проверка, что quality-gate пройден
    approval_result_new = pipeline_utils.data_load_json(PREV_STAGE, 'approval_result_new', None)
    release_approved = approval_result_new['release_approved']

    if release_approved == False:
        log.info(f'release did not pass quality gate - skip this stage (release_approved = {release_approved})')
    
    else:
        log.info(f'release was successfully passed quality gate - execute this stage (release_approved = {release_approved})')

        # загружаем признаки-кандидаты
        features_for_rank = pipeline_utils.data_load_dataset(Stage.GENERATE_RANK_FEATURES, DatasetName.FEATURES_FOR_RANK, current_date)  

        # загружаем модель
        model_cb = pipeline_utils.model_load_catboost(Stage.RANK_TRAIN, current_date)
        
        # выполняем расчет предсказаний (ранжирование) - время ~ 2 мин
        log.debug('start ranking ..')

        # ['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']
        feature_cols = pipeline_utils.rank_feature_cols
        predictions = np.array(
            model_cb.predict_proba(features_for_rank[feature_cols])
            [:,1], 
            dtype=np.float32)

        # дополним датасет оценкой ранжирования
        # добавим ранг как порядок самых важных объектов 
        # оставим первые топ-100 рекомендаций для каждого пользователя

        recommendations_personal_detail = (pl.LazyFrame(features_for_rank)
            .with_columns(score_cb_rank = predictions)
            .with_columns(pl.col('score_cb_rank')
                        .rank(method='ordinal', descending=True)
                        .over('userid')
                        .alias('rank'))
            .filter(pl.col('rank') <= 100)
            .sort(['userid', 'rank'])
        )    

        # финальный сокращенный датасет
        recommendations_personal = recommendations_personal_detail.select(['userid', 'itemid', 'rank'])
                
        # сохраняем результат    
        # подробный вариант для отладки (на всякий случай)
        pipeline_utils.data_save_pl_dataset(CURRENT_STAGE, recommendations_personal_detail, DatasetName.RECOMMENDATIONS_PERSONAL_DETAIL, current_date)
        
        # итоговый датасет
        pipeline_utils.data_save_pl_dataset(CURRENT_STAGE, recommendations_personal, DatasetName.
        RECOMMENDATIONS_PERSONAL, current_date)
    
    