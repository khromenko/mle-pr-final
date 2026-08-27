"""
Этап пайплайна - Stage.RELEASE_MODEL - внедрение модели в продакшен

Алгоритм работы:
- загрузка подготовленных датасетов с рекомендациями:
    - персональные рекомендации - Stage.RANK_GENERATE / recommendations_personal 
    - похожие объекты - Stage.GENERATE_SIMILAR_ITEMS / similar_recommendations
    - топ-популярных - Stage.GENERATE_CANDIDATES_TOP_100_POPULAR / top_100_popular_recommendations
    
- публикация файлов:
    - обновляем хранилище сервиса рекомендаций (локальное), которое использует сервис для обработки API-запросов
        - ./data/recsys/
    - [TODO] сохраняем в запуске Mlflow
    - фиксируем итоги в манифесте (manifest.json) - какие файлы данных сформированы, на каком этапе и куда записаны

- обновление модели
    - сохраняем версию модели в запуске Mlflow
    - обновляем статус на Production

Результирующие файлы:
- manifest.json - [новый] итоговый манифест релеза датасетов с рекомендациями и моделью

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /release_model - данные для релиза модели
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

from datetime import date
import numpy as np
import pandas as pd
import polars as pl

# local imports
from pipeline.utils import logging_config
import utils, model_utils
from pipeline.utils import pipeline_utils
from pipeline.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.RANK_GENERATE
CURRENT_STAGE = Stage.RELEASE_MODEL

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # проверка, что quality-gate пройден
    release_approved = pipeline_utils.check_quality_gate_passed()

    if release_approved == False:
        log.info(f'release did not pass quality gate - skip this stage (release_approved = {release_approved})')
        return
    
    log.info(f'release has successfully passed quality gate - execute this stage (release_approved = {release_approved})')

    release_datasets(current_date)
    release_mlflow_model()


def release_datasets(current_date: date):
    '''
    Публикация датасетов с рекомендациями в хранилище сервиса рекомендаций
    '''
    log.debug('release_datasets()')

    #  настройки хранилища сервиса рекомендаций (см .env-файл)
    # APP_ML_MODEL_PATH_RECOMMENDATIONS_PERSONAL = data/recsys/recommendations_personal.parquet
    # APP_ML_MODEL_PATH_TOP_100_POPULAR_RECOMMENDATIONS = data/recsys/top_100_popular_recommendations.parquet
    # APP_CONTENT_PATH_SIMILAR_RECOMMENDATIONS=data/recsys/similar_recommendations.parquet

    path_personal = utils._get_param('APP_ML_MODEL_PATH_RECOMMENDATIONS_PERSONAL')
    path_top_popular = utils._get_param('APP_ML_MODEL_PATH_TOP_100_POPULAR_RECOMMENDATIONS')
    path_similar = utils._get_param('APP_CONTENT_PATH_SIMILAR_RECOMMENDATIONS')

    # формируем манифест
    data_config = [
        (DatasetName.RECOMMENDATIONS_PERSONAL, Stage.RANK_GENERATE, path_personal),
        (DatasetName.TOP_100_POPULAR_RECOMMENDATIONS, Stage.GENERATE_CANDIDATES_TOP_100_POPULAR, path_top_popular),
        (DatasetName.SIMILAR_RECOMMENDATIONS, Stage.GENERATE_SIMILAR_ITEMS, path_similar),
    ]

    manifest = []
    for (name,src,dst) in data_config:
        # загружаем файл
        lf = pipeline_utils.data_load_pl_dataset(src, name, current_date)   
        
        # сохраняем файл
        lf.sink_parquet(f'{dst}')

        # фиксируем протокол
        manifest.append(
        {
            "dataset": {
                "name": name.value,
                "size": f'{lf.select(pl.len()).collect().item():,}',
                "src": src.value,
                "dst": dst
            }
        })

    # сохраняем итоговый манифест
    pipeline_utils.data_save_json(CURRENT_STAGE, manifest, 'manifest.json', current_date)

def release_mlflow_model():
    '''
    Публикация версии модели в Mlflow и присвоение ей статуса Production
    '''
    
    #[TODO]