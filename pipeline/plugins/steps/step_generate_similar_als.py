"""
Этап пайплайна - Stage.GENERATE_SIMILAR_ALS - генерация топ-100 похожих объектов для каждого объекта

Применение
- в онлайн рекомендациях, когд нужно подобрать в моменте похожие объекты в ответ на действия пользователя

Алгоритм работы:
- формируем для каждого объекта 100 похожих согласно обученной ALS модели 

Результирующие файлы:
- similar_recommendations - [новый] датасет топ-100 похожих объектов для каждого объекта

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_similar - хранение рекомендаций похожих объектов
                - /v_2015.xx.xx - хранилище для запусков в дату xxx


"""

from datetime import date, timedelta
import pandas as pd
import numpy as np
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from typing import Tuple
import threadpoolctl

# local imports
import model_utils
from pipeline.utils import pipeline_utils
from pipeline.utils.pipeline_utils import Stage, DatasetName
from pipeline.utils import logging_config

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.FILTER_CANDIDATES_ALS
CURRENT_STAGE = Stage.GENERATE_SIMILAR_ITEMS

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # загружаем подготовленные на этапе Stage.GENERATE_CANDIDATES_ALS кодировщик itemid
    # запускаем генерацию
    
    item_encoder, item_reverse_encoder = pipeline_utils.data_load_id_encoder(Stage.GENERATE_CANDIDATES_ALS, 'item_encoder', current_date)

    # расчитываем 100 похожих для каждого объекта
    sim_item_ids_enc, sim_scores_als = generate(current_date, item_encoder)
    
    # формируем результат в виде датасета
    sim_recs_als = make_dataset(sim_item_ids_enc, sim_scores_als, item_encoder, item_reverse_encoder)

    # Фильтрация недоступных товаров
    sim_recs_als = pipeline_utils.filter_dataset_by_actual_catalog(current_date, sim_recs_als, field_name='itemid')
    sim_recs_als = pipeline_utils.filter_dataset_by_actual_catalog(current_date, sim_recs_als, field_name='sim_itemid')
    
    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, sim_recs_als, DatasetName.SIMILAR_RECOMMENDATIONS, current_date)

def generate(current_date: date, item_encoder: dict) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Генерация рекомендаций (работает 5 мин)

    Return 
        - sim_item_ids_enc, sim_scores_als
    '''
    log.debug('generate()')

    # to stop warnings ('RuntimeWarning: OpenBLAS is configured to use 4 threads. It is highly recommended to disable its internal threadpool')
    threadpoolctl.threadpool_limits(1, "blas")

    # загружаем подготовленные на этапе Stage.GENERATE_CANDIDATES_ALS обученную als-модель
    model_als = pipeline_utils.model_load_als(Stage.GENERATE_CANDIDATES_ALS, current_date)
    
    # расчитываем 100 похожих для каждого объекта
    sim_item_ids_enc, sim_scores_als = model_als.similar_items(itemid=list(item_encoder.values()), N=100)    
    
    return sim_item_ids_enc, sim_scores_als
    
def make_dataset(sim_item_ids_enc: np.ndarray, sim_scores_als: np.ndarray, item_encoder: dict, item_reverse_encoder: dict) -> pd.DataFrame:
    '''
    Формирует датасет с результатами рекомендаций
    '''
    log.debug('make_dataset()')

    # собираем результат в виде датасета
    sim_recs_als = pd.DataFrame({
        "item_id_enc": list(item_encoder.values()),
        "sim_item_id_enc": sim_item_ids_enc.tolist(), 
        "score": sim_scores_als.tolist()})

    # распакуем топ-100 объектов и их рейтинги в отдельные столбцы
    sim_recs_als = (sim_recs_als 
        .explode(["sim_item_id_enc", "score"], ignore_index=True) 
        .astype({
            'item_id_enc': 'int32',
            'sim_item_id_enc': 'int32',
            'score': 'float32'
        })
    )

    # получаем изначальные идентификаторы
    itemids = [item_reverse_encoder[i] for i in sim_recs_als["item_id_enc"]]
    sim_itemids = [item_reverse_encoder[i] for i in sim_recs_als["sim_item_id_enc"]]

    sim_recs_als["itemid"] = itemids
    sim_recs_als["sim_itemid"] = sim_itemids

    # удаляем лишнее
    sim_recs_als = sim_recs_als.drop(columns=["item_id_enc", "sim_item_id_enc"])

    # меняем порядок колонок для удобства и сортируем для каждого объекта по убыванию рейтинга
    sim_recs_als = sim_recs_als[['itemid', 'sim_itemid', 'score']].sort_values(by=['itemid', 'score'], ascending=(True, False))

    # удаляем рекомендацию на самого себя
    sim_recs_als = sim_recs_als[sim_recs_als['itemid'] != sim_recs_als['sim_itemid']]

    return sim_recs_als

