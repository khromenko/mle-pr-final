"""
Этап пайплайна - Stage.FILTER_CANDIDATES_ALS - фильтрация ALS-кандидатов.

Алгоритм работы:
- фильтрация недоступных товаров 
    - ALS-обучен на полной матрице user-2-item для выявления скрытых факторов
    - при этом за прошедший период часть объектов (товаров) стала недоступной в продуктовом каталоге
    - поэтому необходимо оставить рекомендации только доступных в каталоге объектов

Результирующие файлы:
- als_recommendations - [новый] отфильтрованные ALS-рекомендации

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_als - хранение рекомендаций ALS
                - /v_2015.xx.xx - хранилище для запусков в дату xxx


"""

from datetime import date, timedelta
import pandas as pd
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

PREV_STAGE = Stage.GENERATE_CANDIDATES_ALS
CURRENT_STAGE = Stage.FILTER_CANDIDATES_ALS

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # загружаем подготовленные рекомендации
    als_recommendations_raw = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.ALS_RECOMMENDATIONS_RAW, current_date)
    
    len_recs_init = als_recommendations_raw.shape[0]    
    log.debug(f'[als_recommendations_raw] rows init = {len_recs_init:,}')

    # фильтруем
    als_recommendations_available = pipeline_utils.filter_dataset_by_actual_catalog(current_date, als_recommendations_raw)

    len_recs_filtered = als_recommendations_available.shape[0]
    pipeline_utils.format_info_msg_delta_rows('filter [als recommendations] - available item catalog', len_recs_init, len_recs_filtered)

    # сохраняем  результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, als_recommendations_available, DatasetName.ALS_RECOMMENDATIONS, current_date)
    
