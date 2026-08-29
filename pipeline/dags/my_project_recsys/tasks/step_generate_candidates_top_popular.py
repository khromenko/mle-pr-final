"""
Этап пайплайна - Stage.GENERATE_CANDIDATES_TOP_POPULAR - генерация кандидатов персональных рекомендаций топ-популярных объектов

Алгоритм работы:
- отбор топ-100 популярных объектов по критерию - количество событий добавления в корзину на текущем временном окне
- фильтрация результата, чтобы оставить только актуальные объекты
- формирование кандидатов рекомендаций для каждого пользователя для последующего ранжирования
- сохранение топ-100 объектов для использования в сервисе рекомендаций "холодным" пользователям

- сохранение результата
    - датасет рекомендаций кандидатов - top_100_popular_recommendations
    - датасет топ-100 популярных объектов 

Результирующие файлы:
- top_100_popular_recommendations - [новый] сгенерированные кандидаты топ-100 популярных объектов
- items_top_100_popular - [новый] топ-100 популярных объектов

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_top_popular - хранение рекомендаций топ-популярных объектов
                - /v_2015.xx.xx - хранилище для запусков в дату xxx


"""

from datetime import date, timedelta
import pandas as pd
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from typing import Tuple

# local imports
from my_project_recsys.utils import model_utils, pipeline_utils, logging_config
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName


######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.TRANSFORM
CURRENT_STAGE = Stage.GENERATE_CANDIDATES_TOP_100_POPULAR

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # разделяем train/test данные
    events_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.EVENT, current_date)
    events_train, _ = pipeline_utils.split_events(current_date, events_df)
    
    # сформируем топ-100 популярных объектов (критерий - количество событий добавления в корзину)
    items_top_100 = model_utils.get_top_100_popular_items(events_train)
    
    # сформируем рекомендации для каждого пользователя путем добавления топ-популярных 
    users = events_train[['userid']].drop_duplicates()
    log.debug(f'users size = {users.shape[0]:,}')

    top_100_popular_recommendations = (users        
        .join(items_top_100[['itemid', 'score']], how='cross') 
        .astype({'userid': 'int32', 'itemid': 'int32', 'score': 'float32'})
    )
    log.debug(f'top_100_popular_recommendations total size = {top_100_popular_recommendations.shape[0]:,}')

    # актуальный каталог
    items_catalog = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.ITEM_CATALOG, current_date)
    
    # выполняем фильтрацию
    top_100_popular_recommendations = top_100_popular_recommendations[top_100_popular_recommendations['itemid'].isin(items_catalog['itemid'])]

    log.debug(f'top_100_popular_recommendations filtered size = {top_100_popular_recommendations.shape[0]:,}')

    # сформируем топ-100 популярных объектов для холодных пользователей
    events_train_actual = events_train[events_train['itemid'].isin(items_catalog['itemid'])] 
    items_top_100_popular = model_utils.get_top_100_popular_items(events_train_actual)

    # сохраняем результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, top_100_popular_recommendations, DatasetName.TOP_100_POPULAR_RECOMMENDATIONS, current_date)
    pipeline_utils.data_save_dataset(CURRENT_STAGE, items_top_100_popular, DatasetName.ITEMS_TOP_100_POPULAR, current_date)