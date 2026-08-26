'''
Этап 6 проекта - Пайплан дообучения модели.
Все этапы и логика в ручном режиме апробированы на "Этапе 4. Моделирование" (большая часть рутины реализована в `utils.py` и `model_utils.py`)

Выполняет следующий набор шагов:
- EXTRACT - извлечение новой порции исторических данных со сдвигом временного окна
- CLEAN - очистка данных
- TRANSFORM - трансформация данных для подготовки модели
- GENERATE_CANDIDATES_ALS - генерация кандидатов рекомендаций методом коллаборативной фильтрации (модель ALS)
- FILTER_CANDIDATES_ALS - фильтрация ALS-кандидатов, оставляем только актуальные объекты в продуктовом каталоге
- GENERATE_CANDIDATES_CONTENT_PREPARE - подготовка данных для генерации кандидатов контентных рекомендаций на основе профиля пользователя 
- GENERATE_CANDIDATES_CONTENT_EXECUTE - расчет рекомендаций для пользователей на основе близости профиля пользователя и актуальных векторов объектов
- GENERATE_CANDIDATES_TOP_POPULAR - генарация кандитов рекомендаций - топ-популярных

- формирование кандидатов (ALS, content, popular)
- фильтрация кандидатов

- подготовка признаков для ранжирования
- обучение модели ранжирования
- валидация метрик
- сохранение метаданных (срез данных, модели, параметры, метрики, статус)
- обновление модели в продакшен

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /source - источники данных
                - /initial - исходный источник данных - ссылка на data/initial
                - /v_{current_run_date} - очередной запуск пайплайна - актуальные данные на дату
            - /clean - очищенные данные
                - /v_{current_run_date}
            - /transform - трансформированные данные для модели
                - /v_{current_run_date}
            - /generate_als - коллаборативные персональные рекомендации ALS
                - /v_{current_run_date}


'''
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta

# local imports
from pipeline.dags.utils import logging_config, pipeline_utils
from pipeline.dags.steps import (
    step_extract_new_data, 
    step_clean_data,
    step_transform_data, 
    step_generate_candidates_als, 
    step_filter_candidates_als,
    step_generate_similar_als,
    step_generate_candidates_content_prepare, 
    step_generate_candidates_content_execute,
    step_generate_candidates_top_popular,
    step_generate_rank_features,
    step_rank_train,
    step_rank_metrics
)

######## Logging setup
logging_config.root_config()
log = logging_config.create_logger(__name__)

######## Random state 
RANDOM_STATE = 19
np.random.seed(RANDOM_STATE)

###### Расписание запуска
"""
Правила расписания и временного окна:
 - запуск производится с интервалом в 10 дней от даты предыдущего запуска (или даты начала)
 - данные для обучения кандидатов извлекаются с глубиной временного окна размером 90 дней + 15 дней на тестирование
 
Первичная подготовка
    - ML-модель сформирована и изначально обучена на периоде с 03.05.2015 - по 01.08.2015 (90 дней)
    - тестирование выполнено на периоде с 01.08.2015 по 16.08.2015 (15 дней)
    - дата первичного запуска = 16.08.2015 (-15 дней тестирование, -90 дней обучение)

Таким образом, первый запуск дообучения должен начаться через 10 дней - 26.08.2015

Если запуск произошел менее чем 10 дней от предыдущей даты, то не запускаем пайплайн
"""
# интервал времени для повторного запуска пайплайна
schedule_pipeline_days_delta = 10

last_run_date = pipeline_utils.schedule_get_last_run_date()
current_date = pipeline_utils.schedule_get_current_run_date()
current_run_permitted = pipeline_utils.schedule_check_next_run_interval(current_date, last_run_date, schedule_pipeline_days_delta)

######

if '__main__' == __name__:
    log.debug('run pieline')
    log.debug(f'current_date = {current_date}, last_run_date = {last_run_date}, current_run_permitted = {current_run_permitted}')

    if current_run_permitted:
        #step_extract_new_data.step_execute(current_date)
        #step_clean_data.step_execute(current_date)
        #step_transform_data.step_execute(current_date)
        #step_generate_candidates_als.step_execute(current_date)
        #step_filter_candidates_als.step_execute(current_date)
        #step_generate_similar_als.step_execute(current_date)
        #step_generate_candidates_content_prepare.step_execute(current_date)
        #step_generate_candidates_content_execute.step_execute(current_date)
        #step_generate_candidates_top_popular.step_execute(current_date)
        #step_generate_rank_features.step_execute(current_date)
        #step_rank_train.step_execute(current_date)
        step_rank_metrics.step_execute(current_date)

        #step_10_metrics_validate()
        #step_8_rank_generate()
        
        # step_11_metadata_update()
        # step_12_ml_model_update()

    else:
        log.info(f'too early run pipeline attempt - less than [{schedule_pipeline_days_delta}] days past')