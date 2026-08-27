'''
Этап 6 проекта - Пайплан дообучения модели.
Все этапы и логика в ручном режиме апробированы на "Этапе 4. Моделирование" (большая часть рутины реализована в `utils.py` и `model_utils.py`)

Выполняет следующий набор шагов:
- EXTRACT - извлечение новой порции исторических данных со сдвигом временного окна
- CLEAN - очистка данных
- TRANSFORM - трансформация данных для подготовки модели
- GENERATE_CANDIDATES_ALS - генерация кандидатов рекомендаций методом коллаборативной фильтрации (модель ALS)
- FILTER_CANDIDATES_ALS - фильтрация ALS-кандидатов, оставляем только актуальные объекты в продуктовом каталоге
- GENERATE_SIMILAR_ITEMS - генерация топ-100 похожих объектов для каждого объекта
- GENERATE_CANDIDATES_CONTENT_PREPARE - подготовка данных для генерации кандидатов контентных рекомендаций на основе профиля пользователя 
- GENERATE_CANDIDATES_CONTENT_EXECUTE - расчет рекомендаций для пользователей на основе близости профиля пользователя и актуальных векторов объектов
- GENERATE_CANDIDATES_TOP_POPULAR - генарация кандитов рекомендаций - топ-популярных
- GENERATE_RANK_FEATURES - генерация признаков для ранжирования кандидатов
- RANK_TRAIN - обучение модели ранжирования рекомендаций
- RANK_METRICS - сбор метрик модели ранжирования рекомендаций
- RANK_QUALITY_GATE - принятие решение о внедрении модели на основе полученных метрик
- RANK_GENERATE - подготовка финальных рекомендаци (ранжирование на новой модели)
- RELEASE_MODEL - внедрение модели в продакшен

Структура директорий для данных:
- `v_{current_run_date}` - наименование директории хранения "текущей" версий работы пайплайна в каждой из директорий этапа
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /source - источники данных
                - /initial - исходный источник данных - ссылка на data/initial
                - /v_{current_run_date} - очередной запуск пайплайна - актуальные данные на дату
            - /clean - очищенные данные
            - /transform - трансформированные данные для модели
            - /generate_als - коллаборативные персональные рекомендации ALS
            - /generate_similar - рекомендаций похожих объектов
            - /generate_content - контентные рекомендации
            - /generate_top_popular - рекомендации топ-популярных объектов
            - /generate_rank_features - признаки для ранжирования
            - /rank_train - обучение модели ранжирования
            - /rank_metrics - сбор метрик модели ранжирования
            - /release_model - данные для релиза модели

'''
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta

# local imports
from my_project_recsys.tasks import step_clean_data, step_extract_new_data, step_filter_candidates_als, step_generate_candidates_als, step_generate_candidates_content_execute, step_generate_candidates_content_prepare, step_generate_candidates_top_popular, step_generate_rank_features, step_generate_similar_als, step_rank_generate, step_rank_metrics, step_rank_quality_gate, step_rank_train, step_release_model
from my_project_recsys.tasks import step_transform_data
from my_project_recsys.utils import logging_config
from my_project_recsys.utils import pipeline_utils
from my_project_recsys.tasks import (
    step_dummy_test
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

last_run_date = pipeline_utils.fake_schedule_get_last_run_date()
current_date = pipeline_utils.fake_schedule_get_current_run_date()
current_run_permitted = pipeline_utils.schedule_check_next_run_interval(current_date, last_run_date, schedule_pipeline_days_delta)

######

def run_pipeline():
    log.debug('run_pipeline()')

    step_dummy_test.step_execute(current_date)
    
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
    #step_rank_metrics.step_execute(current_date)
    #step_rank_quality_gate.step_execute(current_date)
    #step_rank_generate.step_execute(current_date)
    #step_release_model.step_execute(current_date)    

if '__main__' == __name__:
    log.debug('run as python-file __main__')
    log.debug(f'current_date = {current_date}, last_run_date = {last_run_date}, current_run_permitted = {current_run_permitted}')

    if current_run_permitted:
        run_pipeline()        
    else:
        log.info(f'too early run pipeline attempt - less than [{schedule_pipeline_days_delta}] days past')