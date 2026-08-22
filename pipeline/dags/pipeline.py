'''
Этап 6 - Пайплан дообучения модели.

Выполняет следующий набор шагов:
- выделение новой порцию исторических данных со сдвигом временного окна
    - категории (не меняются)
    - товары и свойства (продуктовый каталог)
    - события
- очистка данных
- трансформация данных
- разделение на тренирочовную и тестовую часть
- формирование кандидатов (ALS, content, popular)
- фильтрация кандидатов
- подготовка признаков для ранжирования
- обучение модели ранжирования
- валидация метрик
- сохранение метаданных (срез данных, модели, параметры, метрики, статус)
- обновление модели в продакшен

Все этапы и логика в ручном режиме апробированы на "Этапе 4. Моделирование", большая часть рутины вынесена в `utils.py` и `model_utils.py`.

'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import date, datetime, timedelta
# model
from implicit.als import AlternatingLeastSquares
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
import polars as pl
from catboost import CatBoostClassifier

# local imports
from pipeline.dags.utils import logging_config
from pipeline.dags.steps import step_extract_new_data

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
pipeline_days_delta = 10

def get_current_run_date() -> date:
    '''
    Имитация текущей даты запуска
    '''
    return date(2015, 8, 26)

def get_last_run_date() -> date:
    '''
    Имитация предыдущей дата выполнения пайплайна
    '''
    return date(2015, 8, 16)

def check_next_run_interval(current_date: date, last_run_date: date) -> bool:
    '''
    Проверка что прошло достаточно времени, чтобы запустить новый пайплайн обучения
    '''
    days_past = current_date - last_run_date
    log.debug(f'days_past = {days_past}')

    return days_past >= timedelta(days=pipeline_days_delta)

last_run_date = get_last_run_date()
current_date = get_current_run_date()
current_run_permitted = check_next_run_interval(current_date, last_run_date)

######

if '__main__' == __name__:
    log.debug('run pieline')
    log.debug(f'current_date = {current_date}, last_run_date = {last_run_date}, current_run_permitted = {current_run_permitted}')

    if current_run_permitted:
        step_extract_new_data.step_execute(current_date)
        # step_2_clean_data()
        # step_3_transform_data()
        # step_4_train_test_split()
        # step_5_candidates_generate()
        # step_6_candidates_filter()
        # step_7_features_generate()
        # step_8_rank_train()
        # step_9_metrics_collect()
        # step_10_metrics_validate()
        # step_11_metadata_update()
        # step_12_ml_model_update()

    else:
        log.info(f'too early run pipeline attempt - less than [{pipeline_days_delta}] days past')