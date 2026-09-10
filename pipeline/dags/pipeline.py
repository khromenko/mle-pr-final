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
- RELEASE_MLFLOW - сохранение результатов новой версии модели в Mlflow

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
            - /release_mlflow - результаты отправки в mlflow

'''
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta

# local imports

from my_project_recsys.utils import logging_config
from my_project_recsys.utils import pipeline_utils, utils
from my_project_recsys.tasks import (
    step_dummy_test,
    step_transform_data,
    step_clean_data, 
    step_extract_new_data, 
    step_filter_candidates_als, 
    step_generate_candidates_als, 
    step_generate_candidates_content_execute, 
    step_generate_candidates_content_prepare, 
    step_generate_candidates_top_popular, 
    step_generate_rank_features, 
    step_generate_similar_als, 
    step_rank_generate, 
    step_rank_metrics, 
    step_rank_quality_gate, 
    step_rank_train, 
    step_release_model,
    step_release_mlflow
)

###### Airflow
from airflow.decorators import dag, task
from datetime import datetime, timedelta
from airflow.decorators import task
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import get_current_context, ShortCircuitOperator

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

######## Logging setup
#logger_name = __name__
logging_config.root_config()
log = logging_config.create_logger('pipeline')    

######## Random state 
RANDOM_STATE = 19
np.random.seed(RANDOM_STATE)

# [REVIEW] - Отлично - Продуманная архитектура пайплайна. Молодец!

def check_schedule_interval_permitted(data_interval_end: datetime | None = None, dag_run = None, **kwargs) -> bool:
    """
    Проверка что прошло достаточно времени, чтобы запустить новый пайплайн обучения - должно пройти 10 дней от предыдущего успешного запуска
    """
    log.debug(f'check_schedule_interval() data_interval_end = {data_interval_end}, dag_run = {dag_run}')

    # 0. получаем контекст выполнения, чтобы гарантированно иметь доступ к dag_run
    context = get_current_context()
    if dag_run is None:
        dag_run = context.get("dag_run")
    if data_interval_end is None:
        data_interval_end = context.get("data_interval_end")

    # проверяем тип, чтобы статический анализатор знал, что дальше значение - datetime
    assert isinstance(data_interval_end, datetime), "data_interval_end is not set in the execution context"
    current_date = data_interval_end.date()

    # 1. находим предыдущий успешный запуск
    prev_run = dag_run.get_previous_dagrun(state="success") if dag_run is not None else None

    # 2. Если это самый первый запуск пайплайна, то сравнивать не с чем — берем из конфига (.env) дату старта модели
    if not prev_run:        
        start_date_str = utils._get_param('MODEL_START_DATE')
        last_run_date = datetime.fromisoformat(start_date_str).date()
        
        log.debug(f'No previous runs found - it is first - take model start date = {last_run_date}')
    else:
        last_run_date = prev_run.data_interval_end.date()

    # 3. Считаем разницу во времени от предыдущего успешного запуска
    days_past = (current_date - last_run_date).days
    
    current_run_permitted = pipeline_utils.schedule_check_next_run_interval(current_date, last_run_date, schedule_pipeline_days_delta)

    log.debug(f'current run logical date (data_interval_end): {current_date}')
    log.debug(f'previous success run date: {last_run_date}')
    log.debug(f'days delta: {days_past}')
    log.debug(f'run permitted: {current_run_permitted}')

    if not current_run_permitted:
        error_msg = f"skip this run: past [{days_past}] days, but should be 10"
        log.warning(error_msg)
        
        return False

    log.debug("Run permitted - start pipeline ...")
    return True

@dag(
    dag_id="my-recsys-pipeline",
    description="execute tasks for learning recomendation system ml-model, generate recomendations and deploy results to production",
    start_date=datetime(2015,8,16),
    schedule=timedelta(days=10),
    max_active_runs=1, # чтобы не запускать параллельно несколько задач (если нагонять прошлое Catchup = True)
    #end_date=datetime(2015,9,26),
    end_date=datetime(2026,9,26),
    catchup=False,
    tags=['mle-study'])
def run_pipeline():
    
    check_interval = ShortCircuitOperator(
        task_id="check_schedule_interval",
        python_callable=check_schedule_interval_permitted,
    )

    def _resolve_run_date() -> date:
        """
        Явно получает дату запуска (data_interval_end) из контекста выполнения Airflow,
        проверяет тип и возвращает date. Позволяет задачам не принимать параметр
        data_interval_end и избежать значения None.
        """
        context = get_current_context()
        data_interval_end = context.get("data_interval_end")
        assert isinstance(data_interval_end, datetime), "data_interval_end is not set in the execution context"
        return data_interval_end.date()
        
    @task
    def dummy_test():
        step_dummy_test.step_execute(_resolve_run_date())
    
    @task
    def extract_new_data():
        step_extract_new_data.step_execute(_resolve_run_date())

    @task
    def clean_data():
        step_clean_data.step_execute(_resolve_run_date())
    
    @task
    def transform_data():
        step_transform_data.step_execute(_resolve_run_date())

    @task
    def generate_candidates_als():
        step_generate_candidates_als.step_execute(_resolve_run_date())
        
    @task
    def filter_candidates_als():
        step_filter_candidates_als.step_execute(_resolve_run_date())

    @task
    def generate_similar_als():
        step_generate_similar_als.step_execute(_resolve_run_date())

    @task
    def generate_candidates_content_prepare():
        step_generate_candidates_content_prepare.step_execute(_resolve_run_date())

    @task
    def generate_candidates_content_execute():
        step_generate_candidates_content_execute.step_execute(_resolve_run_date())
    
    @task
    def generate_candidates_top_popular():
        step_generate_candidates_top_popular.step_execute(_resolve_run_date())

    @task
    def generate_rank_features():
        step_generate_rank_features.step_execute(_resolve_run_date())

    @task
    def rank_train():
        step_rank_train.step_execute(_resolve_run_date())
    
    @task
    def rank_metrics():
        step_rank_metrics.step_execute(_resolve_run_date())
    
   
    def check_model_quality() -> bool:
        return step_rank_quality_gate.step_execute(_resolve_run_date())

    rank_quality_gate = ShortCircuitOperator(
        task_id="new_model_quality_gate",
        python_callable=check_model_quality
    )

    @task
    def rank_generate():
        step_rank_generate.step_execute(_resolve_run_date())    

    @task
    def release_model():
        step_release_model.step_execute(_resolve_run_date())    
        
    @task
    def release_mlflow():
        step_release_mlflow.step_execute(_resolve_run_date())    

    # Execute pipeline

    (check_interval 
        #>> dummy_test() 
        >> extract_new_data() 
        >> clean_data() 
        >> transform_data() 
        >> generate_candidates_als()
        >> filter_candidates_als()
        >> generate_similar_als()
        >> generate_candidates_content_prepare()
        >> generate_candidates_content_execute()
        >> generate_candidates_top_popular()
        >> generate_rank_features()
        >> rank_train()
        >> rank_metrics()
        >> rank_quality_gate
        >> rank_generate()
        >> release_model()
        >> release_mlflow()
    )

ml_pipeline = run_pipeline()