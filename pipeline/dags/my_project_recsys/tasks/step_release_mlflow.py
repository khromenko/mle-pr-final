"""
Этап пайплайна - Stage.RELEASE_MLFLOW - сохранение результатов новой версии модели в Mlflow.

Важно - Mlflow сервер должен быть запущен и работать.
Настройки подключения к Mlflow-серверу находятся в .env_mlflow (надо их проверить и актуализировать).

Алгоритм работы:
- отправка результатов работы пайплайна в Mlflow
    - датасеты релиза (новые данные, отправленные в сервис рекомендации)
    - метаданные пайплайна и метрики
    
Результирующие файлы:
- run_info - [новый] - параметры запуска, в котором сохранены результаты

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /release_mlflow - результаты отправки в mlflow
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

import os
from datetime import date
from dotenv import load_dotenv
import mlflow

# local imports
from my_project_recsys.utils import utils, logging_config, pipeline_utils
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.RELEASE_MODEL
CURRENT_STAGE = Stage.RELEASE_MLFLOW

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    mlflow_client = connect_mlflow()

    EXPERIMENT_NAME = os.getenv('EXPERIMENT_NAME')
    RUN_NAME = f"pipeline-release-v_{current_date.isoformat()}"

    log.debug(f'EXPERIMENT_NAME = {EXPERIMENT_NAME}, RUN_NAME = {RUN_NAME}')        

    experiment_id = get_experiment_id(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=RUN_NAME, description=f'Обновление пайплайна - v_{current_date.isoformat()}' , experiment_id=experiment_id) as run:
        run_id = run.info.run_id
        print(f'run info: {run.info}')

        # метрики ранжирования 
        metrics_at_100 = pipeline_utils.data_load_json(Stage.RANK_METRICS, 'metrics_at_100', current_date)
        metrics_at_10 = pipeline_utils.data_load_json(Stage.RANK_METRICS, 'metrics_at_10', current_date)
                
        mlflow.log_metrics(metrics_at_10)
        # [REVIEW] - Отлично - Хорошо.

        mlflow.log_dict(metrics_at_100, artifact_file='artifacts/metrics/metrics_at_100.json')
        mlflow.log_dict(metrics_at_10, artifact_file='artifacts/metrics/metrics_at_10.json')

        # логирование метаданных валидации
        approval_result = pipeline_utils.data_load_json(Stage.RANK_QUALITY_GATE, 'approval_result', current_date)
        mlflow.log_dict(approval_result, artifact_file='artifacts/quality_gate/approval_result.json')
        
        ##### логирование результатов модели для применения в продакшен сервисе рекомендаций
        data_config = [
            (DatasetName.RECOMMENDATIONS_PERSONAL, Stage.RANK_GENERATE),
            (DatasetName.ITEMS_TOP_100_POPULAR, Stage.GENERATE_CANDIDATES_TOP_100_POPULAR),
            (DatasetName.SIMILAR_RECOMMENDATIONS, Stage.GENERATE_SIMILAR_ITEMS),
        ]
        for name, stage in data_config:
            path = f'{pipeline_utils.data_get_current_storage_directory(stage, current_date)}/{name.value}.parquet'
            mlflow.log_artifact(local_path=path, artifact_path=f'artifacts/recsys')
        
    ### ---
    run_info = mlflow_client.get_run(run_id=run_id)
    log.debug(f'run finish info: {run.info}')    

    # сохраним результат запуска
    pipeline_utils.data_save_json(CURRENT_STAGE, run_info.to_dictionary(), 'run_info', current_date)

def connect_mlflow() -> mlflow.MlflowClient:
    '''
    Подключение к mlflow серверу (см. .env_mlflow)
    '''
    log.debug('connect_mlflow()')
    load_dotenv(dotenv_path='.env_mlflow')

    TRACKING_SERVER_HOST = os.getenv('TRACKING_SERVER_HOST')
    TRACKING_SERVER_PORT = os.getenv('TRACKING_SERVER_PORT')

    MLFLOW_SERVER_URL = f'http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}'

    log.debug(f'TRACKING_SERVER_HOST = {TRACKING_SERVER_HOST}')
    log.debug(f'TRACKING_SERVER_PORT = {TRACKING_SERVER_PORT}')
    
    mlflow.set_tracking_uri(MLFLOW_SERVER_URL)
    mlflow.set_registry_uri(MLFLOW_SERVER_URL)

    mlflow_client = mlflow.MlflowClient(mlflow.get_tracking_uri(), mlflow.get_registry_uri())
    return mlflow_client

def get_experiment_id(exp_name):
    experiment = mlflow.get_experiment_by_name(exp_name)

    if not experiment:
        experiment_id = mlflow.create_experiment(exp_name)
    else:
        experiment_id = experiment.experiment_id

    return experiment_id