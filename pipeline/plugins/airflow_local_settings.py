import os
from copy import deepcopy
from airflow.config_templates.airflow_local_settings import DEFAULT_LOGGING_CONFIG

"""
Добавление кастомного логирования внутри Airflow - направляет debug логи custom/pipeline.log
"""

# local imports
from my_project_recsys.utils import utils

# Копируем стандартный конфиг Airflow
LOGGING_CONFIG = deepcopy(DEFAULT_LOGGING_CONFIG)

#LOG_DIR =  utils._get_path('ML_LOG_DIR')
LOG_DIR =  "/opt/airflow/logs/custom"
os.makedirs(LOG_DIR, exist_ok=True)

# 1. Добавляем ваш кастомный хандлер в список доступных
LOGGING_CONFIG['handlers']['my_pipeline_file'] = {
    'class': 'logging.FileHandler',
    'formatter': 'airflow', # или создайте свой в LOGGING_CONFIG['formatters']
    'filename': f'{LOG_DIR}/pipeline.log',
    'mode': 'a',
}

# 2. Подключаем этот хандлер к логгеру тасок Airflow
# При этом родной хандлер Airflow ('task') сохраняется, и UI не ломается!
LOGGING_CONFIG['loggers']['airflow.task']['handlers'].append('my_pipeline_file')
LOGGING_CONFIG['loggers']['airflow.task']['level'] = 'DEBUG'
