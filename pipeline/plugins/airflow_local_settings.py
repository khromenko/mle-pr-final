import os
from copy import deepcopy
from airflow.config_templates.airflow_local_settings import DEFAULT_LOGGING_CONFIG

"""
Добавление кастомного логирования внутри Airflow - направляет debug логи custom/pipeline.log
"""

# Копируем стандартный конфиг Airflow
LOGGING_CONFIG = deepcopy(DEFAULT_LOGGING_CONFIG)

LOG_DIR =  "/opt/airflow/logs/custom"
os.makedirs(LOG_DIR, exist_ok=True)

# 1. Добавляем ваш кастомный хандлер в список доступных
LOGGING_CONFIG['handlers']['my_pipeline_file'] = {
    'class': 'logging.FileHandler',
    'formatter': 'airflow', 
    'filename': f'{LOG_DIR}/pipeline.log',
    'mode': 'a',
}

LOGGING_CONFIG["loggers"]["my_project_recsys"] = {
    "handlers": ["my_pipeline_file"],  
    "level": "DEBUG",
    # выключаем propagate, чтобы Airflow не перехватывал логи в stdout как WARNING
    "propagate": False,
}

LOGGING_CONFIG["loggers"]["pipeline"] = {
    "handlers": ["my_pipeline_file"],  
    "level": "DEBUG",
    # выключаем propagate, чтобы Airflow не перехватывал логи в stdout как WARNING
    "propagate": False,
}