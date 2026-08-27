"""
Этап пайплайна - Dummy-Test - проверка, что задача запускается и выводит привествие в лог

Алгоритм работы:
- выводит в лог `Hello, from Airflow DAG`

"""

from datetime import date

# local imports
from pipeline.utils import logging_config

######## common setup
log = logging_config.create_logger(__name__)

hello_text = 'Hello, from Airflow DAG'

def step_execute(current_date: date):
    log.debug(f'------ DUMMY-TEST: start step execution, current_date = {current_date}')

    log.debug(hello_text)