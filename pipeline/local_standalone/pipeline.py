'''
Этап 6 проекта - Пайплан дообучения модели.
Это альтернативный (вспомогательный) вариант запуска пайплайна для сугубо для целей отдладки вне инфраструктуры Airflow Docker
'''
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta

# local imports
from my_project_recsys.utils import logging_config, pipeline_utils
from my_project_recsys.tasks import (
    step_dummy_test,
    step_extract_new_data, 
    step_clean_data, 
    step_transform_data,
    step_generate_candidates_als, 
    step_filter_candidates_als, 
    step_generate_similar_als, 
    step_generate_candidates_top_popular, 
    step_generate_candidates_content_prepare, 
    step_generate_candidates_content_execute, 
    step_generate_rank_features, 
    step_rank_train, 
    step_rank_metrics, 
    step_rank_quality_gate, 
    step_rank_generate, 
    step_release_model,
    step_release_mlflow
)

######## Logging setup
logging_config.root_config()
log = logging_config.create_logger(__name__)

######## Random state 
RANDOM_STATE = 19
np.random.seed(RANDOM_STATE)

###### Расписание запуска
"""
.. 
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
    #step_release_mlflow.step_execute(current_date)    

if '__main__' == __name__:
    log.debug('run as python-file __main__')
    log.debug(f'current_date = {current_date}, last_run_date = {last_run_date}, current_run_permitted = {current_run_permitted}')

    if current_run_permitted:
        run_pipeline()        
    else:
        log.info(f'too early run pipeline attempt - less than [{schedule_pipeline_days_delta}] days past')