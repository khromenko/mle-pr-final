"""
Этап пайплайна - Stage.RANK_QUALITY_GATE - принятие решение о внедрении модели на основе полученных метрик

Алгоритм работы:
- проверка, что новая модель не упала в качестве более чем на 5% по метрике NDCG
- если качество деградировало более, чем на 5% - то модель не внедряется
- если качество не ухудшилось более, чем на 5% - то модель внедряется
- метаданные по проверке сохраняются в текущую директорию версии пайплайна
- в случае успеха, метаданные также сохрнаяются в корень директории для сверки со следующими версиями пайплайна

Результирующие файлы:
- approval_result - [новый] json с метаданными по принятию решения на основе сверки качества NDCG@10
- approval_result_new - [новый] - json с метаданными по принятию решения на основе сверки качества NDCG@10 - актуальная копия по текущему пайплайну в корне директории

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /rank_quality_gate - оценка качества модели по метрикам
                - /v_2015.xx.xx - хранилище для запусков в дату xxx

"""

from datetime import date

# local imports
from my_project_recsys.utils import pipeline_utils
from my_project_recsys.utils.pipeline_utils import Stage
from my_project_recsys.utils import logging_config

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.RANK_METRICS
CURRENT_STAGE = Stage.RANK_QUALITY_GATE

def step_execute(current_date: date) -> bool:
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # метрики текущего пайплайна
    metrics_at_10_current = pipeline_utils.data_load_json(PREV_STAGE, 'metrics_at_10', current_date)
    ndcg_current = metrics_at_10_current['NDCG']
    # [REVIEW] - Отлично - Качественная реализация механизма Quality Gate и сохранение метаданных!

    # результат оценки предыдущего актуального пайплайна - находится в корне
    approval_result_previous = pipeline_utils.data_load_json(CURRENT_STAGE, 'approval_result', None)
    ndcg_previous = approval_result_previous['metrics']['metrics_at_10_current']['NDCG']

    ndcg_delta = round((ndcg_previous - ndcg_current) / ndcg_previous,6)
    downgrade = ndcg_delta > 0
    release_approved = ndcg_delta <= 0.05
    
    log.debug(f'ndcg@10 current = {ndcg_current:.6}, previous = {ndcg_previous:.6}, {"downgrade" if downgrade else "upgrade"} = {100*abs(ndcg_delta):.2}%, release_approved = {release_approved}')

    if not release_approved:
        log.warning(f'ndcg@10 approval = downgrade more than 5% - model will not be released (gate pass = {release_approved})')
    else:
        log.info(f'ndcg@10 approval = quality is stable - model approved for release (gate pass = {release_approved})')

    approval_result = {
        'pipeline_version': current_date.isoformat(),
        'ndcg_delta': ndcg_delta,
        'downgrade': downgrade,
        'release_approved': release_approved,
        'metrics': {
            'metrics_at_10_current': metrics_at_10_current,
            'metrics_at_10_previous': approval_result_previous['metrics']['metrics_at_10_current']
        }
    }

    # сохраняем результат
    # текущая директория пайплайна
    pipeline_utils.data_save_json(CURRENT_STAGE, approval_result, 'approval_result', current_date)  
    
    # для успешной модели также выкладываем новый протокол
    # удаление прошлого протокола необходимо выполнить после успешного внедрения модели
    if release_approved:
        pipeline_utils.data_save_json(CURRENT_STAGE, approval_result, 'approval_result_new', None)  
    
    return release_approved