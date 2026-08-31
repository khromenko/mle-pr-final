"""
Этап пайплайна - Stage.GENERATE_CANDIDATES_ALS - генерация кандидатов персональных рекомендаций методом коллаборативной фильтрации (ALS модель).

Алгоритм работы:
- разделяем данные назад во времени на train/test согласно временному окну:
    - 90 дней - обучение кандидатов - достаточно, чтобы заново обучить модель (с периодичностью раз в 10 дней)
    - 15 дней на тестирование кандидатов, из них:
        - 10 дней - обучение ранжирования
        - 5 дней - тестировние ранжирования
- обучаем модель implicit ALS
- генерируем рекомендации для всех пользователей train-сета (работает 5 мин)
- сохраняем датасет с полученными рекомендациями

Результирующие файлы:
- als_recommendations_raw - [новый] сгенерированные кандидаты (без фильтрации)
- model_als - [новый] бинарный файл обученной модели (без матрицы user-2-items)
- item_encoder - [новый] маппинг itemid для user-2-items матрицы (json)

Структура директорий для данных:
- pipeline
    - /artifacts - хранения всех артефактов пайплайна
        - /data - хранения данных
            - /generate_als - хранение рекомендаций ALS
                - /v_2015.xx.xx - хранилище для запусков в дату xxx


"""

from datetime import date, timedelta
import pandas as pd
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from typing import Tuple
import threadpoolctl

# local imports
from my_project_recsys.utils import model_utils, pipeline_utils, logging_config
from my_project_recsys.utils.pipeline_utils import Stage, DatasetName

######## common setup
log = logging_config.create_logger(__name__)

PREV_STAGE = Stage.TRANSFORM
CURRENT_STAGE = Stage.GENERATE_CANDIDATES_ALS

def step_execute(current_date: date):
    log.debug(f'------ {CURRENT_STAGE}: start step execution, current_date = {current_date}')

    # разделяем train/test данные
    events_df = pipeline_utils.data_load_dataset(PREV_STAGE, DatasetName.EVENT, current_date)
    events_train, events_test = pipeline_utils.split_events(current_date, events_df)
    
    # рассчитаем баллы рейтинга itemid за вклад по каждому типу событий
    events_train_ratings = model_utils.calc_user_item_ratings(events_train)
    
    # формирмируем маппинг индентификаторов пользователей
    user_encoder, user_reverse_encoder = model_utils.make_id_encoders(events_train['userid'])
    log.debug(f'user mapping size = {len(user_encoder)}')    

    # формирмируем маппинг индентификаторов объектов
    item_encoder, item_reverse_encoder = model_utils.make_id_encoders(events_train['itemid'])
    log.debug(f'item mapping size = {len(item_encoder)}')    
    
    # формируем матрицу user-2-item
    user_items_csr = sparse.csr_matrix(
        (events_train_ratings['rating'], # data = ratings
            (
                events_train_ratings['userid'].map(user_encoder), # rows indices = users id encoded
                events_train_ratings['itemid'].map(item_encoder), # cols indices = items id encoded
            )
        ),
        shape=(len(user_encoder), len(item_encoder)), dtype='int16'
    )
    log.debug(f'user_items_csr matrix = {user_items_csr.shape}')

    # обучение модели
    model_als = fit_model(user_items_csr)
    
    # генерация рекомендаций (5 мин)
    item_ids_enc, scores_als = generate_recommendations(model_als, user_encoder, user_items_csr)

    # преобразование идентификтаторов и формирование датасета
    als_recommendations = make_recommendations_dataset(user_encoder, user_reverse_encoder, item_ids_enc, item_reverse_encoder, scores_als)
    log.debug(f'als_recommendations shape = {als_recommendations.shape}')
    log.debug(f'als_recommendations tail(5): \n {als_recommendations.tail(5)}')
    
    # сохраним результат
    pipeline_utils.data_save_dataset(CURRENT_STAGE, als_recommendations, DatasetName.ALS_RECOMMENDATIONS_RAW, current_date)
    pipeline_utils.data_save_id_encoder(CURRENT_STAGE, item_encoder, 'item_encoder', current_date)
    pipeline_utils.model_save_als(CURRENT_STAGE, model_als, current_date)
    
    
def fit_model(user_items_csr: sparse.csr_matrix) -> AlternatingLeastSquares:
    '''
    Обучение модели ALS
    '''
    log.debug('fit_model()')

    # [TODO] get from repo/metadata - гиперпараметры со стадии разработки модели 
    # - фиксированы - не меняются каждый раз
    model_params = {
        'factors': 50,          # default = 100
        'iterations': 15,       # default = 15
        'regularization': 5,    # default = 0.01
        'random_state': pipeline_utils.RANDOM_STATE
    }

    # to stop warnings ('RuntimeWarning: OpenBLAS is configured to use 4 threads. It is highly recommended to disable its internal threadpool')
    threadpoolctl.threadpool_limits(1, "blas")

    # init model
    model_als = AlternatingLeastSquares(factors=model_params['factors'], regularization=model_params['regularization'], random_state=model_params['random_state'])

    # fit model
    model_als.fit(user_items_csr)    

    return model_als

def generate_recommendations(model_als: AlternatingLeastSquares, user_encoder: dict, user_items_csr: sparse.csr_matrix) -> Tuple[list, list]:
    '''
    Генерация рекомендаций на обученной модели (работает 5 минут)
    '''
    log.debug('generate_recommendations()')

    item_ids_enc, scores_als = model_als.recommend(userid=list(user_encoder.values()), user_items=user_items_csr, N=100, filter_already_liked_items=True)

    return item_ids_enc, scores_als

def make_recommendations_dataset(user_encoder: dict, user_reverse_encoder: dict, item_ids_enc: list, item_reverse_encoder: list, scores_als: list):
    '''
    Раскодирование идентификаторов и сборка датасета результата генерации рекомендаций (работает 3.5 мин)
    '''
    log.debug('make_recommendations_dataset()')
    
    # преобразуем полученные рекомендации в табличный формат (занимает 3.1 мин)
    user_ids_encoded = list(user_encoder.values())

    als_recommendations = pd.DataFrame({
        "user_id_enc": user_ids_encoded,
        "item_id_enc": item_ids_enc.tolist(), 
        "score": scores_als.tolist()})

    
    # распакуем топ-100 объектов и их рейтинги в отдельные столбцы
    als_recommendations = als_recommendations.explode(["item_id_enc", "score"], ignore_index=True)
    # [REVIEW] - Можно лучше - Рекомендую использовать pandas.concat или numpy для сборки результата по частям, либо использовать polars с ленивыми вычислениями.


    # приводим типы данных
    als_recommendations["item_id_enc"] = als_recommendations["item_id_enc"].astype("int")
    als_recommendations["score"] = als_recommendations["score"].astype("float")

    # получаем изначальные идентификаторы
    userids = [user_reverse_encoder[i] for i in als_recommendations["user_id_enc"]]
    itemids = [item_reverse_encoder[i] for i in als_recommendations["item_id_enc"]]

    als_recommendations["userid"] = userids
    als_recommendations["itemid"] = itemids

    # удаляем лишнее
    als_recommendations = als_recommendations.drop(columns=["user_id_enc", "item_id_enc"])

    # меняем порядок колонок для удобства и сортируем для каждого пользователя по убыванию рейтинга
    als_recommendations = als_recommendations[['userid', 'itemid', 'score']].sort_values(by=['userid', 'score'], ascending=(True, False))

    # сохраняем в файл
    return als_recommendations