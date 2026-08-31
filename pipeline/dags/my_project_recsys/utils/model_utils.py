import pandas as pd
import polars as pl
import json
import numpy as np
import typing
from datetime import datetime, timedelta
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from sklearn.metrics import ndcg_score
from sklearn.preprocessing import normalize
import faiss
from catboost import CatBoostClassifier

# local imports
import my_project_recsys.utils.utils as utils

def _get_data_path_model():
    '''
    Корневая директория для всех датасетов и артефактов моделей - см. $DATA_PATH_MODEL
    '''
    return utils._get_path('DATA_PATH_MODEL')

def save_dataset_model(df: pd.DataFrame, name: str):
    '''
    Save dataset as a modeling result in $DATA_PATH_MODEL/{name}.parquet file
    '''
    data_path = _get_data_path_model()
    df.to_parquet(f'{data_path}/{name}.parquet')

def save_pl_dataset_model(lf: pl.LazyFrame, name: str):
    '''
    Save polars dataset as a modeling result in $DATA_PATH_MODEL/{name}.parquet file
    '''
    data_path = _get_data_path_model()
    lf.sink_parquet(f'{data_path}/{name}.parquet')

def load_dataset_model(name: str) -> pd.DataFrame:
    '''
    Load dataset as a modeling result from $DATA_PATH_MODEL/{name}.parquet file
    '''
    data_path = _get_data_path_model()
    return pd.read_parquet(f'{data_path}/{name}.parquet')

def load_pl_dataset_model(name: str) -> pl.LazyFrame:
    '''
    Load polars LazyFrame dataset as a modeling result from $DATA_PATH_MODEL/{name}.parquet file
    '''
    data_path = _get_data_path_model()
    return pl.scan_parquet(f'{data_path}/{name}.parquet')

def _dump_json(data, path, name):
    '''
    Save json data to file `{path}/{name}.json`
    '''
    with open(f'{path}/{name}.json', 'w', encoding='UTF-8') as f:
        json.dump(data, f, indent=4)

def _load_json(path, name):
    '''
    Load json data from file `{path}/{name}.json`
    '''
    with open(f'{path}/{name}.json', 'r', encoding='UTF-8') as f:
        data = json.load(f)
    
    return data

def event_train_test_split_window(events_df: pd.DataFrame, split_date) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Разделение `events_df` на тренировочную и тестовые части по дате с выделением временного окна.
    - временное окно обучения - 90 дней
    - окно тестирования - 15 дней

    return
        events_train, events_test
    '''
    window_90 = timedelta(days=90)
    window_15 = timedelta(days=15)
    
    # разделяем выборки
    events_train = events_df[
        (events_df['date'] >= split_date-window_90) &
        (events_df['date'] < split_date)
        ].copy()
    events_test = events_df[
        (events_df['date'] >= split_date) &
        (events_df['date'] < split_date + window_15)
         ].copy()

    return events_train, events_test

def event_train_test_rank_split(events_test_df: pd.DataFrame, train_period = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Разделение `events_test_df` на тренировочную и тестовые части для модели ранжирования, согласно окну тестирования в `train_period` дней.
    - предполагается соглашение, что `events_test_df` содержит данные за 15 дней
    - поэтому `train_period` равен 10 дней по-умолчанию - данные попадают в `events_rank_train`
    - оставшиеся дни (5 дней) попадают в `events_rank_test`
        
    return
        events_rank_train, events_rank_test
    '''
    # разделяем выборки
    events_rank_train = events_test_df[
        (events_test_df['date'] < events_test_df['date'].min() + timedelta(days=train_period))
        ].copy()
    
    events_rank_test = events_test_df.drop(events_rank_train.index)

    return events_rank_train, events_rank_test


def split_item_catalog(items_props_df: pd.DataFrame, split_date: datetime.date) -> pd.DataFrame :
    '''
    Процедура формирования продуктового каталога из первичного датасета свойств объектов на базе анализа признака `available`, как маркера актуальности объекта
    
    Args
        split_date - дата разделения событий на train/test, до которой необходимо отфильтровать объекты
    '''

    # отбираем все свойства меньше даты разделения
    items_props_split = items_props_df[items_props_df['timestamp'] < pd.to_datetime(split_date)]

    # 1 - соберем все уникальные объекты, которые встречались по датам в виде общей истории
    items_catalog_raw = (items_props_split
            .groupby('timestamp')['itemid'].unique()
            .reset_index()
            .explode('itemid')
            .reset_index(drop=True)
            .sort_values(by=['timestamp', 'itemid'])
    )

    # 2 - выделим явно историчность признака available из группы свойств
    items_available = utils.property_extract_item_property(items_props_split, prop='available')

    # 3 - соединим историчность объект и его историю признака available
    items_catalog_with_status = (items_catalog_raw
        .join(
            items_available.set_index(['timestamp', 'itemid']), 
            on=['timestamp', 'itemid'], 
            how='left')
        )

    # 4 - добавим последний (актуальный) статус
    items_catalog_with_status['last_status'] = items_catalog_with_status.groupby('itemid')['available'].transform('last')

    # 5 - заполним пустые значения 
    # - до установки первого статуса как 1, так как по-умолчанию считаем объект активным
    # - для повторных записи протанслируем последний установленный по дате

    # сначала делаем forward fill, чтобы заполнить впереди идущие пустые события последним актуальным
    items_catalog_with_status['available'] = items_catalog_with_status.groupby('itemid')['available'].transform('ffill')

    # затем заполняем оставшиеся пустые значения вначале как 1 по-умолчанию - это появление объекта до того, как был явно задан его статус
    items_catalog_with_status['available'] = items_catalog_with_status['available'].fillna(1)

    # 6 - осталось удалить дублирующие записи, которые унаследованы от п.1 и п.3, и оставить только уникальное изменение статуса
    items_catalog_with_status = items_catalog_with_status.drop_duplicates(subset=['itemid', 'available']).reset_index(drop=True)

    return items_catalog_with_status

        
def make_id_encoders(ids: pd.Series) -> tuple[dict, list]:
    '''
    Create id encoder mapping for applying with user-2-item csr matrix.

    Encoder is a dictionary with id as a unique name and it's index as a [encoded] value.

    Also create reverse encoder for this id

    params:
        ids - object id column from pandas Dataset
    
    return:
        user_mapping, user_reverse_mapping

        usage:
            endcoded = object_mapping[objectid]
            objectid = user_object_mapping[endcoded]
    see also:
        - dump_user_encoders()
        - load_user_encoders()            
    '''

    unique_ids = ids.unique()

    # map id to it's number
    # cast to int to safely dump to json-file
    mapping = {int(id): idx for idx, id in enumerate(unique_ids)}
    
    # reverse mapping take id by it's index number
    reverse_mapping = {idx: id for id, idx in mapping.items()}

    return mapping, reverse_mapping

def make_category_name_encoders(cat_names: list[str]) -> tuple[dict, list]:
    '''
    Create `category name` encoder mapping for applying with item-2-category csr matrix.
    
    Encoder is a dictionary with id as a unique name and it's index as a [encoded] value.

    Also create reverse encoder for this id

    params:
        cat_names - list of `category names` that comply to a pattern 'cat_levelX_{id}' in one-hot-encoded category hierarchy matrix.
    
    return:
        category_mapping, category_reverse_mapping

        usage:
            endcoded = category_mapping[cat_name]
            cat_name = category_reverse_mapping[endcoded]
    see also:
        - make_id_encoders() - is the same logic for item_id and user_id
                    
    '''

    # map name to it's number
    mapping = {name: idx for idx, name in enumerate(cat_names)}
    
    # reverse mapping take name by it's index number
    reverse_mapping = {idx: name for name, idx in mapping.items()}

    print(f'mapping created - size = {len(mapping)}')

    return mapping, reverse_mapping

def _load_id_encoders(name) -> tuple[dict, list]:
    '''
    Load id encoder mapping data from file

    return
        id_encoder, id_reverse_encoder
    '''    

    path = _get_data_path_model()
    id_encoder = _load_json(path, name)
    
    # cast back to int from str
    id_encoder = {int(id): idx for id, idx in id_encoder.items()}
    
    # cast back to int from str
    id_reverse_encoder = {idx: id for id, idx in id_encoder.items()}

    return id_encoder, id_reverse_encoder

def dump_user_encoders(user_encoder):
    '''
    Save user encoder mapping data to file
    '''    

    path = _get_data_path_model()
    _dump_json(user_encoder, path, 'user_encoder')

def dump_item_encoders(item_encoder, name = 'item_encoder'):
    '''
    Save item encoder mapping data to file
    '''    

    path = _get_data_path_model()
    _dump_json(item_encoder, path, name)

def load_user_encoders():
    '''
    Load user encoder mapping data from file
    '''    

    return _load_id_encoders('user_encoder')

def load_item_encoders(name = 'item_encoder'):
    '''
    Load item encoder mapping data from file
    '''    
    return _load_id_encoders(name)

def save_user2items_csr_matrix(user_items_csr: sparse.csr_matrix):
    '''
    Dump user2items csr matrix to a file `{MODEL_PATH}/user2items_csr.npz`
    '''
    path = _get_data_path_model()
    sparse.save_npz(f'{path}/user2items_csr.npz', user_items_csr)

def load_user2items_csr_matrix() -> sparse.csr_matrix:
    '''
    Load user2items csr matrix from a file `{MODEL_PATH}/user2items_csr.npz`
    '''
    path = _get_data_path_model()
    user_items_csr = sparse.load_npz(f'{path}/user2items_csr.npz')
    
    return user_items_csr

def save_model_als(model_als: AlternatingLeastSquares):
    '''
    Dump trained ALS model (fitted with user and items latent factors) in a file `{MODEL_PATH}/model_als.npz`
    '''
    path = _get_data_path_model()
    model_als.save(f'{path}/model_als.npz')

def load_model_als() -> AlternatingLeastSquares:
    '''
    Load trained ALS model (fitted with user and items latent factors) from a file `{MODEL_PATH}/model_als.npz`
    '''
    path = _get_data_path_model()
    model_als = AlternatingLeastSquares().load(f'{path}/model_als.npz')    
    return model_als

def save_recommendations_als_raw(als_recommendations_raw: tuple[list,list], type: typing.Literal['users','items'] = 'users'):
    '''
    Dump ALS recommendations for all users-2-items (type == `users`) or all similar items-2-items (type == `items`) to a file `{MODEL_PATH}/als_recommendations_raw_{type}.npz`
    '''
    path = _get_data_path_model()

    item_ids_enc = als_recommendations_raw[0]
    scores_als = als_recommendations_raw[1]

    np.savez_compressed(f'{path}/als_recommendations_raw_{type}.npz', item_ids=item_ids_enc, scores=scores_als)

def load_recommendations_als_raw(type: typing.Literal['users','items'] = 'users') -> tuple[list,list]:
    '''
    Load ALS recommendations for all users-2-items (type == `users`) or all similar items-2-items (type == `items`) from a file `{MODEL_PATH}/als_recommendations_raw_{type}.npz`

    return 
        (item_ids_enc, scores_als)
    '''
    path = _get_data_path_model()

    als_recommendations_raw = np.load(f'{path}/als_recommendations_raw_{type}.npz')    

    item_ids_enc = als_recommendations_raw['item_ids']
    scores_als = als_recommendations_raw['scores']

    return item_ids_enc, scores_als

def save_recommendations_als(als_recommendations_df: pd.DataFrame, type: typing.Literal['users','items'] = 'users'):
    '''
    Save dataset as a ALS model result in `$MODEL_PATH/recommendations_als_{type}.parquet` file.

    Use `type` to switch from user-2-items (`users`) or item-2-item (`items`)
    '''
    data_path = _get_data_path_model()
    als_recommendations_df.to_parquet(f'{data_path}/recommendations_als_{type}.parquet')    

def load_recommendations_als(type: typing.Literal['users','items'] = 'users') -> pd.DataFrame:
    '''
    Load dataset as a ALS model result in `$MODEL_PATH/recommendations_als_{type}.parquet` file.
    
    Use `type` to switch from user-2-items (`users`) or item-2-item (`items`)
    '''
    data_path = _get_data_path_model()
    als_recommendations_df = pd.read_parquet(f'{data_path}/recommendations_als_{type}.parquet')
    return als_recommendations_df

# [REVIEW] - Отлично - Вполне себе универсальный расчет рейтинга по типам событий.
def calc_user_item_ratings(events_train: pd.DataFrame) -> pd.DataFrame:
    '''
    Расчет рейтинга объектов для пользователей по количеству совершенных событий
    
    rating = (1 x view) + (3 x addtocart) + (5 x transaction)

    return
        user_item_events - развернутый датасет по пользователю, объектам, событиям и рейтингу каждого объекта
    '''

    # развернем события в сводную таблицу по userid, itemid для явного выделения типов событий
    user_item_events = utils.events_convert_to_user_item_event_counts(events_train).fillna(0)

    # рассчитаем баллы рейтинга itemid за вклад по каждому типу событий
    user_item_events['rating'] = 1*user_item_events['view'] + 3*user_item_events['addtocart'] + 5*user_item_events['transaction']

    return user_item_events

def get_common_user_items_dataset(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    '''
    Filter `df1` (ex. `test_dataset`) so that it contains only common users (`userid`) and items (`itemid`) that are exists in `df2` (ex: `train_dataset`)
    '''
    commons_df = df1[
        df1['userid'].isin(df2['userid']) &
        df1['itemid'].isin(df2['itemid'])
    ]
    return commons_df


def calc_metrics_confusion_matrix(events_rank_test: pd.DataFrame, recommendations: pd.DataFrame, top_k = 10) -> pd.DataFrame:
    '''
    Calculate confusion matrix for items seen in events_rank_test and exists in recomendations, 
    takes first max rating top_k items from recommendations

    Args
        - events_rank_test - real events for `userid` and `itemid` (and their implicit `score` means "1")
        - recommendations - recommendations for `userid` and top_k (max 100) `itemid` with `score` as a probability analog of user-item interaction
    
    Result 
        - gt - ground truth (item is in events)
        - pr - predicted item (item is in recommendations)
        - metrics
            - tp - true positive (item is in both events and recommendations)
            - fp - false positive (item is in recommendations but no in events)
            - fn - false negatinve (item is in events but no in recommendations)
    '''
    print(f'recommendations columns = {recommendations.columns}')


    # gt - "позитивные" объекты - явное наличие объекта в истории взаимодействия
    
    events_calc = events_rank_test[['userid', 'itemid']].set_index(['userid', 'itemid'])
    events_calc['gt'] = True

    # top_k
    recs = recommendations.groupby('userid').head(top_k)
    
    cm = recs.join(
        events_calc,
        on=['userid', 'itemid'],
        how='outer'
    )

    # удаляем дубли, так как события могли встречаться несколько раз
    print(f'remove duplicates by [userid, itemid] = {cm[cm.duplicated(subset=["userid", "itemid"])]["score"].count()}')

    cm = cm.drop_duplicates(subset=["userid", "itemid"])

    # order is broken after 'outer' join - restore sort order by model score
    cm = cm.sort_values('score', ascending=False)

    # заполним пустоты, что равнозначно отрицательному значению - т.к. не попал в merge
    cm['gt'] = cm['gt'].fillna(0).astype(bool)
    
    # pr - наличие рекомендаций по данному объекту
    cm['pr'] = cm['score'].notna()
        
    # tp - верное попадение
    cm['tp'] = cm['gt'] & cm['pr']

    # fp - неверное попадение
    cm['fp'] = ~cm['gt'] & cm['pr']

    # fn - неверное исключение
    cm['fn'] = cm['gt'] & ~cm['pr']

    return cm


def calc_metrics_precision_recall(confusion_matrix: pd.DataFrame) -> tuple[float, float]:
    '''
    Calculate precision and recall for given confusion matrix.
    Calc first for each user and return mean value for all matrix
    
    - precision = tp/(tp + fp)
    - recall = tp/(tp + fn)
    '''

    cm_grouper = confusion_matrix.groupby('userid')

    tp_count = cm_grouper['tp'].sum()
    fp_count = cm_grouper['fp'].sum()
    fn_count = cm_grouper['fn'].sum()

    # precision = tp/(tp + fp)
    precision_all = tp_count / (tp_count + fp_count)
    precision_mean = precision_all.mean()

    # recall = tp/(tp + fn)
    recall_all = tp_count / (tp_count + fn_count)
    recall_mean = recall_all.mean()

    return precision_mean, recall_mean

def calc_metrics_coverage(recommendations: pd.DataFrame, items_all: pd.DataFrame) -> float:
    '''
    Calcucalate coverage metric 
    - coverage = count(recommendations -> items) / count (items_all)
    '''
    coverage = recommendations['itemid'].nunique() / items_all['itemid'].nunique()
    return coverage

def calc_metrics_novelty(events_train: pd.DataFrame, recommendations: pd.DataFrame) -> float:
    '''
    Calcucalate novelty metric 
    - novelty = ratio of the items in recommendations that was not seen before by the user
    '''
    
    # формируем отметку просмотренных объектов
    events_seen = events_train[['userid', 'itemid']].drop_duplicates()
    events_seen['seen'] = 1

    # объединяем с рекомендациями (left), что выделить "непросмотренные" объекты
    recs_nov = recommendations.merge(
        events_seen,
        on=['userid', 'itemid'],
        how='left')
    recs_nov['seen'] = recs_nov['seen'].fillna(0).astype('bool')

    # вычисляем метрику как обратную (1 минус X) долю к просмотренным
    novelty_user = 1-recs_nov.groupby('userid')['seen'].mean()

    # усредняем по всему датасету
    novelty = novelty_user.mean()

    return novelty

def calc_metric_ndcg_per_user(ratings: pd.Series, scores: pd.Series, top_k):
    '''
    Calculate NDCG@k for a one user
    
    Args
        - ratings - real events rating
        - scores - model prediction results (probabilities)
        - k - top k scores taken for evaluation (scores should be ordered descending)
    '''
    
    # если кол-во объектов меньше 2, то NDCG - не определена
    if len(ratings) < 2:
        return np.nan

    ndcg = ndcg_score([ratings], [scores], k=top_k)
    
    return ndcg

def calc_metrics_ndcg(confusion_matrix: pd.DataFrame, top_k = 10) -> float:
    '''
    Calculate NDCG@k metric for full user events dataset prepared in the `confuction_matrix` (as a result of calc_metrics_confusion_matrix()).
    Aggreation is done over `userid` column, taking first top_k elements. 
    Result is a mean() over all users.
    
    Args
        - `confusion_matrix` - must contain 
            - `y_true` in the `gt` column
            - `score` from prediction model (probability)            
            - userid for aggregating
    '''
    cm = confusion_matrix.copy()

    # отберем только тех у кого было хоть одно взаимодействие
    cm['has_events'] = cm.groupby('userid')['gt'].transform('sum') > 0
    cm = cm[cm['has_events'] == True]

    # уберем na
    cm['score'] = cm['score'].fillna(0)

    ndcg_at_k_scores = cm.groupby("userid")[['gt', 'score']].apply(lambda item: calc_metric_ndcg_per_user(item["gt"], item["score"], top_k))
    return ndcg_at_k_scores.mean()

def gather_metrics_for_recomendations(events_test: pd.DataFrame, events_train: pd.DataFrame, recommendations_src: pd.DataFrame, items_df: pd.DataFrame, top_k = 10) -> dict:
    '''
    Запуск процедуры расчета всех метрик сразу

    Args
        - events_train - обучающий датасет, для фильтрации новых объектов и пользователей из тестового датасета
        - events_test - тестовый датасет как источник ground truth взаимодействий `userid` - `itemid`  (aka y_true)
        - recommendations_src - источник рекомендаций от какой-либо модели, содержит наборы `userid`, `itemid`, `score` (aka y_test)
        - items_df - датасет со всеми объектами для расчета покрытия
        - top_k - задает метрику на первых топ-k элементах (отсортированных по score в порядке убывания)
    
    Return
        - словарь
            - 'top_k': top_k,
            - 'precision': precision,
            - 'recall': recall,
            - 'NDCG': ndcg,
            - 'coverage': coverage,
            - 'novelty': novelty
    }
    '''
    
    # отбираем только пользователей и объекты на тестовом датасете, которые существуют в обучающем датасете
    events_rank_test = get_common_user_items_dataset(events_test, events_train)

    # оставляем только тех пользователей рекомендаций, для которых есть тестовые события 
    recommendations = recommendations_src[recommendations_src['userid'].isin(events_rank_test['userid'])]
    
    # приводим типы
    recommendations = recommendations.astype({'userid': 'int32', 'itemid': 'int32', 'score': 'float32'})
    events_rank_test = events_rank_test.astype({'userid': 'int32', 'itemid': 'int32'})

    print('calculate confusion matrix ..')
    cm = calc_metrics_confusion_matrix(events_rank_test, recommendations, top_k)
    
    print('calculate precision, recall .. ')
    precision, recall = calc_metrics_precision_recall(cm)
    print(f'    -> top@{top_k} precision = {100*precision:.4f}%, recall = {100*recall:.4f}%')

    print('calculate NDCG .. ')
    ndcg = calc_metrics_ndcg(cm, top_k)
    print(f'    -> top@{top_k} NDCG = {100*ndcg:.4f}%')

    print('calculate coverage ..')
    coverage = calc_metrics_coverage(recommendations.reset_index(), items_df)
    print(f'    -> top@{top_k} coverage = {100*coverage:.4f}%')

    print('calculate novelty ..')
    novelty = calc_metrics_novelty(events_train, recommendations)
    print(f'    -> novelty = {100*novelty:.4f}%')

    metrics = {
        'top_k': top_k,
        'precision': round(float(precision), 6),
        'recall': round(float(recall), 6),
        'NDCG': round(float(ndcg), 6),
        'coverage': round(float(coverage), 6),
        'novelty': round(float(novelty), 6)
    }
    return metrics

def save_json_artifact(dict_data: dict, name: str): 
    '''
    Save dict artifact to json-file as a modeling result in $DATA_PATH_MODEL/{name}.json file
    '''

    path = _get_data_path_model()
    _dump_json(dict_data, path, name)

def load_model_metrics_artifact(name: str) -> dict: 
    '''
    Load dict artifact from json-file as a modeling result in $DATA_PATH_MODEL/{name}.json file
    '''
    path = _get_data_path_model()
    dict_data = _load_json(path, name)
    
    return dict_data

def get_top_100_popular_items(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Get top 100 popular items counted by add-to-cart events sorted from max value descending
    '''

    # convert to events by type dataset
    events_items_by_date = utils.events_convert_to_wide_form(events_df, by='items')
    
    # count events grouped by events type and get top 100 by count_cart sorted descending
    items_top_100 = events_items_by_date.groupby(by=['itemid']) \
        .agg(
            count_view=('view', 'sum'), 
            count_cart=('addtocart', 'sum'), 
            count_buy=('transaction', 'sum')
            ) \
        .sort_values(by='count_cart', ascending=False) \
        .reset_index() \
        .head(100)
    
    # set score from 1 to 0.01 downwards
    items_top_100['score'] = (100-items_top_100.index)/100
    return items_top_100

def make_categories_levels_ohe_norm_decay(categories_levels_ohe: pd.DataFrame) -> pd.DataFrame:
    '''
    Формирование разложения категорий на ohe-кодированные значения иерархии, взвешенные по экспоненциальным коэффициентам и L2-нормированные (расстояние)
    Применяется для применения полученных векторов объектов для расчета профиля пользователя через расчет усредненного взвешенного среднего векторов объектов, с которыми было взаимодействие.
    И дальнейшего определения косинусного сходства

    Args
        - categories_levels_ohe предварительно подготовленнное one-hot кодирование категорий по уровням ирерархий (без взвешивания и нормирования), см. utils.category_transform_to_levels_wide_ohe()

    '''

    # сохраним категории, понадобится для восстановления исходного датасета после нормализации
    categoryids = categories_levels_ohe['categoryid'].astype('int')

    # оставим только колонки-значения
    levels_ohe_decay = categories_levels_ohe.drop(columns=['categoryid', 'parentid', 'sibling_count', 'child_count', 'level' , 'levels_down', 'cat_level1', 'cat_level2', 'cat_level3', 'cat_level4', 'cat_level5', 'cat_level6'])

    # добавим коэффициент разложения `g` на каждом уровне (экспоненциально убывающий на каждом уровне)
    cats = ['cat_level1', 'cat_level2', 'cat_level3', 'cat_level4', 'cat_level5', 'cat_level6']
    g = 0.5

    # закодированные колонки-id-категорий
    cols = levels_ohe_decay.columns

    # перебираем каждый уровень со своим значением коэффициента g**i для формирования убывающих коэффициентов (1, 0.5, 0.25 ..)
    for i, cat_level in enumerate(cats):
        coef = g**i
        
        # отбираем колонки текущего уровня
        level_cols = cols[cols.str.startswith(cat_level)]
        for cat_col in level_cols:
            
            # применяем коэффициент
            levels_ohe_decay[cat_col] = levels_ohe_decay[cat_col] * coef

    # нормируем полученные вектора и восстановим форму датасета
    levels_ohe_decay_norm = pd.DataFrame(normalize(levels_ohe_decay, norm='l2', axis=1), levels_ohe_decay.index, levels_ohe_decay.columns)

    # соединим обратно категории с векторами
    categories_levels_ohe_decay_norm = pd.concat([categoryids, levels_ohe_decay_norm], axis=1)

    return categories_levels_ohe_decay_norm

def save_items2category_csr_matrix(items2category_csr: sparse.csr_matrix, name = 'items2category_csr'):
    '''
    Dump items2category csr matrix to a file `{MODEL_PATH}/{name}.npz`
    '''
    path = _get_data_path_model()
    sparse.save_npz(f'{path}/{name}.npz', items2category_csr)

def load_items2category_csr_matrix(name = 'items2category_csr') -> sparse.csr_matrix:
    '''
    Load items2category csr matrix from a file `{MODEL_PATH}/{name}.npz`
    '''
    path = _get_data_path_model()
    items2category_csr = sparse.load_npz(f'{path}/{name}.npz').astype('float32')

    return items2category_csr

def show_csr_matrix_row_values(matrix):
    '''
    Выводит индексы и значения по строкам csr-матрицы
    '''
    rows = [matrix.indices[ptr:matrix.indptr[idx+1]] for idx, ptr in enumerate(matrix.indptr) if idx+1 < len(matrix.indptr)]
    
    rows_str = []
    for i, row in enumerate(rows):
        row_str = [f'{col} = {matrix[i,col]:.4f}' for col in row]
        rows_str.append(f'{row_str}')
    
    return '\n'.join(rows_str)

def show_vector_nonzero_values(vector):
    '''
    Выводит индексы и значения не нулевых элементов вектора
    '''
    indxs = np.nonzero(vector)[0]
    
    indx_str = f" indx: {[f'{idx:<6}' for idx in indxs]}"
    values_str = f"value: {[f'{val:.4f}' for val in vector[indxs]]}"
    
    return '\n'.join([indx_str, values_str])
            

def calc_user_cat_profile(user_item_rating: pd.DataFrame, items2category_csr: sparse.csr_matrix):
    '''
    Расчет профиля пользователя в виде усредненного взвешенного по рейтингу вектора категорий объектов пользователя 

    Args
        - user_item_rating - датасет взаимодействия пользователя с объектами
            - itemid_enc - кодированный itemid
            - rating - рейтинго объекта
        items2category_csr - матрица разложения объектов на категории
    '''

    # берем вектора категорий пользователя (его объектов)
    user_cat_vectors = items2category_csr[user_item_rating['itemid_enc']]

    # веса = рейтинги
    weights = user_item_rating['rating'].to_numpy().reshape(-1,1)

    # поэлементо умножаем значения матрицы на веса
    user_weighted_matrix = user_cat_vectors.multiply(weights)

    # суммируем по столбцам (по категориям)
    user_weighted_sum = np.array(user_weighted_matrix.sum(axis=0)).flatten()

    # рассчитываем итоговое взвешенное среднее 
    weighted_average = user_weighted_sum / weights.sum()

    # профиль пользователя = это и есть вектор рассчитанного взвешенного среднего по категориям
    return weighted_average.astype('float32')

def faiss_save_index(index: faiss.IndexIVFFlat):
    '''
    Save faiss IndexIVFFlat index after it been trained
    '''

    path = _get_data_path_model()
    faiss.write_index(index, f'{path}/faiss_ivfflat_index.index')

def faiss_load_index() -> faiss.IndexIVFFlat:
    '''
    Load faiss IndexIVFFlat index after it been trained
    '''

    path = _get_data_path_model()
    index = faiss.read_index(f'{path}/faiss_ivfflat_index.index')
    return index

def save_recommendations_category_faiss_raw(item_indices, item_scores):
    '''
    Dump content faiss recommendations for all users-2-category to item-2-categority similarity to a file `{MODEL_PATH}/user2category_items_recs_raw.npz`
    '''
    path = _get_data_path_model()
    np.savez_compressed(f'{path}/user2category_items_recs_raw.npz', item_ids=item_indices, scores=item_scores)

def load_recommendations_category_faiss_raw():
    '''
    Load content faiss recommendations for all users-2-category to item-2-categority similarity from a file `{MODEL_PATH}/user2category_items_recs_raw.npz`
    '''
    path = _get_data_path_model()
    loaded_recs = np.load(f'{path}/user2category_items_recs_raw.npz')

    item_indices = loaded_recs['item_ids']
    item_scores = loaded_recs['scores']

    return item_indices, item_scores

def make_items_categories_events_count(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Формирование датасета количества событий по категории
    '''
    # раскладываем по типам событий
    events_for_item_by_date = utils.events_convert_to_wide_form(events_df, by='item')
    
    # подгружаем датасет категорй объектов
    items_categories_level = load_dataset_model('items_categories')

    # объединяем с событиями
    events_items_categories = events_for_item_by_date.join(items_categories_level.set_index('itemid'), on='itemid', how='inner')

    # сформируем агрегаты по категориям и событиям
    events_items_categories_events_count = events_items_categories. \
        groupby('categoryid')[['view', 'addtocart', 'transaction']] \
        .sum() \
        .reset_index() \
        .astype('int32')
    
    return events_items_categories_events_count

def exec_ranking_pipeline(features_for_rank: pd.DataFrame, model_cb: CatBoostClassifier, result_df_name: str):
    '''
    Выполнение процедуры (пайплайна) ранжирования кандидатов (вместе с дополнительными признаками).
    Это 2-ой этап 2-х этапного подхода к рекомендациям.
    Возвращает топ-100 предложений для каждого пользователя

    Args
        features_for_rank - датасет с кандидатами и признаками для ранжирования
            - содержит признаки - ['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']            
        model_cb - обученная модель CatBoostClassifier

    Return
        score_cb_rank - оценка модели ранжирования
        rank - ранг объекта (от 1 до 100), чем меньше значение тем более ценная рекомендация

    '''
    print('start prediction ..')

    # выполняем расчет предсказаний (ранжирование)
    feature_cols = ['score_als', 'score_content', 'score_popular', 'cat_level',	'cat_items_count']
    predictions = np.array(model_cb.predict_proba(features_for_rank[feature_cols])[:,1], dtype=np.float32)

    print('start ranking ..')

    # дополним датасет оценкой ранжирования
    # добавим ранг как порядок самых важных объектов 
    # оставим первые топ-100 рекомендаций для каждого пользователя

    result = (pl.LazyFrame(features_for_rank)
        .with_columns(score_cb_rank = predictions)
        .with_columns(pl.col('score_cb_rank')
                      .rank(method='ordinal', descending=True)
                      .over('userid')
                      .alias('rank'))
        .filter(pl.col('rank') <= 100)
        .sort(['userid', 'rank'])
    )
    save_pl_dataset_model(result, result_df_name)
    