from fastapi import FastAPI, status, Depends
from fastapi.responses import JSONResponse, Response
from contextlib import asynccontextmanager
import dotenv
import os
import requests
import pandas as pd

# local imports
from app import logging_config
from app.model_handler import ModelHandler
from app import app_utils

'''
Main recomendations service application

Usage:
    - POST /get_recommendations_offline - offline recs for user, prepared in a nightly ml-model forecasting
    - POST /get_recommendations_online - online recs for user, based on most recent user's history
    - POST /get_recommendations_full - get compbined recs from offline and online
    - GET /stats - get usage statistics

run app:
    - uvicorn app.recommendations_service:app --port 8000 # --reload --reload-dir app

'''

logging_config.root_config()
log = logging_config.create_logger(__name__)

ml_model: ModelHandler = None
stats = {}

# TODO - мониторинг prometheus

@asynccontextmanager
async def lifespan_listener(app: FastAPI):
    '''
    Ml-model initialization at application startup and clean-up at shutdown
    '''
    log.info('app starting (%s)', app)
    
    global ml_model
    ml_model = ModelHandler()
    
    # setup .env file
    # APP_ML_MODEL_USER_RECS_CANDIDATES_PATH = data/recsys/features_for_rank.parquet
    # APP_ML_MODEL_TOP_100_POPULAR_PATH = data/recsys/items_top_100_popular.parquet
    # APP_ML_RANK_MODEL_PATH data/recsys/model_catboost_clsf.cbm

    user_data_path = app_utils.get_app_param('APP_ML_MODEL_USER_RECS_CANDIDATES_PATH')
    common_data_path = app_utils.get_app_param('APP_ML_MODEL_TOP_100_POPULAR_PATH')
    rank_model_path = app_utils.get_app_param('APP_ML_RANK_MODEL_PATH')

    ml_model.init_model(user_path=user_data_path, common_path=common_data_path, rank_model_path=rank_model_path)

    log.debug('ml model handler is loaded')

    yield
    log.info('app stoping:  (%s)', app)

def get_ml_model():
    '''
    Check that model was successfully loaded
    '''
    if(ml_model == None):
        raise(RuntimeError('ml model was not loaded'))
    return ml_model

app = FastAPI(title='Recomendations service', lifespan=lifespan_listener)
log.info('FastApi app started (%s)', app)

@app.post('/get_recommendations_offline')
def get_recommendations_offline(user_id: int, top_k: int = 10, model: ModelHandler = Depends(get_ml_model)):
    '''
    API request to get offline recommendations for user prepared by ml-model
    '''

    log.debug(f'get offline recs for user_id {user_id}, top_k = {top_k}') 

    recs = _query_offline_recs(user_id, top_k, model)

    if len(recs) == 0:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    else:
        return JSONResponse({'recs': recs}, status_code=status.HTTP_200_OK)

@app.post('/get_recommendations_online')
def get_recommendations_online(user_id: int, recent_n: int = 3, top_k: int = 10):
    '''
    API request to get online recommendations for user based on user's recent history and content service for similar items.
    The result is the top_k of the merged list of 3 most recent item's top_k similar items sorted by their score
    '''

    log.debug(f'get online recs for user_id {user_id}, top_k = {top_k}') 

    recs = _process_online_recs(user_id, recent_n, top_k)

    if len(recs) == 0:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    else:
        return JSONResponse({'recs': recs}, status_code=status.HTTP_200_OK)

@app.post('/get_recommendations_full')
def get_recommendations_full(user_id: int, recent_n: int = 3, top_k: int = 10, model: ModelHandler = Depends(get_ml_model)):
    '''
    API request to get offline + online recomendations combo.
    If there is online recommendations for user they are mixed with offline recommendations on a even-odd order
    '''
    log.debug(f'get full recs for user_id {user_id}, top_k = {top_k}') 

    offline_recs = _query_offline_recs(user_id, top_k, model)
    online_recs = _process_online_recs(user_id, recent_n, top_k)
    
    result_recs = []

    # arrange final list by pairs of online + offline
    for i in range(top_k):
        if i < len(online_recs):
            result_recs.append(online_recs[i])
        
        if i < len(offline_recs):
            result_recs.append(offline_recs[i])
    
    # trim if it is more than top_k
    result_recs = result_recs[:top_k]

    if len(result_recs) == 0:
        _add_stat_counter('full_recs_empty_query_count')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    else:
        _add_stat_counter('full_recs_success_query_count')
        return JSONResponse({'recs': result_recs}, status_code=status.HTTP_200_OK)


@app.get('/stats')
def get_stats(model: ModelHandler = Depends(get_ml_model)):
    '''
    API request to get usage stats
    '''

    response = stats | model.get_stats()
    return JSONResponse(response)

# ------------------

def _query_offline_recs(user_id, top_k, model):
    '''
    Execute offline recs retrival
    '''

    recs = model.get_recommendations_offline(user_id, top_k)
    if len(recs) == 0:
        _add_stat_counter('offline_recs_empty_query_count')
    else:
        _add_stat_counter('offline_recs_success_query_count')
    return recs

def _process_online_recs(user_id: int, recent_n: int, top_k: int):
    '''
    Execute online recs retrieval
    '''

    recs = []

    # 1 - get user recent history
    history_items = _query_user_event_history(user_id, recent_n)
    
    # 2 - get similar items via content service if there is user history
    if len(history_items) != 0:
        recs = _merge_history_items_recs(history_items, top_k)
    
    return recs


def _query_user_event_history(user_id: int, recent_n: int):
    '''
    Call event store service to get recent user items history
    '''
    event_store_service_url = app_utils.get_app_param('APP_EVENT_STORE_SERVICE_URL')
    event_store_api_url=f'{event_store_service_url}/event' 
    params = {
        'user_id': user_id,
        'recent_n': recent_n
    }    
    log.debug(f'get user events - url = {event_store_api_url}, params = {params}')    

    history_items = []

    try:
        response = requests.get(url=event_store_api_url, params=params)
        resp_status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            history_items = response.json()["items"]

            if len(history_items) == 0:
                log.debug(f'successfully got empty user events - user_id = {user_id} - (item ids = {history_items})')
                _add_stat_counter('online_recs_events_query_empty_count')
                
            else:
                log.debug(f'successfully got user events - user_id = {user_id} - item ids = {history_items}')
                _add_stat_counter('online_recs_events_query_success_count')

        else:
            _add_stat_counter('online_recs_events_query_fail_count')
            log.error('response reason = %s', response.reason)

    except requests.exceptions.RequestException as e:
        log.error('request for user history exception', exc_info=True)
        _add_stat_counter('online_recs_events_query_error_count')
    
    return history_items

def _merge_history_items_recs(history_items, top_k):
    '''
    Make merged similar items list for user's items history by combining top_k similar items from each of them by their score
    '''

    sim_items_result = None

    # collect sim items for recent items
    for item_id in history_items:
        sim_items = _query_similar_items(item_id, top_k)

        if sim_items_result is None:
            sim_items_result = pd.DataFrame(sim_items)
        else:
            sim_items_result = pd.concat([sim_items_result, pd.DataFrame(sim_items)])

    # take sorted top_k of all items
    if sim_items_result is not None:
        sim_items_result = sim_items_result \
                .sort_values(by='score', ascending=False) \
                .reset_index(drop=True) \
                .drop_duplicates(subset='itemid') \
                .head(top_k)
        recs = sim_items_result['itemid'].to_list()
    else:
        recs = []
    return recs

def _query_similar_items(item_id, top_k):
    log.debug(f'get similar items for items_id - {item_id}, top_k = {top_k}') 

    content_service_url = app_utils.get_app_param('APP_CONTENT_SERVICE_URL')
    content_service_api_url=f'{content_service_url }/similar' 
    params = {
        'item_id': item_id,
        'top_k': top_k
    }
    
    log.debug(f'query content service - url = {content_service_api_url}, params = {params}')    

    similar_items = {}
    try:
        response = requests.get(url=content_service_api_url, params=params)
        resp_status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            similar_items = response.json()

            log.debug(f'successfully got similar items for item ({item_id}) - item ids = {similar_items}')
            _add_stat_counter('online_recs_similar_query_success_count')
                            
        elif status.HTTP_204_NO_CONTENT == resp_status:
            log.debug(f'successfully got empty sim items for item ({item_id}) (item ids = {similar_items})')
            _add_stat_counter('online_recs_similar_query_empty_count')

        else:
            _add_stat_counter('online_recs_similar_query_fail_count')
            log.error('response reason = %s', response.reason)

    except requests.exceptions.RequestException as e:
        log.error('request for user history exception', exc_info=True)
        _add_stat_counter('online_recs_similar_query_error_count')
    
    return similar_items

def _add_stat_counter(name):
    counter = stats[name] if name in stats.keys() else 0
    stats[name] = counter + 1