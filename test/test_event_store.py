import requests
import random
from random import randint, choice
from fastapi import status

# local imports
from app import logging_config
from app import app_utils
import test_data

'''
Test cases for user event store service

start event store service
    uvicorn app.events.user_event_service:app --port 8001

run test
    python -m pytest test/test_event_store.py -s
'''

log = logging_config.create_logger(__name__)

event_store_url = app_utils.get_app_param('APP_EVENT_STORE_SERVICE_URL')

sample_user_ids = test_data.sample_user_ids
sample_item_ids = test_data.sample_item_ids

def setup_module():
    random.seed(14)    

def _genereate_user_event():
    params = {
        'user_id': choice(sample_user_ids),
        'item_id': choice(sample_item_ids)
    }    
    return params

def test_add_user_event():
    url = f'{event_store_url}/event'
    payload = _genereate_user_event()

    log.debug(f'add user event - url = {url}, payload = {payload}')

    try:
        response = requests.post(url=url, json=payload)
        resp_status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully add event - user id = {payload["user_id"]} - result item ids = {list(response.json()["items"])}')            
        
        else:
            log.debug('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_get_user_events():
    url = f'{event_store_url}/event'
    
    user_id = choice(sample_user_ids)
    params = {
        'user_id': user_id,
        'recent_n': 3
    }
    
    log.debug(f'get user events - url = {url}, params = {params}')
    
    try:
        response = requests.get(url=url, params=params)
        resp_status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got user events - user id = {params["user_id"]} - item ids = {response.json()["items"]})')            
        
        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_add_user_event_20_times():
    for i in range(0,20):
        url = f'{event_store_url}/event'
        payload = _genereate_user_event()
        try:
            response = requests.post(url=url, json=payload)
            resp_status = response.status_code
            
            if status.HTTP_200_OK == resp_status:
                log.debug(f'{i+1}: successfully added event: user_id = {payload["user_id"]} - result item ids = {list(response.json()["items"])})')            
            
            else:
                log.debug('response reason = %s', response.reason)

        except requests.exceptions.ConnectionError as e:
            log.error('fail to connect to running service - %s', e)

def test_get_store():
    url = f'{event_store_url}/store'
        
    log.debug(f'get all events (store) - url = {url}')
    
    try:
        response = requests.get(url=url)
        resp_status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got events store = {response.json()}')            
        
        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_stats():
    url = f'{event_store_url}/stats'

    log.debug(f'get stats - url = {url}')
    
    try:
        response = requests.get(url=url)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got stats')

        else:
            log.error('response reason = %s', response.reason)

            # Комментарий ревьюера
            # Вопросов нет.

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)        
