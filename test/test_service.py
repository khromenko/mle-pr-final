from pytest import Parser, FixtureRequest, fixture, skip, mark
import requests
import random
from random import randint, choice
from fastapi import status

# local imports
from app import logging_config
from app import app_utils
import test_data


'''
Test cases for recommendations service application

start main app
    uvicorn app.recommendations_service:app --port 8000

run test
    python -m pytest test/test_service.py --case=(offline|online|full) -s
'''

log = logging_config.create_logger(__name__)

recsys_service_url = app_utils.get_app_param('APP_RECSYS_SERVICE_URL')
recsys_service_get_recs_url=f'{recsys_service_url}/get_recommendations'

sample_user_ids = test_data.sample_user_ids

def setup_module():
    random.seed(14)    

def _genereate_user_params():
    params = {
        'user_id': choice(sample_user_ids), #randint(0, 1320000), 
        'recent_n': 3,
        'top_k': 10 
    }    
    return params
    
def test_offline(test_case: str):
    if test_case != 'offline': skip('skip not "offline" test case')

    url = f'{recsys_service_get_recs_url}_offline'
    params = _genereate_user_params()
    
    log.debug(f'offline: params = {params}, url = {url}')

    try:
        response = requests.post(url=url, params=params)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
                
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got recs for user = {response.json()["recs"]})')            

        elif status.HTTP_204_NO_CONTENT == resp_status:
            log.warning('alert - no content for user')

        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_online(test_case: str):
    if test_case != 'online': skip('skip not "online" test case')

    url = f'{recsys_service_get_recs_url}_online'
    params = _genereate_user_params()
    
    log.debug(f'online: params = {params}, url = {url}')
    
    try:
        response = requests.post(url=url, params=params)
        status = response.status_code
        
        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if requests.codes.ok == status:
            log.debug(f'successfully got recs for user (count = {len(response.json()["recs"])})')            
        
        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_full(test_case: str):
    if test_case != 'full': skip('skip not "full" test case')

    url = f'{recsys_service_get_recs_url}_full'
    params = _genereate_user_params()
    
    log.debug(f'full: params = {params}, url = {url}')

    try:
        response = requests.post(url=url, params=params)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got recs for user = {response.json()["recs"]})')            

        elif status.HTTP_204_NO_CONTENT == resp_status:
            log.warning('alert - no content for user')

        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def test_stats():
    url = f'{recsys_service_url}/stats'

    log.debug(f'get stats - url = {url}')
    
    try:
        response = requests.get(url=url)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got stats - metrics are: \n {response.json()}')

        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)        