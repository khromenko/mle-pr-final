from pytest import Parser, FixtureRequest, fixture, skip, mark
import requests
import random
from random import randint, choice
from app import logging_config
from fastapi import status
from fastapi.testclient import TestClient

'''
Test cases for recommendations service application

start main app
    uvicorn app.recommendations_service:app --port 8000

run test
    python -m pytest test/test_service.py --case=(offline|online|full) -s
'''

log = logging_config.create_logger(__name__)

recsys_url='http://localhost:8000/get_recommendations'

# random 10-sample from user personal recs dataset
sample_user_ids = [1326627, 1202008, 22070, 1170563, 35087, 1030306, 358718, 1351299, 802001, 957176]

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

    url = f'{recsys_url}_offline'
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

    url = f'{recsys_url}_online'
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

    url = f'{recsys_url}_full'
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
    url = 'http://localhost:8000/stats'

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