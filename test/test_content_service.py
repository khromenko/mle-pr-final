import random
from pytest import Parser, FixtureRequest, fixture, skip, mark
import requests
from random import randint, choice
from fastapi import status

# local imports
from app import logging_config
from app import app_utils
import test_data

'''
Test cases for contents service

run content service
    uvicorn app.content.content_service:app --port 8002

run test
    python -m pytest test/test_content_service.py -s
'''

log = logging_config.create_logger(__name__)

content_service_url = app_utils.get_app_param('APP_CONTENT_SERVICE_URL')
sample_item_ids = test_data.sample_item_ids

def setup_module():
    random.seed(14)    

def test_get_sim_items():
    # рандомный запрос, чтобы смоделировать в том числе случаи отсутсвия похожих объектов
    for i in range(0,10):
        if i % 2 == 0:
            item_id = choice(sample_item_ids)
        else:
            item_id = randint(0, 1000000)

        params = {
            'item_id': item_id,
            'top_k': randint(1,10)
        }
        _exec_get_sim_items(params)
    
def test_stats():
    url = f'{content_service_url}/stats'

    log.debug(f'get stats - url = {url}')
    
    try:
        response = requests.get(url=url)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got stats')

        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)

def _exec_get_sim_items(params):
    
    url = f'{content_service_url}/similar'

    log.debug(f'get sim items - url = {url}, params = {params}')

    try:
        response = requests.get(url=url, params=params)
        resp_status = response.status_code

        log.debug(f'response status = {response.status_code}, data = {response.text}')
        
        if status.HTTP_200_OK == resp_status:
            log.debug(f'successfully got sim items for item ({params["item_id"]}) = {response.json()})')            

        elif status.HTTP_204_NO_CONTENT == resp_status:
            log.warning('alert - no content for item')
        else:
            log.error('response reason = %s', response.reason)

    except requests.exceptions.ConnectionError as e:
        log.error('fail to connect to running service - %s', e)