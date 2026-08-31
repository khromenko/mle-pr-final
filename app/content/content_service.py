from fastapi import FastAPI, status, Depends, HTTPException, status
from fastapi.responses import JSONResponse, Response
from contextlib import asynccontextmanager

# local imports
import logging_config
import app_utils
from content.sim_model_handler import SimModelHandler


'''
Content store service.
Provides similar items.

Usage:
    - GET /similar - get similar items for requested item
    - GET /stats - get usage statistics

run app:
    $: uvicorn app.content.content_service:app --port 8002

 '''

logging_config.root_config()
log = logging_config.create_logger(__name__)

sim_ml_model: SimModelHandler = None
# [REVIEW] - Можно лучше - Глобальная переменная. 

stats = {}

@asynccontextmanager
async def lifespan_listener(app: FastAPI):
    '''
    ml-model initialization on startup and clean-up at shutdown
    '''

    log.info('app starting (%s)', app)
    
    global sim_ml_model
    sim_ml_model = SimModelHandler()
    
    # see .env file
    #APP_CONTENT_PATH_SIMILAR_RECOMMENDATIONS=data/recsys/similar_recommendations.parquet
    data_path = app_utils.get_app_param('APP_CONTENT_PATH_SIMILAR_RECOMMENDATIONS')
        
    sim_ml_model.init_model(data_path=data_path)

    log.debug('model is loaded')

    yield
    log.info('app stoping:  (%s)', app)

def get_ml_model() -> SimModelHandler:
    '''
    Check that ml-model was loaded successfully
    '''

    if(sim_ml_model == None):
        log.error('sim ml model was not loaded')
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail='sim ml model was not loaded')

    return sim_ml_model

app = FastAPI(title='Content store service', lifespan=lifespan_listener)

@app.get('/similar')
def get_similar_items(item_id: int, top_k: int, model: SimModelHandler = Depends(get_ml_model)):
    '''
    API request for similar items recomendations
    '''
    # [REVIEW] - Можно лучше - item_id и top_k не проверяются на отрицательные значения или выход за пределы.

    sim_items = model.get_similar_items(item_id, top_k)

    # it is strange if there is no similar items - so mark this response as a special 204 code
    if len(sim_items) == 0:
        
        _add_stat_counter('empty_sim_items_query_count')
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    _add_stat_counter('success_sim_items_query_count')
    return JSONResponse(sim_items, status_code=status.HTTP_200_OK)
    
@app.get('/stats')
def get_stats():
    '''
    API request for usage statistics
    '''

    return JSONResponse(stats)

def _add_stat_counter(name):
    '''
    Add counter value
    '''
    counter = stats[name] if name in stats.keys() else 0
    stats[name] = counter + 1
    