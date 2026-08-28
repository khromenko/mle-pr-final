import mlflow
from dotenv import load_dotenv
import os

def init_mlflow():
    '''
    connect to mlflow server with url and env vars - http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}
    
    return
        mlflow.MlflowClient
    '''
    load_dotenv(dotenv_path='.env_mlflow')

    TRACKING_SERVER_HOST = os.getenv('TRACKING_SERVER_HOST')
    TRACKING_SERVER_PORT = os.getenv('TRACKING_SERVER_PORT')

    MLFLOW_SERVER_URL = f'http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}'

    print(f'TRACKING_SERVER_HOST = {TRACKING_SERVER_HOST}')
    print(f'TRACKING_SERVER_PORT = {TRACKING_SERVER_PORT}')
    print(f'MLFLOW_SERVER_URL = {MLFLOW_SERVER_URL}')

    mlflow.set_tracking_uri(MLFLOW_SERVER_URL)
    mlflow.set_registry_uri(MLFLOW_SERVER_URL)

    mlflow_client = mlflow.MlflowClient(mlflow.get_tracking_uri(), mlflow.get_registry_uri())
    
    return mlflow_client