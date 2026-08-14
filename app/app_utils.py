import dotenv
import os

def _get_app_param(param_name: str) -> str:
    '''
    Получает параметры сервиса из переменных окружения (см. .env-файл)
    '''
    dotenv.load_dotenv()
    param_val = os.getenv(param_name)
    
    if param_val is None:
        raise RuntimeError(f'Env var [{param_name}] is not set, check .env file')

    return param_val

def get_path(env_name: str):
    '''
    Получение пути файлов из переменных окружения и проверка наличия директории 
    '''
    path = _get_app_param(env_name)
    os.makedirs(path, exist_ok=True)

    return path 

