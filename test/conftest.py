from pytest import Parser, FixtureRequest, fixture
import os.path as path
from dotenv import load_dotenv

# local imports
import logging
from app import logging_config

'''
Настройка использования опции "--case" для запуска тестовых сценариев
'''

test_case_option = '--case'

# force to use .env in a project root (to avoid app/.env for Docker conflict)
root_dir = path.dirname(path.dirname(__file__))
root_env = path.join(root_dir, '.env')
load_dotenv(root_env, override=True)

def pytest_configure(config):
    logging_config.root_config()
    logging.getLogger('urllib3').setLevel('INFO')

# [REVIEW] - Отлично - Гибкие тесты с параметризацией
def pytest_addoption(parser: Parser):
    parser.addoption(test_case_option, 
                    action='store', 
                    default='full', 
                    choices=['offline', 'online', 'full'],
                    help='запуск теста для режима: offline, online или both (default)'
    )

@fixture(scope='session')
def test_case(request: FixtureRequest) -> str:
    return request.config.getoption(test_case_option)
