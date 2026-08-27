import logging
from logging import FileHandler, StreamHandler, Handler
import os
import sys

# local imports
from app import app_utils

'''
Configure common logging framework
'''

# setup .env
#ML_LOG_DIR=pipeline/logs
#ML_LOG_FORMAT = %(asctime)s | %(levelname)s | %(name)s:%(funcName)s:%(lineno)d - %(message)s
#ML_LOG_DATE_FORMAT = %d.%m.%y %H:%M:%S

LOG_DIR =  app_utils.get_path('ML_LOG_DIR')
LOG_FORMAT = app_utils.get_app_param('ML_LOG_FORMAT') 
DATE_FORMAT = app_utils.get_app_param('ML_LOG_DATE_FORMAT')

def root_config():
    logging.basicConfig(
        level=logging.DEBUG,
        handlers=[
            #StreamHandler(sys.stdout), # no need to duplicate console output
            FileHandler(filename=f'{LOG_DIR}/pipeline.log', mode='a')
            ],
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        force=True #rewrite pytest or other defaults
    )

def create_logger(logger_name: str):
    
    logger = logging.getLogger(logger_name)
    
    # propagate to common log file app.log
    logger.propagate = True

    if not logger.handlers:
        formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

        file_handler = logging.FileHandler(f'{LOG_DIR}/{logger_name}.log')
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger