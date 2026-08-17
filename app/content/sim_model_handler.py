from app import logging_config
import numpy as np
import random
import pandas as pd

'''
ML-model handler for similar items

Usage:
    - init_model() - load similar items data
    - get_similar_items() - get similar items for requested item
'''

log = logging_config.create_logger(__name__)

class SimModelHandler():
    def __init__(self):
        log.debug('create SimModelHandler')

        self.similar_items = None
        self.sim_items_df_cols = ['itemid', 'sim_itemid', 'score']

    def init_model(self, data_path):
        '''
        Similar items model initialization

        Args
            - data_path - data path for similar items dataset            
        '''
        
        log.info(f'data_path = {data_path}')

        try:
            df = pd.read_parquet(data_path, columns=self.sim_items_df_cols)

            # проверка, что все колонки присутсвуют
            if len(set(df.columns) & set(self.sim_items_df_cols)) < len(self.sim_items_df_cols):
                raise RuntimeError(f'not all required columns exists in dataset - check this: {self.sim_items_df_cols}')

            self.similar_items = df.set_index('itemid')
            
            log.debug(f'sim items data loaded: \n{self.similar_items}')
        
        except Exception as e:
            log.error('data load error', exc_info=True)
            self.similar_items = None

    def get_similar_items(self, item_id: int, top_k: int = 100):
        '''
        Get similar items for `item_id`        
        '''
        log.debug(f'get similar items for item_id = {item_id}, top_k = {top_k}')

        itemids = []
        if self.similar_items is not None:
            try:
                itemids = self.similar_items \
                    .loc[item_id] \
                    .head(top_k) \
                    .rename(columns={'sim_itemid':'itemid'}) \
                    .to_dict(orient='list')
                
                itemids["score"] = [round(x, 5) for x in itemids["score"]]

            except KeyError as e:
                log.warning(f'alert - there is no similar items for item = {item_id}')                
        else:
            log.error(f'alert - sim items data is not loaded')
            raise RuntimeError('sim items model data is not loaded')
                            
        return itemids
    

