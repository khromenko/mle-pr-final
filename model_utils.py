import pandas as pd
import json
from scipy import sparse
from implicit.als import AlternatingLeastSquares
import numpy as np
import typing

# local imports
import utils

def _get_data_path_model():
    '''
    Корневая директория для всех датасетов и артефактов моделей - см. $DATA_PATH_MODEL
    '''
    return utils._get_path('DATA_PATH_MODEL')

def _dump_json(data, path, name):
    '''
    Save json data to file `{path}/{name}.json`
    '''
    with open(f'{path}/{name}.json', 'w', encoding='UTF-8') as f:
        json.dump(data, f, indent=4)

def _load_json(path, name):
    '''
    Load json data from file `{path}/{name}.json`
    '''
    with open(f'{path}/{name}.json', 'r', encoding='UTF-8') as f:
        data = json.load(f)
    
    return data

def make_id_encoders(ids: pd.Series) -> tuple[dict, list]:
    '''
    Create id encoder mapping for applying with user-2-item csr matrix.

    Encoder is a dictionary with id as a unique name and it's index as a [encoded] value.

    Also create reverse encoder for this id

    params:
        ids - object id column from pandas Dataset
    
    return:
        user_mapping, user_reverse_mapping

        usage:
            endcoded = user_mapping[userid]
            userid = user_reverse_mapping[endcoded]
    see also:
        - dump_user_encoders()
        - load_user_encoders()
            
    '''

    unique_ids = ids.unique()

    # map id to it's number
    # cast to int to safely dump to json-file
    mapping = {int(id): idx for idx, id in enumerate(unique_ids)}
    
    # reverse mapping take id by it's index number
    reverse_mapping = {idx: id for id, idx in mapping.items()}

    print(f'mapping created - size = {len(mapping)}')

    return mapping, reverse_mapping

def _load_id_encoders(name) -> tuple[dict, list]:
    '''
    Load id encoder mapping data from file

    return
        id_encoder, id_reverse_encoder
    '''    

    path = _get_data_path_model()
    id_encoder = _load_json(path, name)
    
    # cast back to int from str
    id_encoder = {int(id): idx for id, idx in id_encoder.items()}
    
    # cast back to int from str
    id_reverse_encoder = {idx: id for id, idx in id_encoder.items()}

    return id_encoder, id_reverse_encoder

def dump_user_encoders(user_encoder):
    '''
    Save user encoder mapping data to file
    '''    

    path = _get_data_path_model()
    _dump_json(user_encoder, path, 'user_encoder')

def dump_item_encoders(item_encoder):
    '''
    Save item encoder mapping data to file
    '''    

    path = _get_data_path_model()
    _dump_json(item_encoder, path, 'item_encoder')

def load_user_encoders():
    '''
    Load user encoder mapping data from file
    '''    

    return _load_id_encoders('user_encoder')

def load_item_encoders():
    '''
    Load item encoder mapping data from file
    '''    
    return _load_id_encoders('item_encoder')

def save_user2items_csr_matrix(user_items_csr: sparse.csr_matrix):
    '''
    Dump user2items csr matrix to a file `{MODEL_PATH}/user2items_csr.npz`
    '''
    path = _get_data_path_model()
    sparse.save_npz(f'{path}/user2items_csr.npz', user_items_csr)

def load_user2items_csr_matrix() -> sparse.csr_matrix:
    '''
    Load user2items csr matrix from a file `{MODEL_PATH}/user2items_csr.npz`
    '''
    path = _get_data_path_model()
    user_items_csr = sparse.load_npz(f'{path}/user2items_csr.npz')
    
    return user_items_csr

def save_model_als(model_als: AlternatingLeastSquares):
    '''
    Dump trained ALS model (fitted with user and items latent factors) in a file `{MODEL_PATH}/model_als.npz`
    '''
    path = _get_data_path_model()
    model_als.save(f'{path}/model_als.npz')

def load_model_als() -> AlternatingLeastSquares:
    '''
    Load trained ALS model (fitted with user and items latent factors) from a file `{MODEL_PATH}/model_als.npz`
    '''
    path = _get_data_path_model()
    model_als = AlternatingLeastSquares().load(f'{path}/model_als.npz')    
    return model_als

def save_recommendations_als_raw(als_recommendations_raw: tuple[list,list], type: typing.Literal['users','items'] = 'users'):
    '''
    Dump ALS recommendations for all users-2-items (type == `users`) or all similar items-2-items (type == `items`) to a file `{MODEL_PATH}/als_recommendations_raw_{type}.npz`
    '''
    path = _get_data_path_model()

    item_ids_enc = als_recommendations_raw[0]
    scores_als = als_recommendations_raw[1]

    np.savez_compressed(f'{path}/als_recommendations_raw_{type}.npz', item_ids=item_ids_enc, scores=scores_als)

def load_recommendations_als_raw(type: typing.Literal['users','items'] = 'users') -> tuple[list,list]:
    '''
    Load ALS recommendations for all users-2-items (type == `users`) or all similar items-2-items (type == `items`) from a file `{MODEL_PATH}/als_recommendations_raw_{type}.npz`

    return 
        (item_ids_enc, scores_als)
    '''
    path = _get_data_path_model()

    als_recommendations_raw = np.load(f'{path}/als_recommendations_raw_{type}.npz')    

    item_ids_enc = als_recommendations_raw['item_ids']
    scores_als = als_recommendations_raw['scores']

    return item_ids_enc, scores_als

def save_recommendations_als(als_recommendations_df: pd.DataFrame, type: typing.Literal['users','items'] = 'users'):
    '''
    Save dataset as a ALS model result in `$MODEL_PATH/recommendations_als_{type}.parquet` file.

    Use `type` to switch from user-2-items (`users`) or item-2-item (`items`)
    '''
    data_path = _get_data_path_model()
    als_recommendations_df.to_parquet(f'{data_path}/recommendations_als_{type}.parquet')    

def load_recommendations_als(type: typing.Literal['users','items'] = 'users') -> pd.DataFrame:
    '''
    Load dataset as a ALS model result in `$MODEL_PATH/recommendations_als_{type}.parquet` file.
    
    Use `type` to switch from user-2-items (`users`) or item-2-item (`items`)
    '''
    data_path = _get_data_path_model()
    als_recommendations_df = pd.read_parquet(f'{data_path}/recommendations_als_{type}.parquet')
    return als_recommendations_df


