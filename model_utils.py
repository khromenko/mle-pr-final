import pandas as pd
import json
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

