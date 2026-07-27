import pandas as pd
import dotenv
import os
import matplotlib.pyplot as plt
import matplotlib.figure as figure

def _get_path(env_name: str):
    '''
    Получение пути файлов из переменных окружения и проверка наличия директории 
    '''

    dotenv.load_dotenv()
    path = os.getenv(env_name)
    if path is None:
        raise Exception(f'Env var [{env_name}] is not set, check .env file')
    
    os.makedirs(path, exist_ok=True)

    return path 

def _get_data_path():
    '''
    Корневая директория для всех датасетов и артефактов - см. $DATA_PATH
    '''
    return _get_path('DATA_PATH') 

def _get_data_path_initial():
    '''
    Корневая директория для начальных датасетов - см. $DATA_PATH_INITIAL
    '''

    return _get_path('DATA_PATH_INITIAL')

def _get_data_path_preprocessing():
    '''
    Корневая директория для результатов предобработки данных - см. $DATA_PATH_PREPROCESSING
    '''

    return _get_path('DATA_PATH_PREPROCESSING')

def _get_data_path_eda():
    '''
    Корневая директория для результатов EDA - см. $DATA_PATH_EDA
    '''

    return _get_path('DATA_PATH_EDA')


def load_datasets_initial():
    '''
    Загрузка начальных датасетов - см. $DATA_PATH_INITIAL
    '''

    data_path = _get_data_path_initial()
    
    categories_df = pd.read_csv(f'{data_path}/category_tree.csv')
    items_part1_df = pd.read_csv(f'{data_path}/item_properties_part1.csv')
    items_part2_df = pd.read_csv(f'{data_path}/item_properties_part2.csv')
    events_df = pd.read_csv(f'{data_path}/events.csv')

    return categories_df, items_part1_df, items_part2_df, events_df

def load_categories_dataset_initial():
    '''
    Загрузка начального датасета категорий (category_tree.csv) - см. $DATA_PATH_INITIAL
    '''

    data_path = _get_data_path_initial()

    categories_df = pd.read_csv(f'{data_path}/category_tree.csv')
    return categories_df 

def load_item_parts_datasets_initial():
    '''
    Загрузка начальных датасетов 2-х частей свойств объектов (item_properties_part1.csv, item_properties_part2.csv) - см. $DATA_PATH_INITIAL
    '''

    data_path = _get_data_path_initial()
    
    items_part1_df = pd.read_csv(f'{data_path}/item_properties_part1.csv')
    items_part2_df = pd.read_csv(f'{data_path}/item_properties_part2.csv')
    return items_part1_df, items_part2_df

def load_events_dataset_initial():
    '''
    Загрузка начального датасета событий (events.csv) - см. $DATA_PATH_INITIAL
    '''

    data_path = _get_data_path_initial()

    events_df = pd.read_csv(f'{data_path}/events.csv')
    return events_df 

def save_figure_eda(fig: figure.Figure, name: str):
    '''
    Save figure as a EDA result in $DATA_PATH_EDA/{name}.png file
    '''
    data_path = _get_data_path_eda()
    fig.savefig(f'{data_path}/{name}.png', bbox_inches='tight')

def save_dataset_preprocessing(df: pd.DataFrame, name: str):
    '''
    Save dataset as a preporcessing result in $DATA_PATH_PREPROCESSING/{name}.parquet file
    '''
    data_path = _get_data_path_preprocessing()
    df.to_parquet(f'{data_path}/{name}.parquet')

def load_dataset_preprocessing(name: str):
    '''
    Load dataset as a preporcessing result from $DATA_PATH_PREPROCESSING/{name}.parquet file
    '''
    data_path = _get_data_path_preprocessing()
    return pd.read_parquet(f'{data_path}/{name}.parquet')

def get_category_level_up(category_df: pd.DataFrame, category_id: int):
    '''
    Рассчитывает на каком уровне от корня дерева (сверху) находится данная категория (category_id)
    '''

    level = 1
    parentid = category_df[category_df['categoryid'] == category_id]['parentid'].iat[0]

    while pd.notna(parentid):
        level += 1
        parentid = category_df[category_df['categoryid'] == parentid]['parentid'].iat[0]

    return level

def get_category_level_down(category_df: pd.DataFrame, category_id: int):
    '''
    Рассчитывает сколько есть дочерних уровней ниже относительно данной category_id.
    Перебирает рекурсивно по всем дочерним узлам 
    '''

    childs = category_df[category_df['parentid'] == category_id]
    if childs.size == 0: 
        level = 0 
    else:
        levels = []
        for idx, child in childs.iterrows():
            level_child = 1 + get_category_level_down(category_df, child['categoryid'])
            levels.append(level_child)
        level = max(levels)
    
    return level

def transform_timestamp_int_to_datetime(df_with_timestamp: pd.DataFrame):
    '''
    Преобразование даты в поле `timestamp` из типа `int` в тип `datetime64[ms]` для возможности выполнения операция с датами
    '''
    items_df_tf = df_with_timestamp.copy()
    items_df_tf['timestamp'] = items_df_tf['timestamp'].astype('datetime64[ms]').dt.normalize()
    return items_df_tf