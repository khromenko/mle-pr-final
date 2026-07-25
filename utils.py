import pandas as pd
import dotenv
import os

def get_data_path():
    dotenv.load_dotenv()
    return os.getenv('DATA_PATH')

def load_datasets_init():
    data_path = get_data_path()
    
    categories_df = pd.read_csv(f'{data_path}/category_tree.csv')
    items_part1_df = pd.read_csv(f'{data_path}/item_properties_part1.csv')
    items_part2_df = pd.read_csv(f'{data_path}/item_properties_part2.csv')
    events_df = pd.read_csv(f'{data_path}/events.csv')

    return categories_df, items_part1_df, items_part2_df, events_df

def load_categories_dataset():
    data_path = get_data_path()

    items_df = pd.read_csv(f'{data_path}/category_tree.csv')
    return items_df 

def load_item_parts_datasets():
    data_path = get_data_path()
    
    items_part1_df = pd.read_csv(f'{data_path}/item_properties_part1.csv')
    items_part2_df = pd.read_csv(f'{data_path}/item_properties_part2.csv')
    return items_part1_df, items_part2_df

def load_items_dataset():
    data_path = get_data_path()

    items_df = pd.read_parquet(f'{data_path}/item_properties.parquet')
    return items_df 


def save_dataset(ds: pd.DataFrame, name: str):
    data_path = get_data_path()

    ds.to_parquet(f'{data_path}/{name}.parquet')

def get_category_level(category_df: pd.DataFrame, category_id: int):
    '''
    функция итеративного определения уровня категории в дереве
    '''

    level = 1
    parentid = category_df[category_df['categoryid'] == category_id]['parentid'].iat[0]

    while pd.notna(parentid):
        level += 1
        parentid = category_df[category_df['categoryid'] == parentid]['parentid'].iat[0]

    return level