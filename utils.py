import pandas as pd
import dotenv
import os


def load_datasets_all():
    return load_datasets(categories=True, items_part1=True, items_part2=True, events=True)

def load_datasets(categories: bool = False, items_part1: bool = False, items_part2: bool = False, events: bool = False):
    dotenv.load_dotenv()

    data_path = os.getenv('DATA_PATH')
    
    categories_df = pd.read_csv(f'{data_path}/category_tree.csv') if categories else None
    items_part1_df = pd.read_csv(f'{data_path}/item_properties_part1.csv') if items_part1 else None
    items_part2_df = pd.read_csv(f'{data_path}/item_properties_part2.csv') if items_part2 else None
    events_df = pd.read_csv(f'{data_path}/events.csv') if events else None

    return categories_df, items_part1_df, items_part2_df, events_df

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