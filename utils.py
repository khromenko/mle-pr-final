import pandas as pd
import dotenv
import os
import matplotlib.pyplot as plt
import matplotlib.figure as figure
import seaborn as sns
import typing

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

def categories_add_tree_structure_features(categories_df):
    '''
    Формирует преобразование исходного датасета дерева категорий.
    Добавляет признаки
    - sibling_count - количество соседних элементов на том же уровне
    - child_count - количество дочерних элементов (у которых родитель данный элемент)
    - level - уровень данной категории в дереве
    - levels_down - сколько еще уровней вниз от данной категории 
    '''
    categories_df_tf = categories_df.copy()

    categories_df_tf['sibling_count'] = categories_df.groupby(by='parentid', dropna=False).transform(len)
    categories_df_tf['child_count'] = categories_df.apply(lambda row: categories_df[categories_df['parentid'] == row['categoryid']]['categoryid'].size, axis=1)
    categories_df_tf['level'] = categories_df.apply(lambda row: category_get_level_up(categories_df, row['categoryid']), axis=1)
    categories_df_tf['levels_down'] = categories_df.apply(lambda row: category_get_level_down(categories_df, row['categoryid']), axis=1)
    
    return categories_df_tf

def category_get_level_up(category_df: pd.DataFrame, category_id: int):
    '''
    Рассчитывает на каком уровне от корня дерева (сверху) находится данная категория (category_id)
    '''

    level = 1
    parentid = category_df[category_df['categoryid'] == category_id]['parentid'].iat[0]

    while pd.notna(parentid):
        level += 1
        parentid = category_df[category_df['categoryid'] == parentid]['parentid'].iat[0]

    return level

def category_get_level_down(category_df: pd.DataFrame, category_id: int):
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
            level_child = 1 + category_get_level_down(category_df, child['categoryid'])
            levels.append(level_child)
        level = max(levels)
    
    return level

def transform_timestamp_int_to_datetime(df_with_timestamp: pd.DataFrame, truncate: bool = False):
    '''
    Преобразование даты в поле `timestamp` из типа `int` в тип `datetime64[ms]` для возможности выполнения операция с датами
    '''
    items_df_tf = df_with_timestamp.copy()
    items_df_tf['timestamp'] = items_df_tf['timestamp'].astype('datetime64[ms]')

    if truncate:
        items_df_tf['timestamp'] = items_df_tf['timestamp'].dt.normalize()

    return items_df_tf

def property_values_drop_duplicates(items_df: pd.DataFrame):
    '''
    Удаление дублирующихся записей с одинаковыми значениями свойств объекта (в разных датах), 
    т.к. это событие не несет полезной информации - достаточно первичной записи нового значения в начальную дату
    '''

    items_df_cleaned = items_df.drop_duplicates(subset=['itemid', 'property', 'value'])
    return items_df_cleaned

def events_add_month_date_count_features(events_df: pd.DataFrame):
    '''
    - Добавляем дату и месяц в качестве признаков (извлекаем из timestamp),
    - добавляем расчетный признак - (общее) количество событий по пользователю
    '''
    df_tf = events_df.copy()
    df_tf['month'] = df_tf['timestamp'].dt.month
    df_tf['date'] = df_tf['timestamp'].dt.date

    # добавим суммарное количество событий для каждого пользователя
    df_tf['user_events_count'] = df_tf.groupby('visitorid')['event'].transform('count')

    return df_tf

def events_remove_duplicates(events_df: pd.DataFrame):
    '''
    Очистка дублей (полные копии в данных) - явная ошибка записи
    '''
    events_cleaned = events_df.drop_duplicates(ignore_index=True)
    return events_cleaned

def events_convert_to_wide_form(events_df: pd.DataFrame, by: typing.Literal['user','item'] = 'user'):
    '''
    convert events df to a wide form with event type as a separate column and value as events count per date,
    this is pivot table for events grouped with 'by' argument (user or item)
    '''

    by_col = 'visitorid' if by == 'user' else 'itemid'
    val_col = 'itemid' if by == 'user' else 'visitorid'

    event_wide = events_df.pivot_table(index=['month', 'date', by_col], columns=['event'], values=[val_col], aggfunc='count')
    event_wide.columns = event_wide.columns.droplevel(0)
    event_wide = event_wide.reset_index()
    event_wide.columns.name = None
    event_wide = event_wide[['month', 'date', by_col, 'view', 'addtocart', 'transaction']]

    return event_wide

def plot_events(events_df: pd.DataFrame, axs, x: str = 'timestamp', sundays: bool = False, kde=True, color: str = None):
    '''
    plot events histogram by date
    '''

    ax = sns.histplot(events_df, x=x, kde=kde, hue='event', color=color, palette='bright', multiple='layer', discrete=True, ax=axs)
    ax.grid(True)

    # добавим воскресения на график
    if sundays:
        # выделяем даты, которые являются дням недели = воскресение
        dates = events_df[x].dt.normalize().unique()
        sundays = [d for d in dates if d.dayofweek == 6]
    
        for sunday in sundays:
            ax.axvline(x=sunday, color='red', linestyle='--', linewidth=1, alpha=0.7)    

def events_remove_only_1_view(events_df: pd.DataFrame):
    '''
    filter events (and their users) that has only 1 "view" event for all history
    '''
    
    events_cleaned = events_df.copy()

    # добавим суммарное количество событий для каждого пользователя
    events_cleaned['user_events_count'] = events_cleaned.groupby('visitorid')['event'].transform('count')

    # добавим признак одного лишь просмотра для каждого пользователя
    events_cleaned['only_1_view'] = (events_cleaned['user_events_count'] == 1) & (events_cleaned['event'] == 'view')
    events_cleaned = events_cleaned[events_cleaned['only_1_view'] == False]
    events_cleaned = events_cleaned.drop(columns=['only_1_view'])

    # пересчитаем на очищенных данных
    events_cleaned['user_events_count'] = events_cleaned.groupby('visitorid')['event'].transform('count')

    original_size = events_df.shape[0]
    cleaned_size = events_cleaned.shape[0]
    removed = original_size - cleaned_size
    removed_perc = removed/original_size

    print(f'original events size = {original_size:,d}, cleaned_size = {cleaned_size:,d}, removed = {removed:,d} ({100 * removed_perc:.2f})')
    
    return events_cleaned