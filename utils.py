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

def load_categories_dataset_initial() -> pd.DataFrame:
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

def load_events_dataset_initial() -> pd.DataFrame:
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

def load_dataset_preprocessing(name: str) -> pd.DataFrame:
    '''
    Load dataset as a preporcessing result from $DATA_PATH_PREPROCESSING/{name}.parquet file
    '''
    data_path = _get_data_path_preprocessing()
    return pd.read_parquet(f'{data_path}/{name}.parquet')

def categories_convert_to_str_values(categories_df) -> pd.DataFrame:
    '''
    - convert int/float values to str values to treat this as a categorical data
    - empty parents will be converted to None
    '''
    categories_df_tf = categories_df.copy()
    categories_df_tf['parentid'] = categories_df_tf['parentid'].fillna(-1).astype(int)
    categories_df_tf = categories_df_tf.astype(str)
    categories_df_tf.loc[categories_df_tf['parentid'] == '-1', 'parentid'] = None
    return categories_df_tf

def categories_add_tree_structure_features(categories_df) -> pd.DataFrame:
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
    categories_df_tf['level'] = categories_df.apply(lambda row: 1+len(category_get_parents(categories_df, row['categoryid'])), axis=1)
    categories_df_tf['levels_down'] = categories_df.apply(lambda row: category_get_level_down(categories_df, row['categoryid']), axis=1)
    
    return categories_df_tf

def category_get_parents(category_df: pd.DataFrame, category_id: int) -> list:
    '''
    Возвращает всех родителей до верхнего уровня (до корня) дерева, относительно данной category_id,
    также возвращает всех родителей

    '''

    level = 1
    parentids = []

    parentid = category_df[category_df['categoryid'] == category_id]['parentid'].iat[0]

    while not pd.isna(parentid):
        parentids.append(parentid)
        level += 1
        parentid = category_df[category_df['categoryid'] == parentid]['parentid'].iat[0]

    return parentids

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

def category_transform_to_levels_wide(categories_df: pd.DataFrame) -> pd.DataFrame:
    '''
    - convert category df to wide form
    - extract parent category for each level and fill it in the dedicated column 
    - result columns would be named as - cat_level{X}
    '''
    cats_tf = categories_df.copy()
    # 1 - add empty columns
    for i in range(1, 7):
        cats_tf.insert(cats_tf.shape[1], f'cat_level{i}', [None]*cats_tf.shape[0] )

    # 2 - fill values with parents
    def fill_parents(row):
        parents = category_get_parents(categories_df, row['categoryid'])
        level = row['level']

        # this level
        row[f'cat_level{level}'] = row['categoryid']

        # other upper levels
        for i,p in enumerate(parents):
            if p is not pd.NA:
                row[f'cat_level{level-i-1}'] = p
        return row

    cats_tf = cats_tf.apply(lambda row: fill_parents(row), axis=1)

    return cats_tf

def category_transform_to_levels_wide_ohe(categories_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Transform categories wide-form levels to their one-hot encoded columns for each level (sparse result)
    - result columns would be named as - cat_level{X}_{parent_id}
    '''

    cats_ohe = pd.DataFrame()
    for i in range(1,7):
        one_hot_level_columns = categories_df[f'cat_level{i}'].str.get_dummies().add_prefix(f'cat_level{i}_')
        cats_ohe = pd.concat([cats_ohe, one_hot_level_columns], axis=1)
    
    return pd.concat([categories_df, cats_ohe], axis=1)

def transform_timestamp_int_to_datetime(df_with_timestamp: pd.DataFrame, truncate: bool = False) -> pd.DataFrame:
    '''
    Преобразование даты в поле `timestamp` из типа `int` в тип `datetime64[ms]` для возможности выполнения операция с датами
    '''
    items_df_tf = df_with_timestamp.copy()
    items_df_tf['timestamp'] = items_df_tf['timestamp'].astype('datetime64[ms]')

    if truncate:
        items_df_tf['timestamp'] = items_df_tf['timestamp'].dt.normalize()

    return items_df_tf

def property_values_drop_duplicates(items_props_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Удаление дублирующихся записей с одинаковыми значениями свойств объекта (в разных датах), 
    т.к. это событие не несет полезной информации - достаточно первичной записи нового значения в начальную дату
    '''

    items_props_df_cleaned = items_props_df.drop_duplicates(subset=['itemid', 'property', 'value'])
    return items_props_df_cleaned

def property_extract_item_property(items_props_df: pd.DataFrame, prop: typing.Literal['categoryid', 'available']) -> pd.DataFrame:
    '''
    Вытаскивание и преобразование свойства `'categoryid' | 'available'` в отдельный признак объекта для компактного представления историчности данного признака
    '''

    # выставляем индекс для быстрого поиска типа
    # отбираем все свойства нужного типа
    # переименовываем для удосбства
    # формируем окончательный набор и расположение колонок

    items_prop = items_props_df \
        .set_index('property') \
        .loc[prop] \
        .rename(columns={'value': prop}) \
        .sort_values(by=['itemid', 'timestamp']) \
        .reset_index(drop=True) \
        .astype({prop: 'int'})  \
        [['itemid', 'timestamp', prop]]

    return items_prop

def property_values_drop_bad_category(items_categories: pd.DataFrame, items_props_df: pd.DataFrame, categories_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Удаление тех объектов и их свойств из датасета `items_props_df`, у которых свойство categoryid ссылается на несуществующую категорию в датасете категорий `categories_df`
    '''

    # соединяем датасеты объектов с категориями с датасетом категорий - outer, чтобы захватить и не существующие связи
    items_categories_joined = pd.merge(items_categories, categories_df, how='outer', on='categoryid', indicator=True)

    # объекты с категорией, для которых нет связанных категорий
    items_bad_category = items_categories_joined[items_categories_joined['_merge'] == 'left_only']

    items_props_cleaned_df = items_props_df[~items_props_df['itemid'].isin(items_bad_category['itemid'])]
    return items_props_cleaned_df

def property_item_category_drop_bad_category(items_categories: pd.DataFrame, categories_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Удаление тех объектов и их категорий из датасета `items_categories`, у которых свойство categoryid ссылается на несуществующую категорию в датасете категорий `categories_df`
    - see also
        - items_categories - сформирована с помощью property_extract_item_category()
    '''

    # соединяем датасеты объектов с категориями с датасетом категорий - outer, чтобы захватить и не существующие связи
    items_categories_joined = pd.merge(items_categories, categories_df, how='outer', on='categoryid', indicator=True)

    # объекты с категорией, для которых нет связанных категорий
    items_bad_category = items_categories_joined[items_categories_joined['_merge'] == 'left_only']

    items_categories_cleaned = items_categories[~items_categories['itemid'].isin(items_bad_category['itemid'])]
    return items_categories_cleaned


def events_add_month_date_features(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    - Добавляем дату и месяц в качестве признаков (извлекаем из timestamp)
    '''
    df_tf = events_df.copy()
    df_tf['month'] = df_tf['timestamp'].dt.month
    df_tf['date'] = df_tf['timestamp'].dt.date

    return df_tf

def events_remove_duplicates(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Очистка дублей (полные копии в данных) - явная ошибка записи
    '''
    events_cleaned = events_df.drop_duplicates(ignore_index=True)
    return events_cleaned

def events_remove_bad_items(events_df: pd.DataFrame, items_props_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Очистка событий от объектов по которым нет связанных свойств - битые ссылки или ошибки синхронизации датасетов
    '''
    events_cleaned = events_df[events_df['itemid'].isin(items_props_df['itemid'])]
    return events_cleaned

def events_convert_to_wide_form(events_df: pd.DataFrame, by: typing.Literal['user','item'] = 'user') -> pd.DataFrame:
    '''
    convert events df to a wide form with event type as a separate column and value as events count per date,
    this is pivot table for events grouped with 'by' argument (user or item)
    '''

    by_col = 'userid' if by == 'user' else 'itemid'
    val_col = 'itemid' if by == 'user' else 'userid'

    event_wide = events_df.pivot_table(index=['month', 'date', by_col], columns=['event'], values=[val_col], aggfunc='count')
    event_wide.columns = event_wide.columns.droplevel(0)
    event_wide = event_wide.reset_index()
    event_wide.columns.name = None
    event_wide = event_wide[['month', 'date', by_col, 'view', 'addtocart', 'transaction']]

    return event_wide

def events_convert_to_user_item_event_counts(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    convert events df to a wide form with event type as a separate column and value as events count per user and item,
    '''

    events_count = events_df.pivot_table(index=['userid', 'itemid'], columns='event', aggfunc='count')['timestamp']
    events_count = events_count.reset_index()
    events_count.columns.name = None
    events_count

    return events_count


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

def events_remove_only_1_view(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    filter events (and their users) that has only 1 "view" event for all history
    '''
    
    events_cleaned = events_df.copy()

    # добавим суммарное количество событий для каждого пользователя
    events_cleaned['user_events_count'] = events_cleaned.groupby('userid')['event'].transform('count')

    # добавим признак одного лишь просмотра для каждого пользователя
    events_cleaned['only_1_view'] = (events_cleaned['user_events_count'] == 1) & (events_cleaned['event'] == 'view')
    events_cleaned = events_cleaned[events_cleaned['only_1_view'] == False]
    events_cleaned = events_cleaned.drop(columns=['only_1_view'])

    # пересчитаем на очищенных данных
    events_cleaned['user_events_count'] = events_cleaned.groupby('userid')['event'].transform('count')

    original_size = events_df.shape[0]
    cleaned_size = events_cleaned.shape[0]
    removed = original_size - cleaned_size
    removed_perc = removed/original_size

    print(f'original events size = {original_size:,d}, cleaned_size = {cleaned_size:,d}, removed = {removed:,d} ({100 * removed_perc:.2f})')
    
    return events_cleaned

def events_make_final_features(events_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Подготовка финального представления датасета по событиям (events_df) по итогам предобработки и анализа
    - переименование 'visitorid' в 'userid'
    - переупорядочивание колонок к виду
        - 'month', 'date', 'timestamp', 'userid', 'itemid', 'event', 'transactionid'
    '''
    events_tf = events_df.copy()
    if events_df.columns.str.contains('visitorid').sum() > 0:
        events_tf.rename(columns={'visitorid': 'userid'}, inplace=True)
        
    events_tf = events_tf[['month', 'date', 'timestamp', 'userid', 'itemid', 'event', 'transactionid']]
    return events_tf