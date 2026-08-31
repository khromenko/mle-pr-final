from collections import deque, defaultdict

# local imports
import logging_config
import app_utils

'''
User events store servive

Usage:
    - put() - to add new user event (interaction with item)
    - get() - get user items from fresh history
    - get_store() - get all users events store

'''

log = logging_config.create_logger(__name__)
class UserEvent:
    user_id: int
    item_id: int
    
    #TODO - учитывать тип взаимодействия для переобучения модели?
    #event_type = 'view' | 'addtocart' | 'transaction'

    def __init__(self, user_id: int, item_id: int):
        self.user_id = user_id
        self.item_id = item_id    

class UserEventStore:
    '''
    Online store for user-2-item interaction events.
    The most recent events are added to the head of the list
    '''
    def __init__(self):
        # Store user items in deque with up to APP_EVENT_HISTORY_MAX_ITEMS elements (see .env)
        # APP_EVENT_HISTORY_MAX_ITEMS=5
        self.event_store = defaultdict(lambda: deque(maxlen=int(app_utils.get_app_param('APP_EVENT_HISTORY_MAX_ITEMS'))))
        # [REVIEW] - Можно лучше - При одновременных запросах от разных пользователей может возникнуть KeyError.
        
        log.debug('User event store init done')

    def put(self, event: UserEvent):
        '''
        Add online user-2-item interaction event
        '''        
        user_id = event.user_id
        item_id = event.item_id

        log.debug(f'put event - user_id = {user_id}, item_id = {item_id}')
        
        user_items = self.event_store[user_id]
        
        # add new item to be at the top (beginning)
        user_items.appendleft(item_id)

        log.debug(f'event added: user_id = {user_id}, items = {user_items}')

        return list(user_items)

    def get(self, user_id: int, recent_n: int = 3) -> list[int]:
        '''
        Get event history items for user
        '''
        user_items = self.event_store[user_id]
        return list(user_items)[0:recent_n]
    
    def get_store(self) -> dict[int, list]:
        '''
        Get all users events store
        '''
        return {userid: list(self.event_store[userid]) for userid in self.event_store.keys()}