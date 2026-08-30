# Мониторинг

Для мониторинга работы сервиса рекомендаций реализовано
    - сбор метрик
    - отправка в Prometheus
    - построен дашборд Grafana

В качестве метрик работы сервиса собираются следующие счетчики (Counter) - см. `app/recommendations_service.py`

- `full_recs_empty_query_count`
- `full_recs_success_query_count`
- `offline_recs_success_query_count`
- `offline_recs_empty_query_count`
- `online_recs_events_query_empty_count`
- `online_recs_events_query_success_count`
- `online_recs_events_query_fail_count`
- `online_recs_events_query_error_count`
- `online_recs_similar_query_error_count`
- `online_recs_similar_query_success_count`
- `online_recs_similar_query_empty_count`
- `online_recs_similar_query_fail_count`

Все метрики выведены на дашборд (настройка дашборда - `grafana_dashboard.json`)
Данные метрики собирают прикладные показатели успешных и неуспешных запросов по типам рекомендаций

![grapana_dashboard](grapana_dashboard.JPG) - 

### [FUTURE] Инфраструткурный слой и серверный слой
Для дополнительного контроля за слоем инфраструктуры и нагрузки на сервера, необходимо настроить дашборды по встроенным метрикам, которые уже передаются из приложения, благодаря встроенному инструментатору.
- CPU utilization 
- Memory utilization 
- Http request traffic 
- Latency 
