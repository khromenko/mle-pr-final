# Dockerfile

FROM apache/airflow:2.7.3-python3.10 

# установка библиотеки libgomp1 (OpenMP), которую использует implicit ALS
# требуются права root
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# вернем обратно
USER airflow

COPY airflow_requirements.txt ./tmp/requirements.txt
COPY mlflow_requirements.txt ./tmp/mlflow_requirements.txt
RUN pip install -U pip
RUN pip install -r ./tmp/mlflow_requirements.txt
RUN pip install -r ./tmp/requirements.txt


