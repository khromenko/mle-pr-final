---
# CONTINUE.md — Project Guide for the Recommendation System
---

> This guide helps developers and AI assistants understand and work with this codebase.
> Continue automatically loads this file into context when working with this project.

---

## 1. Project Overview

### Purpose
This project is the final capstone of the Yandex Practicum **"ML Engineer with experience"** course.
It builds a **two-stage e-commerce recommendation system** and deploys it to a production-like environment.

**Business goal:** increase purchase volume and customer loyalty by serving relevant, personalized product
recommendations. The target action is user *interest* expressed as an event: `view`, `addtocart`, or `transaction`.

### Key Technologies
| Area | Tools |
|------|-------|
| Experimentation / EDA | Jupyter Notebook (`project.ipynb`, `project-review.ipynb`) |
| Data processing | pandas, polars (lazy), pyarrow (Parquet), scipy sparse |
| Candidates / retrieval | `implicit` (ALS collaborative filtering), FAISS (cosine similarity) |
| Ranking | CatBoost (`CatBoostClassifier`) |
| Hyperparameter tuning | Optuna |
| Experiment tracking | MLflow (remote Postgres DB + Yandex S3 artifact store) |
| Serving | FastAPI + Uvicorn (3 microservices) |
| Orchestration | Apache Airflow (Docker), 10-day retraining schedule |
| Monitoring | Prometheus + Grafana |
| Containerization | Docker / docker compose |

### High-Level Architecture
```
                    ┌─────────────────────────────────────────┐
   Productive env   │  recommendation-service (:8000)          │
   (serving layer)  │   /get_recommendations_{offline,online,  │
                    │                        full}  /stats     │
                    └───────┬──────────────────────┬───────────┘
                            │                      │
                    (online path)          (offline path)
                            │                      │
              ┌─────────────▼───────┐    ┌─────────▼─────────────┐
              │ event-service       │    │ ModelHandler           │
              │ (:8001) recent hist │    │ recommendations_personal│
              └─────────────────────┘    │ items_top_100_popular   │
                            │            └────────────────────────┘
              ┌─────────────▼───────┐
              │ content-service     │
              │ (:8002) similar     │
              └─────────────────────┘

   Training env (offline, Airflow DAG "my-recsys-pipeline")
   EXTRACT → CLEAN → TRANSFORM → GENERATE_CANDIDATES_ALS → FILTER_CANDIDATES_ALS
     → GENERATE_SIMILAR_ITEMS → GENERATE_CANDIDATES_CONTENT_{PREPARE,EXECUTE}
     → GENERATE_CANDIDATES_TOP_POPULAR → GENERATE_RANK_FEATURES → RANK_TRAIN
     → RANK_METRICS → [quality gate] → RANK_GENERATE → RELEASE_MODEL → RELEASE_MLFLOW
```

**Two-stage recommendation approach:**
1. **Candidate generation (retrieval):** merge top-100 from three sources — collaborative (ALS), content-based, and top-popular.
2. **Filtering + Ranking:** drop already-seen / inactive items, then rank candidates with CatBoost so the most
   relevant items appear at the top of a top-10 list.

### Rating scale for implicit feedback
Each event contributes points to the user–item rating: `view` = 1, `addtocart` = 3, `transaction` = 5.

---

## 2. Getting Started

### Prerequisites
- Python **3.10.13** (managed via pyenv — see `.python-version`)
- Docker + docker compose
- Optional: access to the project's remote Postgres + Yandex S3 (for MLflow) — credentials in `.env*`

### Installation
```bash
git clone https://github.com/khromenko/mle-pr-final
cd mle-pr-final

pyenv local 3.10.13
python -m venv .venv_mle-pr-final

# Linux/macOS
source .venv_mle-pr-final/bin/activate
# Windows (PowerShell)
# .venv_mle-pr-final\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Dependencies by concern
- `requirements.txt` — umbrella lockfile for the whole project (numpy pinned to 1.26.4 at lock time).
- `pipeline_requirements.txt` — model development / Airflow pipeline libs (pandas, polars, implicit, faiss-cpu,
  catboost, optuna, scikit-learn, scipy, seaborn, pyarrow, python-dotenv).
- `app/requirements_app.txt` — serving libs (fastapi, uvicorn, requests, prometheus-fastapi-instrumentator, pandas, pyarrow).
- `mlflow_requirements.txt` — mlflow, psycopg2-binary, boto3.
- `pipeline/airflow_requirements.txt` + `pipeline/airflow_constraints.txt` — Airflow image deps.

> **Note:** dependencies were iterated during development and some versions were rolled back by pip.
> The notebook and pipeline were fully re-verified at the pinned versions. Re-check after any dependency change.

### Data
- Source dataset (external): https://disk.yandex.ru/d/XPthmNk_pqEDaQ (`archive.zip`, ~291 MiB)
  containing `category_tree.csv`, `events.csv`, `item_properties_part1.csv`, `item_properties_part2.csv`.
- Unzip into `data/initial/`.

### Running the services (manual)
Configure paths in `.env`, then copy model artifacts from `data/model` → `data/recsys`
(after pipeline runs this is done automatically by `RELEASE_MODEL`). Key vars:
```
APP_ML_MODEL_PATH_RECOMMENDATIONS_PERSONAL=data/recsys/recommendations_personal.parquet
APP_ML_MODEL_PATH_ITEMS_TOP_100_POPULAR=data/recsys/items_top_100_popular.parquet
APP_CONTENT_PATH_SIMILAR_RECOMMENDATIONS=data/recsys/similar_recommendations.parquet
```
```bash
uvicorn app.recommendations_service:app --port 8000   # main recs service
uvicorn app.events.user_event_service:app --port 8001 # event store
uvicorn app.content.content_service:app --port 8002   # content (similar items)
```

### Running the services (Docker)
```bash
cd app
docker compose up --build     # build + start
docker compose up             # start without rebuild
docker compose stop           # stop, keep containers
docker compose down           # stop + remove containers
```

### Running tests
Tests hit live services, so start all three services first.
```bash
# seed online history (10 users × 20 events)
python -m pytest test/test_event_store.py -s

# main service in 3 modes (--case = online | offline | full)
python -m pytest test/test_service.py --case=online  -s
python -m pytest test/test_service.py --case=offline -s
python -m pytest test/test_service.py --case=full    -s

# individual service tests
python -m pytest test/test_content_service.py -s
```
Logs are written to `logs/app/` (`app.log`, per-module logs).

---

## 3. Project Structure

```
mle-pr-final/
├── app/                          # Serving environment (Docker working dir)
│   ├── recommendations_service.py# Main FastAPI recs app (offline/online/full, /stats)
│   ├── model_handler.py          # Loads personal + common recs, offline retrieval
│   ├── app_utils.py              # Env param helpers
│   ├── logging_config.py         # Logging setup
│   ├── events/                   # user_event_service.py + user_event_store.py (in-mem deque)
│   ├── content/                  # content_service.py + sim_model_handler.py (similar items)
│   ├── prometheus/prometheus.yml # Prometheus scrape config
│   ├── docker-compose.yaml       # 3 services + prometheus + grafana
│   ├── Dockerfile_{app,event,content}
│   ├── requirements_app.txt
│   ├── .env                      # .env passed into Docker
│   └── artifacts/data/recsys_mirror  # symlink → ../../data/recsys
├── pipeline/                     # Retraining environment (Airflow, Docker)
│   ├── dags/
│   │   ├── pipeline.py           # Main DAG "my-recsys-pipeline"
│   │   └── my_project_recsys/
│   │       ├── tasks/            # One module per pipeline stage (step_*.py)
│   │       └── utils/            # pipeline_utils.py, model_utils.py, utils.py, logging_config.py
│   ├── artifacts/data/           # Per-run artifact stores: source, clean, transform, ... release_model
│   ├── local_standalone/         # Run stages without Airflow (for debugging)
│   ├── plugins/airflow_local_settings.py
│   ├── docker-compose.yaml, Dockerfile
│   ├── airflow_requirements.txt, mlflow_requirements.txt, airflow_constraints.txt
│   └── .env
├── data/
│   ├── initial/    # source CSVs (events, item_properties, category_tree)
│   ├── preprocessing/  # EDA/cleaning artifacts
│   ├── model/      # first-version model artifacts
│   ├── recsys/     # "production" files consumed by the serving layer
│   └── EDA/eda.md
├── test/           # pytest suites (conftest.py, test_service.py, test_event_store.py, ...)
├── logs/           # local logs for pipeline + app
├── project.ipynb           # main dev notebook (EDA → model v1)
├── project-review.ipynb    # review notebook
├── mlflow_utils.py, run_mlflow_server_remote-db-s3.sh
├── Monitoring.md, grafana_dashboard.json, grapana_dashboard.JPG
├── requirements.txt, pipeline_requirements.txt, mlflow_requirements.txt
├── README.md (Russian), Monitoring.md
└── .python-version, .vscode/settings.json
```

### Important configuration files
- Root `.env` — env vars for notebook + local service debugging.
- `app/.env` — env vars passed into Docker containers.
- `pipeline/.env` — Airflow docker compose env (requires `AIRFLOW_UID`).
- `mlflow_utils.py` / `run_mlflow_server_remote-db-s3.sh` — MLflow bootstrap.
- `.vscode/settings.json` — sets `PYTHONPATH` for both `app` and `pipeline/dags`.

---

## 4. Development Workflow

### Coding conventions (observed)
- Python modules use **relative-to-package imports** (e.g. `import logging_config`, `from model_handler import ModelHandler`).
  `PYTHONPATH` must include the relevant root (`app` for services, `pipeline/dags` for the pipeline). See §6.
- Every service and pipeline module creates its logger via `logging_config.create_logger(__name__)`.
- Pipeline stages are **idempotent, self-contained modules**, each owning a dedicated artifact directory.
- Chinese comments are **not** used; code comments and docstrings are in **Russian**. Keep this style when editing.
- Code review annotations appear as `# [REVIEW] - Отлично | Можно лучше` markers — preserve/respect them.
- Configuration is read from env vars via `app_utils.get_app_param(...)` (app) and `utils._get_param/_get_path` (pipeline).

### Testing approach
- Black-box tests using `requests` against running services (see `test/`). `conftest.py` adds the `--case` option.
- `test/conftest.py` forces loading the **root** `.env` to avoid conflict with `app/.env`.
- No unit-test mocking; services must be up.

### Build & deploy
- Serving: `app/docker-compose.yaml` builds 3 images + Prometheus + Grafana.
- Retraining: `pipeline/docker-compose.yaml` runs Airflow; DAG `my-recsys-pipeline`.
- Release to production = `RELEASE_MODEL` deploy stage → publishes parquet artifacts to `data/recsys`.

### Contribution guidelines
Suggested: work on the DAG copy in `dags/`, add a `step_<name>.py`, register it in `pipeline.py`, seed expected output files, and re-run in `local_standalone` before wiring into Airflow.

---

## 5. Key Concepts

### Domain terminology
- **Stage** — pipeline step enum (`Stage` in `pipeline_utils.py`), e.g. `EXTRACT`, `TRANSFORM`, `RANK_TRAIN`.
- **DatasetName** — canonical dataset/file identifiers persisted as Parquet.
- **Candidate retrieval** — first stage producing a broad pool from multiple sources.
- **Ranking** — second stage that scores/orders candidates; loss = `Logloss`, model = CatBoostClassifier.
- **Quality gate** — `RANK_QUALITY_GATE` short-circuit; only proceeds if `release_approved` is true.
- **Cold start** — user with no personal recs → served `items_top_100_popular`.
- **Rating** — implicit implicit feedback points (view 1 / addtocart 3 / transaction 5).

### Core abstractions
- `ModelHandler` (app) — loads personal + common recommendations; offline lookup with fallback.
- `SimModelHandler` (app) — loads `similar_recommendations.parquet`; item→similar items.
- `UserEventStore` (app) — in-memory `defaultdict(lambda: deque(maxlen=APP_EVENT_HISTORY_MAX_ITEMS))` of recent history.
- `pipeline_utils` — Stage/DatasetName enums + save/load/window/quality helpers.
- `model_utils` — rating calc, ID encoders, ALS/CatBoost train & split helpers.

### Design patterns
- **Two-tower retrieval + ranker** (industry-standard recsys pattern).
- **Configuration via environment** (12-factor).
- **Per-stage artifact isolation** — no in-memory handoff; files are the interface.
- **Symlink + Docker volume mirroring** to guarantee identical paths on host and in container.

### Online recommendation algorithm
1. Query **event-service** `/event` for the user's `recent_n` items.
2. For each item, query **content-service** `/similar` to get top_k similar items.
3. Concatenate, sort by `score` desc, drop duplicate `itemid`, take top_k.
4. **Full mode:** interleave online and offline lists (odd/even positions), trim to top_k.

---

## 6. Common Tasks

### Setting `PYTHONPATH` (required for correct imports)
`app/.env` (services), root `.env` (tests), `pipeline/.env` (pipeline):
```
# services
PYTHONPATH=<repo>/app
# pipeline / notebook
PYTHONPATH=<repo>/pipeline/dags
```
VS Code `.vscode/settings.json`:
```json
{
  "python.envFile": "${workspaceFolder}/.env",
  "python.analysis.extraPaths": ["${workspaceFolder}/app", "${workspaceFolder}/pipeline/dags"],
  "terminal.integrated.env.linux": {
    "PYTHONPATH": "${workspaceFolder}:${workspaceFolder}/pipeline/dags"
  }
}
```

### Mirror data for Docker (run from repo root)
```bash
# recsys artifacts → app
mkdir -p ./app/artifacts/data
ln -sv "${PWD}/data/recsys" "${PWD}/app/artifacts/data/recsys_mirror"
# remove: unlink app/artifacts/data/recsys_mirror

# source data → pipeline
ln -sv "${PWD}/data/initial" "${PWD}/pipeline/artifacts/data/source/initial_mirror"
# release target
ln -sv "${PWD}/data/recsys" "${PWD}/pipeline/artifacts/data/release_model/data_recsys_mirror"
```

### Start MLflow server
```bash
pip install -r mlflow_requirements.txt
bash run_mlflow_server_remote-db-s3.sh   # UI: http://127.0.0.1:5000
```

### Run the pipeline without Airflow (debugging)
In `pipeline/local_standalone/pipeline.py`, uncomment the stages you want, then:
```bash
cd pipeline
python -m local_standalone.pipeline
```

### Start Airflow
```bash
cd pipeline
echo -e "\nAIRFLOW_UID=$(id -u)" >> .env
docker compose build
docker compose up            # UI: http://localhost:8080 (admin/admin)
docker compose down          # stop
docker compose down --volume # stop + reset DB
```
Trigger DAG manually at historical dates (scheduler won't fire for 2015 dates):
```bash
docker compose run --rm airflow-cli dags trigger my-recsys-pipeline -e 2015-08-26
docker compose run --rm airflow-cli dags trigger my-recsys-pipeline -e 2015-09-05
docker compose run --rm airflow-cli dags trigger my-recsys-pipeline -e 2015-09-15
```

### Add a new pipeline stage (suggested recipe)
1. Create `pipeline/dags/my_project_recsys/tasks/step_<name>.py` with a `step_execute(current_date)` entry point.
2. Add the stage to the `Stage` enum in `pipeline_utils.py`.
3. Persist/load artifacts via `pipeline_utils.data_save_dataset` / `data_load_dataset` using a new `DatasetName`.
4. Register a task in `pipeline/dags/pipeline.py` and wire it into the dependency chain.
5. Test via `local_standalone` before running under Airflow.

### Formatting the fallback / stats JSON
- Main service `/stats` merges internal `stats` with `model.get_stats()` — see `model_handler.py`.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `ModuleNotFoundError` for local modules | `PYTHONPATH` not set to `app` (services) or `pipeline/dags` (pipeline). See §6. |
| Pipeline never fires under Airflow | Start date is 2015 → scheduler won't catch up. Trigger manually with `dags trigger -e <date>`. |
| `503 sim ml model was not loaded` (content) | `similar_recommendations.parquet` missing — ensure symlink + artifact present, restart service. |
| Offline recs empty for a user | Normal for cold start; service falls back to `items_top_100_popular`. Check `/stats` empties. |
| `RuntimeWarning: OpenBLAS ... threadpool` | Expected in ALS step; `threadpoolctl.threadpool_limits(1, "blas")` is applied in `fit_model`. |
| Docker can't see data files | Symlink not created or volume not mapped; recreate symlinks (§6) and `docker compose up --build`. |
| Airflow plugin permission errors | `chmod 644 pipeline/plugins/airflow_local_settings.py` and `chmod 755 pipeline/plugins`. |
| MLflow connection errors | Verify DB/S3 env vars (see template) and that credentials are set. |
| `KeyError: 'items'` from event/content services | Upstream service returned no `items` key; see `# [REVIEW] - Можно лучше` note in `recommendations_service.py`. |
| Parallel user requests raise `KeyError` in event store | Known limitation — `defaultdict` is not fully thread-safe (`# [REVIEW]` note in `user_event_store.py`). |

### Debugging tips
- Logs: `logs/app/*.log` (services), `pipeline/logs/` (pipeline + Airflow).
- Use `local_standalone` to run a single stage in isolation with a fixed `current_date` (2015-08-26 default).
- Set `--reload --reload-dir app` on uvicorn during service development.
- Grafana dashboard: `grafana_dashboard.json`; screenshot in `grapana_dashboard.JPG`. Add Prometheus data source at
  `http://localhost:3000/connections/datasources` → type `Prometheus`, URL `http://prometheus:9090`.

---

## 8. References

- **GitHub repo:** https://github.com/khromenko/mle-pr-final
- **Data source:** https://disk.yandex.ru/d/XPthmNk_pqEDaQ
- **Project README (Russian, detailed):** `README.md`
- **Monitoring doc:** `Monitoring.md`
- **EDA notes:** `data/EDA/eda.md`
- **Notebooks:** `project.ipynb`, `project-review.ipynb`
- External libraries: [`implicit` ALS](https://github.com/benfred/implicit), (https://catboost.ai) CatBoost,
  [FAISS](https://github.com/facebookresearch/faiss), [FastAPI](https://fastapi.tiangolo.com/),
  [Apache Airflow](https://airflow.apache.org/), [MLflow](https://mlflow.org/),
  [Optuna](https://optuna.org/).

### Metric targets (from project brief)
`precision@k`, `recall@k`, `NDCG@k`, `coverage`, `novelty` — evaluated at top-k (users rarely look past positions 1–5).

---

## Future / [FUTURE] roadmap (from the brief)
- NLP sequence models (BERT4Rec, word2vec) and graph models for collaborative filtering.
- Alternative rankers (XGBoost, LightGBM) vs CatBoost.
- Category-level statistics features and latent property discovery.
- Infra/server-layer dashboards (CPU, memory, traffic, latency) in Grafana.

---
