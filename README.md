# Churn MLOps

[![CI](https://github.com/P-a-r-a-d-i-s-e/mlops-Izhboldin/actions/workflows/ci.yml/badge.svg)](https://github.com/P-a-r-a-d-i-s-e/mlops-Izhboldin/actions/workflows/ci.yml)

Сервис и воспроизводимый ML-пайплайн для предсказания оттока клиентов телеком-оператора (бинарная классификация).

## Задача

По характеристикам клиента (срок обслуживания, тариф, сумма начислений, тип контракта, способ оплаты, обращения в поддержку и др.) предсказать вероятность его ухода (`churn`) и обеспечить полный MLOps-цикл: воспроизводимую подготовку данных, сравнение моделей через конфиг, версионирование данных и пайплайна в DVC, трекинг экспериментов в MLflow, тестирование, CI/CD, инференс-сервис и мониторинг.

## Архитектура

- **Данные и артефакты (`DVC` + `MinIO`):** сырые/обработанные выборки и `models/model.joblib` версионируются через `dvc.yaml` и `dvc.lock` в S3-совместимом хранилище `MinIO`.
- **Эксперименты и реестр (`MLflow` + `PostgreSQL`):** обучение (`src/train.py`) логирует параметры, метрики, графики, `git_sha` и `data_md5`; алиас `@champion` управляет продовой моделью.
- **Инференс (`FastAPI`, `:8000`):** тонкий контейнер (165 МБ) забирает `@champion` (и `@challenger` для канарейки) по REST API с фолбэком на локальный `models/model.joblib`.
- **Наблюдаемость и автопереобучение (`Prometheus`, `Grafana`, `Evidently`, `Prefect 2`):** сбор метрик `/metrics`, 6 алертов, отчёт о дрейфе и ночной flow `src/flows/retrain.py` с канареечным выкатом.

```mermaid
flowchart LR
    Client["Клиент / curl :8000"] --> API["api (FastAPI, :8000)\n384M RAM | 1.0 CPU"]
    Prom["prometheus (:9090)\n256M RAM | 0.5 CPU"] -- "scrape /metrics (10s)" --> API
    Prom --- PromVol[("volume: promdata")]
    Graf["grafana (:3000)\n256M RAM | 0.5 CPU"] -- "PromQL" --> Prom
    Graf --- GrafVol[("volume: grafanadata")]
    API -- "REST HTTP (http://mlflow:5000)" --> MLflow["mlflow (Tracking & Registry, :5000)\n512M RAM | 0.5 CPU"]
    API -. "fallback (../models:/app/models:ro)" .-> LocalModel[("models/model.joblib")]
    MLflow -- "postgresql://postgres:5432" --> PG["postgres:16-alpine\n256M RAM | 0.5 CPU"]
    PG --- PGVol[("volume: pgdata")]
    MLflow -- "S3 (http://minio:9000)" --> MinIO["minio (:9000 API, :9001 UI)\n256M RAM | 0.5 CPU"]
    MinIO --- MinIOVol[("volume: miniodata")]
    Init["minio-init (one-shot mc mb)\n128M RAM"] -- "создаёт s3://mlflow" --> MinIO
```

## Что уже реализовано

- Генерация синтетического датасета (`src/data/generate.py`) с фиксированным `seed` и поддержкой режима дрейфа.
- Воспроизводимая подготовка данных (`src/data/prepare.py`): осмысленное заполнение пропусков `total_charges` и стратифицированное разбиение `train / val / test`.
- Автоматическая валидация данных перед обучением (`src/data/validate.py`, отчёт `reports/validation.json`).
- Единый `Pipeline` (`src/features.py`, `src/train.py`), паспорт модели `models/model_meta.json`, логирование экспериментов в MLflow (параметры, метрики, `git_sha`, `data_md5`, ROC-кривая, матрица ошибок, модель) и флаг `--no-mlflow` для CI/DVC.
- Независимая оценка на тесте, общий и сегментный quality gate (`min_roc_auc`, `min_roc_auc_segment`) и точки ROC-кривой (`src/evaluate.py`, `reports/eval_metrics.json`, `reports/roc.json`, `reports/SEGMENTS.md`).
- Воспроизводимый DVC-пайплайн (`dvc.yaml`, `dvc.lock`): стадии `generate -> prepare -> validate -> train -> evaluate`.
- Автогенерация таблицы лидеров из MLflow (`scripts/leaderboard.py`, `reports/LEADERBOARD.md`) и управление версиями в Model Registry (`src/service/model_loader.py`, `scripts/promote.py`, `docs/model-promotion.md`).
- Автоматическое тестирование ML-пайплайна и API (`tests/`): проверки схемы и воспроизводимости данных, препроцессинга, поведенческих свойств, метаморфных инвариантов, скорости инференса, дрейфа, сегментного gate и контракта FastAPI (`pytest`).
- Автоматический CI на GitHub Actions (`.github/workflows/ci.yml`): параллельные job `quality` (формат, линтер, `pytest` с покрытием), `pipeline` (воспроизведение на `--n 4000`, quality gate, публикация отчёта и комментария с метриками и дельтой в PR) и `docker` (сборка образа и проверка `whoami == appuser`).
- Инференс-сервис на FastAPI (`src/service/app.py`, `src/service/schemas.py`): загрузка модели в `lifespan`, `/health`, `/ready`, `/model/info`, `/metrics`, `/predict`, `/predict/batch`, `/explain`, `/reload`, `/canary` (детерминированная маршрутизация `champion` / `@challenger`), строгая Pydantic-валидация и сквозной `X-Request-ID`.
- Контейнеризация (`docker/Dockerfile`, `.dockerignore`, `docker/requirements-service.txt`): multi-stage сборка на базе `python:3.11-slim@sha256:...`, запуск от `appuser`, `HEALTHCHECK` и разделение runtime-зависимостей от библиотек обучения.
- Локальный прод-стенд (`docker/docker-compose.yml`, `docker/Dockerfile.mlflow`): `api` + `mlflow` + `postgres` + `minio` (`minio-init`) + `prometheus` + `grafana`, healthchecks, лимиты памяти и вынос секретов в `.env`.
- Наблюдаемость и SLO (`monitoring/`, `docs/slo.md`, `docs/runbook.md`): метрики Prometheus (`/metrics` с разбивкой по `variant`), 6 правил оповещений (`ServiceDown`, `ModelNotLoaded`, `HighLatencyP95`, `HighErrorRate`, `ErrorBudgetBurningFast`, `PredictionDistributionShift`), авто-провижининг дашборда Grafana (8 панелей, включая канареечный выкат) и инструкции дежурного.
- Мониторинг данных и дрейфа (`src/monitoring/drift.py`, `Evidently 0.4.40`): отчёты `reports/drift.html` и `reports/drift.json`, срезный анализ `reports/SEGMENTS.md` и таблица деградации `reports/DRIFT.md`.
- Оркестрация переобучения и канареечный выкат (`src/flows/retrain.py`, Prefect 2): ночная проверка дрейфа, guardrails безопасности данных (`min_rows`, `max_missing_share`), честное сравнение кандидата с прод-моделью на общем `fresh_test`, канарейка `@challenger` с автооткатом, промоут и журнал прогонов `reports/retrain_log.jsonl`.
- CD и публикация релизов (`.github/workflows/cd.yml`): сборка по тегу `v*`, обучение модели, гейт размера `< 500 МБ`, smoke-проверка `/health`, `/predict` и `/model/info`, генерация `SBOM` (`sbom.spdx.json`) и публикация в GHCR.
- Защита репозитория: `.gitignore`, `.env.example`, `pre-commit` (`ruff`, проверка YAML и больших файлов).

## Выбор модели

По результатам 11 прогонов в MLflow (`reports/LEADERBOARD.md`) выбрана логистическая регрессия `logreg` (`C=0.05`, `max_iter=1000`) с порогом классификации `0.245`:

- **Метрика отбора:** `ROC-AUC` (показывает качество ранжирования независимо от порога и дисбаланса классов) и `PR-AUC` (устойчива к дисбалансу ~20.6 % положительного класса). `logreg (C=0.05)` дала наивысшие значения на валидации (`ROC-AUC = 0.8088`, `PR-AUC = 0.5203`), превзойдя `gradient_boosting` (`0.8062`) и `random_forest` (`0.8016`), поскольку структура данных хорошо описывается линейным логитом и модель обучается быстрее и стабильнее.
- **Порог классификации (`0.245`):** подобран на валидационной выборке по максимуму `F1` (`0.534`–`0.540` против `0.388` при `0.5`). В задаче удержания стоимость потери клиента выше стоимости промо-предложения, поэтому приоритет отдан полноте (~68 % выявленного оттока).

## Данные и пайплайн

Сырой и обработанный датасеты (`data/raw/churn.csv`, `data/processed/*.csv`) и обученная модель (`models/model.joblib`) управляются через `dvc.yaml` и `dvc.lock`. Описание колонок и известных дефектов приведено в `data/README.md`.

Настройки удалённого хранилища (S3-совместимый MinIO `s3://mlops/churn`, `http://localhost:9000`) хранятся в `.dvc/config`, а ключи доступа — локально в `.dvc/config.local`.

Как получить данные и воспроизвести пайплайн с чистого клона:

```bash
git clone <url-репозитория>
cd <папка-проекта>
pip install -r requirements.txt
dvc remote modify --local minio access_key_id minioadmin
dvc remote modify --local minio secret_access_key minioadmin
dvc pull
dvc repro
```

### Зачем в MLflow логировать `data_md5`, если `git_sha` уже логируется

`git_sha` фиксирует только версию кода и конфигурации, но сами данные в Git не хранятся. Кроме того, данные могут измениться до коммита (или в одном коммите код не менялся, а `dvc.lock` / данные обновились или взяты из другой выгрузки). Тег `data_md5` из `dvc.lock` однозначно привязывает прогон MLflow к конкретным байтам обучающего датасета.

### Почему `.dvc`-файлы и `dvc.lock` коммитятся в Git, а сам датасет — нет

Git хранит полную историю бинарных файлов целиком, из-за чего репозиторий быстро разрастается на сотни мегабайт и гигабайт. В `.dvc`-файлах и `dvc.lock` хранятся только лёгкие текстовые метаданные (хеши `md5`, размеры и параметры), связывающие коммит кода с конкретной версией данных в удалённом хранилище.

### Что произойдёт, если убрать `src/features.py` из `deps` стадии `train`

При изменении препроцессинга в `src/features.py` команда `dvc repro` посчитает стадию `train` актуальной и пропустит переобучение. В результате в продакшен попадёт старая модель без видимых ошибок, а метрики в отчётах не будут соответствовать текущему коду.

## Трекинг экспериментов (MLflow)

Запуск локального сервера MLflow:

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```

Обучение с логированием в MLflow и обновление таблицы лидеров:

```bash
python -m src.train
python scripts/leaderboard.py
```

Для запуска без MLflow (в DVC и CI) используется флаг `--no-mlflow`.

## Быстрый старт

Запуск опубликованного сервиса одной командой (без клонирования и Python):

```bash
docker run --rm -p 8000:8000 ghcr.io/p-a-r-a-d-i-s-e/mlops-izhboldin:1.2.0
```

Локальная разработка:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

Проверка с чистого клона (чек-лист защиты):

```bash
git clone https://github.com/P-a-r-a-d-i-s-e/mlops-Izhboldin.git check && cd check
dvc pull
docker compose -f docker/docker-compose.yml up -d
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/request.json
pytest -q
docker compose -f docker/docker-compose.yml down -v
```

Локальная проверка окружения, пайплайна и качества:

```bash
python -m src.smoke_check
dvc repro
dvc metrics show
ruff format --check src tests scripts && ruff check src tests scripts
pytest --cov=src --cov-report=term-missing
```

## Тестирование и покрытие

Набор из 53 тестов (`tests/test_smoke.py`, `tests/test_data.py`, `tests/test_features.py`, `tests/test_model.py`, `tests/test_api.py`, `tests/test_model_loader.py`, `tests/test_monitoring_and_segments.py`, `tests/test_retrain_flow.py`) проверяет:

- целостность схемы, диапазоны признаков, отсутствие дубликатов `customer_id`, заполнение `total_charges`, детерминированность генерации и стратифицированного разбиения, валидаторы `CHECKS`;
- устойчивость препроцессинга к неизвестным категориям, перестановке колонок, одной строке с пропусками и отсутствие утечки `churn` и `customer_id` в признаки;
- поведенческие свойства модели (рост обращений в поддержку повышает риск оттока; более длинный контракт и больший стаж `tenure_months` снижают риск оттока), порог качества `ROC-AUC > 0.70`, детерминизм переобучения и независимость предсказания от соседей по батчу;
- два метаморфных теста (дублирование строки и добавление лишней неизвестной колонки не меняют ответ) и тест производительности инференса (`1000` строк быстрее `1.0` с, маркер `@pytest.mark.slow`);
- контракт FastAPI через `TestClient`: `/health`, `/ready`, `/model/info`, `/metrics` (счётчики/гистограммы/gauge Prometheus с меткой `variant`), `/predict`, `/predict/batch`, `/explain`, `/reload`, `/canary` (детерминированное сплитование трафика `champion` / `canary`), коды `422` и `503`, передачу `X-Request-ID`, а также загрузчик моделей (`ModelHolder`) по HTTP REST и проверку сигнатуры;
- детектор дрейфа Evidently (`train` vs `val` без дрейфа и `--drift` с дрейфом) и сегментный quality gate в `src/evaluate.py`;
- оркестратор переобучения (`src/flows/retrain.py`): guardrails безопасности свежей выгрузки (`min_rows`, `max_missing_share`), три исхода (`skipped`, `rejected`, `promoted`), сравнение моделей на общем тесте, откат канарейки при всплеске ошибок и запись `reports/retrain_log.jsonl`.

Текущее покрытие кода по `pytest --cov=src --cov-report=term-missing` составляет **62 %** (`src/features.py` — 100 %, `src/logging_setup.py` — 100 %, `src/config.py` — 100 %, `src/service/schemas.py` — 100 %, `src/service/app.py` — 84 %, `src/flows/retrain.py` — 68 %, `src/monitoring/drift.py` — 67 %, `src/service/model_loader.py` — 55 %).

Почему нет смысла доводить покрытие до 100 %:

- **CLI-обёртки (`main()`, `if __name__ == "__main__"`) и `src/smoke_check.py`**: содержательная логика вынесена в чистые функции (`clean`, `CHECKS`, `build_preprocessor`, `build_pipeline`) и уже протестирована, а сами CLI-скрипты и файловый ввод/вывод проверяются прогоном `dvc repro` в пайплайне.
- **Сетевая и графическая обвязка (`log_to_mlflow`, `matplotlib`-графики, клиентские вызовы `ModelHolder` к MLflow Registry)**: стопроцентное покрытие через моки проверяет только сами моки и делает тесты хрупкими; реальное взаимодействие надёжнее проверять интеграционными тестами против поднятого сервиса.
- **Защитные ветки для сбоев окружения (`git_sha()`, `data_md5()` `except`-ветки)**: тривиальные фолбэки, тестирование которых ради процента не снижает риск реальных ошибок.

## Непрерывная интеграция (CI)

Workflow `.github/workflows/ci.yml` запускается на каждый `pull_request` и `push` в `main` в двух параллельных job:

- `quality`: `ruff format --check src tests scripts`, `ruff check src tests scripts` и `pytest --cov=src --cov-report=term-missing`.
- `pipeline`: воспроизводит пайплайн на чистом раннере (`generate --n 4000 -> prepare -> train --no-mlflow -> evaluate`), применяет quality gate `min_roc_auc`, сохраняет папку `reports/` в артефакт `metrics` и для PR оставляет комментарий с таблицей метрик и дельтой к `main`.

### Кэширование зависимостей в CI

В обоих job включён `cache: pip` в `actions/setup-python@v6` (ключ кэша привязан к `requirements*.txt`):

- Первый прогон (холодный кэш, `pip install`): `1m 1с`.
- Повторный прогон (тёплый кэш): `51с`.

### Почему проверка `pytest` в CI полезнее, чем в `pre-commit`

1. **Чистая среда вместо «у меня работает»:** `pre-commit` выполняется в локальном окружении разработчика, где уже лежат сгенерированные данные, вручную доставленные пакеты и неотслеженные файлы. CI каждый раз стартует на чистом `ubuntu-latest` и мгновенно выявляет забытые зависимости, отсутствующие `__init__.py` или тесты, случайно опирающиеся на локальный `data/raw/churn.csv`.
2. **Нельзя обойти перед мержем:** локальный хук может быть не установлен (`pre-commit install` забыли после клона) или пропущен через `--no-verify`. При включённой защите ветки `main` красный статус `quality` в CI физически блокирует мерж.
3. **Скорость коммитов:** в `pre-commit` оставляют быстрые проверки стиля (1–2 с), чтобы не тормозить локальную работу, а полный `pytest` и воспроизведение пайплайна выносят в параллельные CI-job.

## Инференс-сервис (FastAPI)

Запуск сервиса локально:

```bash
make serve
```

Интерактивная документация Swagger UI с примерами запросов доступна на `http://localhost:8000/docs`, схема — на `/openapi.json`.

Каждый запрос получает заголовок `X-Request-ID` (если заголовок передал клиент, он сохраняется, иначе генерируется UUID) и пишется в каждую строку лога (`[req=...]`). Модель загружается один раз в `lifespan` (сначала из MLflow Model Registry по алиасу `@champion`, при недоступности сервера — локальный `models/model.joblib`).

### Контракт API

| Метод и путь | Назначение | Коды ответа |
|---|---|---|
| `GET /health` | Статус процесса (`ok` / `degraded`), `model_loaded`, `model_version`, поля канарейки (`canary_loaded`, `canary_share`) | `200` |
| `GET /ready` | Готовность принимать инференс-трафик | `200`, `503` (модель не загружена) |
| `GET /model/info` | Версия сервиса (`service_version`) и метаданные загруженной модели (`source`, `name`, `alias`, `version`, `run_id`, `git_sha`) | `200`, `503` |
| `GET /metrics` | Метрики сервиса в формате Prometheus (`prediction_requests_total`, `prediction_latency_seconds`, `prediction_probability`, `model_loaded`, `canary_traffic_share`) | `200` |
| `POST /predict` | Предсказание для одного клиента (`Customer`, маршрутизация `champion` / `canary` по `customer_id`) | `200`, `422`, `503` |
| `POST /predict/batch` | Батч-предсказание для списка `items` (`1..1000` клиентов) | `200`, `422`, `503` |
| `POST /explain` | Предсказание и топ-5 вкладов признаков (`linear_contribution` или `global_importance`) | `200`, `422`, `503` |
| `POST /reload` | Перезагрузка `@champion` и `@challenger` без рестарта процесса | `200`, `503` |
| `POST /canary` | Динамическое изменение доли трафика на `@challenger` (`share` в `[0.0, 1.0]`) | `200`, `422` |

Формат входного объекта `Customer` (пример: `examples/request.json`):

- `tenure_months`: целое `0..200`
- `monthly_charges`: число `0..1000`
- `total_charges`: число `>= 0` или `null` (опционально)
- `contract_type`: `"month-to-month"` | `"one_year"` | `"two_year"`
- `internet_service`: `"fiber"` | `"dsl"` | `"none"`
- `payment_method`: `"electronic_check"` | `"mailed_check"` | `"bank_transfer"` | `"credit_card"`
- `num_support_calls`: целое `0..100`
- `has_tech_support`: `0` или `1`
- `is_senior`: `0` или `1`
- `avg_monthly_gb`: число `0..5000`

Пример ответа `POST /predict`:

```json
{
  "churn_probability": 0.925187,
  "churn": 1,
  "threshold": 0.245,
  "model_version": "local:logreg:unknown"
}
```

При нарушении типов, диапазонов или допустимых категорий сервис возвращает `422 Unprocessable Entity` с указанием проблемного поля; если модель не загружена — `503 Service Unavailable`.

### Сравнение производительности: одиночные запросы против батча

Замер на `uvicorn` для 100 объектов (`examples/request.json`):

- `100` последовательных запросов `POST /predict` (keep-alive HTTP): **`0.916 с`** (при 100 отдельных вызовах `curl` в цикле накладные расходы ещё выше из-за создания процесса и TCP-рукопожатия на каждый запрос).
- `1` запрос `POST /predict/batch` на `100` записей: **`0.012 с`** (ускорение в **77 раз**).

Разница объясняется тем, что при одиночных вызовах накладные расходы (HTTP-заголовки, сериализация JSON, валидация Pydantic, создание `pandas.DataFrame` и вызов `scikit-learn`) платятся 100 раз, а в `/predict/batch` `ColumnTransformer` и линейная модель обрабатывают весь батч за один векторизованный проход по матрице.

## Контейнеризация (Docker)

Multi-stage сборка (`docker/Dockerfile`) собирает колёса в стадии `builder` с `build-essential` и копирует только установленные пакеты и код сервиса в минимальный `runtime`-образ на базе `python:3.11-slim`:

```bash
make docker-build
make docker-run
docker run --rm churn-service:local whoami   # appuser
```

Ключевые решения:

- `.dockerignore` исключает `.git`, `.venv`, `data/`, `tests/`, `reports/`, `mlruns/`, кэши — размер контекста сборки уменьшен до **54.6 КБ** (при пороге < 5 МБ).
- `docker/requirements-service.txt` содержит только runtime-пакеты инференса без `mlflow`, `dvc`, `prefect`, `evidently` и `pytest`, что снижает размер образа и поверхность атаки.
- Процесс запускается от непривилегированного пользователя `appuser` (`uid 10001`), а `HEALTHCHECK` опрашивает `/health` и проверяет флаг `model_loaded`.
- **Порядок слоёв:** `COPY docker/requirements-service.txt` и `pip install` идут до `COPY src/`, поэтому правка кода сервиса пересобирает только верхние лёгкие слои за пару секунд без переустановки зависимостей.
- **Модель в образе против тома:** `COPY models/` делает образ самодостаточным (удобно для релизов и CD), а `-v $(CURDIR)/models:/app/models:ro` позволяет подменять `models/model.joblib` без пересборки (удобно при разработке и локальном стенде).

### Воспроизводимость базового образа (digest)

Базовый образ зафиксирован по точному SHA-256 дайджесту `python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34` вместо плавающего тега `python:3.11-slim`.

**Размен:** сборка остаётся бит-в-бит воспроизводимой во времени (тег `3.11-slim` не уедет незаметно на новый патч Debian/Python), но автоматические патчи безопасности базового образа больше не приезжают сами — digest нужно периодически обновлять вручную или через бота вроде Dependabot.

### Оптимизация размера и разбор слоёв (`docker history`)

| Этап оптимизации | Что убрано | Результат / размер |
|---|---|---|
| Без `.dockerignore` и `python:3.11` | Полный образ Debian + весь репозиторий (`.venv`, `.git`, `data/`) | > 1.2 ГБ (контекст сотни МБ) |
| Добавлен `.dockerignore` | Исключены `.venv`, `.git`, `data/`, `mlruns/`, `tests/` | контекст **54.6 КБ** |
| Базовый образ `python:3.11-slim` | Убраны лишние системные утилиты и заголовочные файлы | базовый слой ~130 МБ |
| Multi-stage (`builder` -> `runtime`) | Компилятор `build-essential` остаётся в стадии сборки | минус ~250–300 МБ в финальном образе |
| Отдельный `requirements-service.txt` | Убраны `mlflow`, `dvc`, `prefect`, `evidently`, `pytest` | итоговый образ: **165 МБ** (в сжатом виде по `docker images`, < 500 МБ) |

Разбор `docker history churn-service:local`: самый тяжёлый пользовательский слой — `COPY --from=builder /install /usr/local` (научные пакеты `scipy`, `numpy`, `pandas`, `scikit-learn` с нативными библиотеками), второй по объёму — базовый слой `python:3.11-slim`.

### Проверка уязвимостей образа

Сканирование `aquasec/trivy image --severity HIGH,CRITICAL churn-service:local`:

- **`CRITICAL`: 0**, **`HIGH`: 58** (56 в системных пакетах базового образа Debian 13.8 + 2 в `setuptools/_vendor`: `jaraco.context 5.3.0` (`CVE-2026-23949`) и `wheel 0.45.1` (`CVE-2026-24049`)).
- Во всех прикладных Python-пакетах сервиса (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `httpx`, `prometheus-client`) найдено **0 уязвимостей**.
- **Разбор и реакция:** системные CVE в `util-linux` (`mount`/`login`/`bsdutils`), `systemd-homed`, `sqlite3`, `perl-Archive-Tar` и `openssl` (QUIC) не применимы к инференс-сервису (процесс работает от непривилегированного `appuser` без монтирования ФС, SQLite FTS5, распаковки tar и QUIC); `setuptools` не вызывается в рантайме. Доступные фиксы Debian (`libc6`, `libssl3t64`, `libzstd1`) будут подхвачены при плановом обновлении pinned SHA-256 дайджеста `python:3.11-slim`.

## Локальный стенд (Docker Compose)

Полный стек сервисов описывается в `docker/docker-compose.yml` и поднимается с чистого клона одной командой:

```bash
make up          # docker compose -f docker/docker-compose.yml up -d --build
make down        # остановка контейнеров (тома pgdata и miniodata сохраняются)
```

Секреты и пароли задаются через `.env` (шаблон — `.env.example`, сам `.env` в `.gitignore`); при отсутствии `.env` на чистом клоне срабатывают безопасные значения по умолчанию (`mlflow` / `minioadmin`). Архитектурная схема стенда приведена в разделе [`Архитектура`](#архитектура).

### Лимиты ресурсов и автоматическая инициализация

- `minio-init` (`bitnamilegacy/minio-client:latest`) дожидается `service_healthy` от `minio`, автоматически создаёт бакеты `mlflow` и `mlops` и завершается со статусом `exited (0)` — после `docker compose down -v && docker compose up -d` ручных действий не требуется.
- `postgres` и `minio` имеют `healthcheck` (`pg_isready` и `mc ready local`), а `mlflow` стартует только после `service_healthy` обоих хранилищ и `service_completed_successfully` у `minio-init`.
- Все контейнеры ограничены по памяти (`api`: 384 МБ, `mlflow --workers 1`: 512 МБ, `postgres`: 256 МБ, `minio`: 256 МБ, `prometheus`: 256 МБ с retention `2d`, `grafana`: 256 МБ, `minio-init`: 128 МБ), что исключает каскадный OOM и позволяет стенду стабильно работать на ноутбуках с 8 ГБ ОЗУ.
- Контейнер `api` не включает тяжёлый `mlflow` SDK (образ остаётся 165 МБ) и при наличии `http://mlflow:5000` забирает `@champion` / `Production` через REST API и `httpx` с проверкой сигнатуры.

### Отказоустойчивость при падении MLflow

При остановке трекинг-сервера (`docker compose -f docker/docker-compose.yml stop mlflow`) сервис `api` не падает: быстрая TCP/DNS-проверка (`_is_tracking_reachable`) фиксирует недоступность `http://mlflow:5000`, пишет `WARNING` в лог и загружает локальный `/app/models/model.joblib` — эндпоинт `/predict` продолжает отвечать `200 OK` с версией `local:logreg:...`.

## Мониторинг, алерты и SLO

### Метрики и дашборд Grafana

Сервис отдаёт метрики в формате Prometheus на `GET /metrics`:

- `prediction_requests_total{endpoint, status, variant}` (`Counter`): число запросов по эндпоинтам, статусам (`ok` / `error`) и вариантам модели (`champion` / `canary`).
- `prediction_latency_seconds{endpoint, variant}` (`Histogram`): время обработки запроса с учётом упавших запросов (`try ... finally`).
- `prediction_probability{variant}` (`Histogram`): распределение предсказанных вероятностей оттока для контроля дрейфа и сравнения `champion` vs `canary`.
- `model_loaded` (`Gauge`): `1`, если основная модель загружена, иначе `0`.
- `canary_traffic_share` (`Gauge`): текущая доля трафика, направляемая на канареечную модель `@challenger`.

В стенде (`make up`) поднимаются Prometheus (`http://localhost:9090`, конфиг `monitoring/prometheus.yml`) и Grafana (`http://localhost:3000`, авто-провижининг datasource + дашборд `monitoring/grafana/dashboards/churn-service.json` из 8 панелей: `model_loaded`, остаток бюджета ошибок SLO, RPS по эндпоинтам, доля ошибок, latency `p50`/`p95`/`p99`, медиана вероятности с разбивкой `{{variant}}`, latency `Canary vs Champion p95` и `canary_traffic_share`).

### Нагрузочный эксперимент (`/predict` против `/predict/batch`)

По замерам на `500` объектах (`reports/LOAD_TEST.md`):

- `500` одиночных `POST /predict`: **`11.623 с`** (`43.0 obj/s`, `p50 = 21.66 мс`, `p95 = 32.45 мс`, `p99 = 40.96 мс`).
- `5` батчей по `100` через `POST /predict/batch`: **`0.131 с`** (`3810.4 obj/s`, `p50 = 26.43 мс`, `p95 = 30.82 мс`, `p99 = 31.66 мс`) — ускорение в **88.6 раза**.

Один вызов батча на 100 записей занимает почти столько же времени, сколько 1 одиночный запрос, так как ~20 мс уходит на HTTP/JSON/Pydantic/DataFrame накладные расходы, а векторизованный расчёт по матрице выполняется за единицы миллисекунд.

![Сравнение задержек /predict и /predict/batch](reports/load_test_latency.png)

### Алерты, SLO и runbook

В `monitoring/alerts.yml` настроены 6 правил (у каждого заданы `for` и инструкция `action`, подробный регламент — в `docs/runbook.md`):

- `ServiceDown` (`critical`, `for: 30s`): `up{job="churn-api"} == 0` (контейнер `api` остановлен или недоступен).
- `ModelNotLoaded` (`critical`, `for: 1m`): `model_loaded == 0` (процесс жив, но модель не загружена).
- `HighLatencyP95` (`warning`, `for: 5m`): `p95 > 500 мс`.
- `HighErrorRate` (`critical`, `for: 1m`): доля ошибок > **5 %** за 5 минут. Порог `5 %` выбран как баланс: `1 %` при низком ночном трафике срабатывает ложно от одиночных сбоев или рестарта, а `20 %` реагирует слишком поздно, когда пятая часть пользователей уже не получает прогнозы.
- `ErrorBudgetBurningFast` (`warning`, `for: 15m`): скорость расхода бюджета ошибок SLO превышает норму в 14 раз.
- `PredictionDistributionShift` (`warning`, `for: 10m`): медиана `prediction_probability > 0.25` (ранний онлайн-сигнал сдвига предсказаний).

SLO (`docs/slo.md`): **99 % запросов к инференсу обрабатываются быстрее 300 мс за календарный месяц** (бюджет ошибок — 1 %).

**Почему `model_loaded == 0` — `critical`, а `p95 > 500ms` — `warning` (и роль колл-центра):** когда модель не загружена, сервис полностью неработоспособен и отдаёт `503` на каждый запрос (полный простой бизнес-функции). При `p95 > 500ms` прогнозы продолжают приходить с деградацией скорости. Однако если сервис вызывается оператором колл-центра вживую во время диалога с клиентом, пауза свыше ~300–500 мс срывает разговор и вызывает таймауты CRM, поэтому для онлайн-сценария целевой порог держат на уровне `300 мс` (SLO) и при затяжном превышении эскалируют задержку до `critical` / заморозки релизов.

## Мониторинг данных, дрейф и сегментный gate

Проверка дрейфа (`src/monitoring/drift.py`, `Evidently 0.4.40`):

```bash
make drift
```

Команда генерирует срез «следующего квартала» (`data/raw/fresh.csv`, `--drift`) и строит отчёт относительно обучающей выборки `data/processed/train.csv` в двух форматах: визуальный `reports/drift.html` для разбора человеком и машиночитаемый `reports/drift.json` для автоматического пайплайна переобучения.

### Основные результаты (подробнее в `reports/DRIFT.md` и `reports/SEGMENTS.md`)

- **Контроль `train.csv` vs `val.csv`:** `dataset_drift = false`, `0` дрейфующих колонок — инструмент не даёт ложных срабатываний на одном распределении.
- **Квартальный сдвиг `train.csv` vs `fresh.csv`:** дрейфуют `monthly_charges` (`58.11 -> 75.73`, Wasserstein), `num_support_calls` (`1.09 -> 1.70`, Wasserstein), `total_charges` (Wasserstein) и `internet_service` (доля `fiber` `41.9 % -> 58.4 %`, Jensen-Shannon); доля оттока `churn` выросла с `20.6 %` до `31.2 %`.
- **Деградация качества:** `ROC-AUC` упал с **`0.8075`** (`test.csv`) до **`0.7883`** (`fresh.csv`, `-0.0192`), а онлайн-медиана предсказанной вероятности `prediction_probability` сместилась с **`0.1440`** до **`0.2988`** (`+0.1549`).
- **Сегментный quality gate (`src/evaluate.py`):** помимо общего порога `min_roc_auc = 0.75`, проверяется каждый сегмент размером `> 200` строк в разбиениях `contract_type`, `internet_service` и `tenure_bucket` на порог `min_roc_auc_segment = 0.70` (таблица по всем срезам — в `reports/SEGMENTS.md`). Отдельный отчёт Evidently по сегменту `fiber` дополнительно выявляет дрейф `contract_type`, скрытый в общей агрегации.

### Почему нельзя переобучать модель автоматически при каждом обнаруженном дрейфе

1. **Сценарий сбоя ETL (отравление данных):** если в источнике данных сломался парсер или джоин (например, у новых клиентов `monthly_charges` или `tenure_months` временно приезжают как `0` или `NaN`), Evidently мгновенно зафиксирует сильный data drift. Автоматическое переобучение без проверки человека и валидации переобучит модель на битых данных и выкатит сломанную модель в продакшен, где до этого старая модель хоть как-то работала на корректных входах.
2. **Сезонная или короткая акция / большая выборка:** на миллионе строк статистический тест находит значимым микросдвиг в 0.5 %, а однодневная промо-кампания не меняет долгосрочное поведение. Переобучение оправдано только тогда, когда дрейфуют важные признаки, исключены баги ETL и подтверждено реальное падение качества на свежей разметке (подробнее — `docs/runbook.md`).

## Автопереобучение (Prefect) и канареечный выкат

Автоматический flow `src/flows/retrain.py` (Prefect 2) запускается вручную (`make retrain`) или по расписанию (`--serve`, `cron="0 3 * * *"` — каждую ночь запускает проверку дрейфа, а не безусловное переобучение):

```text
collect_fresh_data (retries=2)
  -> validate_fresh_data (min_rows >= 1000, max_missing_share <= 0.05) -> [unsafe: skipped]
  -> check_drift (Evidently)                                            -> [no_drift: skipped]
  -> retrain (train.csv + fresh_train -> canary.joblib, сегментный gate и сравнение с прод-моделью на общем fresh_test)
                                                                        -> [gain < min_gain: rejected]
  -> run_canary_stage (POST /canary 5%, контроль 5xx и латентности)     -> [ошибки > 5%: rollback & rejected]
  -> promote_and_reload (@champion + POST /reload)                      -> [promoted]
```

Каждый запуск добавляет строку JSONL в `reports/retrain_log.jsonl`. В сервисе FastAPI `POST /canary` и детерминированный роутер `pick_model(customer_id)` направляют заданную долю трафика на `@challenger`, а в Grafana добавлены панели сравнения `champion` против `canary` по медиане вероятности, `p95` задержке и `canary_traffic_share`.

Три реальных прогона `python -m src.flows.retrain`:
- `--no-drift-data --no-canary` -> `OUTCOME=skipped` (`no_drift`);
- `--min-gain 0.5 --no-canary` -> `OUTCOME=rejected` (`gain=-0.000459 < 0.5000`);
- `--min-gain 0.0 --no-canary` при пустом `reports/production_metrics.json` -> `OUTCOME=promoted` (`old_roc_auc=0.0 -> new_roc_auc=0.794735`).

## Релизы и CD (GHCR)

### Как выпускается версия

1. Убедиться, что все проверки CI на `main` зелёные.
2. Создать аннотированный SemVer-тег и отправить его в GitHub:

   ```bash
   git tag -a v1.0.0 -m "Первый релиз: сервис предсказания оттока"
   git push origin v1.0.0
   ```

3. Workflow `.github/workflows/cd.yml` на тег `v*` автоматически:
   - обучает модель и применяет quality gate (`src.evaluate`);
   - собирает образ из `docker/Dockerfile` и проверяет гейт размера (`< 500 МБ`);
   - поднимает контейнер, дожидается `/health` (`"model_loaded": true`) и проверяет `/predict`;
   - генерирует опись зависимостей SBOM (`sbom.spdx.json`) и сохраняет её как артефакт `sbom`;
   - публикует образ в `ghcr.io/p-a-r-a-d-i-s-e/mlops-izhboldin` с тегами `X.Y.Z`, `X.Y` и `sha-...`.
4. На GitHub в разделе Releases оформляются Release Notes, а для первого релиза пакет в Packages переводится в статус `Public`.

### Семантическое версионирование (`MAJOR.MINOR.PATCH`)

| Версия | Когда повышается в проекте | Пример |
|---|---|---|
| `MAJOR` (`2.0.0`) | Ломающее изменение HTTP-контракта | Удалено/переименовано поле в `Customer` или `Prediction`, изменился код ответа |
| `MINOR` (`1.1.0`) | Обратно совместимая новая возможность | В `v1.1.0` добавлен эндпоинт `GET /model/info` поверх `holder.version_details()` без поломки существующих контрактов |
| `PATCH` (`1.0.1`) | Исправление бага без изменения API | Починка обработки `null` в `total_charges`, обновление SHA-256 дайджеста базового образа |

### Откат на предыдущий образ

Если в новом релизе сервиса обнаружена регрессия в коде/API:

1. На хосте/в `docker-compose.yml` переключается тег образа на предыдущую стабильную версию:

   ```bash
   docker pull ghcr.io/p-a-r-a-d-i-s-e/mlops-izhboldin:1.0.0
   docker run -d --rm -p 8000:8000 ghcr.io/p-a-r-a-d-i-s-e/mlops-izhboldin:1.0.0
   ```

2. Сломанный тег не перезаписывается — проблема помечается в Release Notes, а исправление выходит следующим `PATCH`.

### Откат при деградации модели в проде (образ `v1.2.0`, модель `v7`)

Если в продакшене работает образ сервиса `v1.2.0` и модель `v7`, и качество предсказаний деградировало — **откатывается только модель в MLflow Model Registry (`v7` -> `v6`), образ `v1.2.0` не меняется**.

Версия сервиса (`v1.2.0`, код и HTTP-контракт) и версия модели (`v7`, веса и качество) — две независимые оси. Код не ломался, поэтому достаточно вернуть алиас `@champion` (и стадию `Production`) на версию `v6` в MLflow Registry и вызвать `POST /reload` — откат занимает секунды без пересборки и редеплоя контейнера (подробнее в `docs/model-promotion.md`). Образ откатывается только в случае, если деградацию вызвал баг в самом коде сервиса.

## Документация и архитектурные решения (ADR)

- [Карточка модели (`docs/model-card.md`)](docs/model-card.md) — назначение, данные, метрики по сегментам, **ограничения**, **риски** и регламент обслуживания.
- [ADR-001 (`docs/adr/ADR-001-registry-fallback.md`)](docs/adr/ADR-001-registry-fallback.md) — загрузка модели из MLflow Registry с фолбэком на локальный файл.
- [ADR-002 (`docs/adr/ADR-002-classification-threshold.md`)](docs/adr/ADR-002-classification-threshold.md) — выбор `logreg` и порога `0.245` по F1/PR-кривой.
- [ADR-003 (`docs/adr/ADR-003-slim-runtime-image.md`)](docs/adr/ADR-003-slim-runtime-image.md) — разделение runtime-зависимостей (165 МБ образ без ML-SDK) и `--n 4000` в CI.
- [Паспорт данных (`data/README.md`)](data/README.md), [SLO (`docs/slo.md`)](docs/slo.md), [Runbook дежурного (`docs/runbook.md`)](docs/runbook.md), [Промоут и откат модели (`docs/model-promotion.md`)](docs/model-promotion.md).

## Правила проекта

1. Абсолютные пути запрещены — пути резолвятся через `src.config.resolve()`.
2. Гиперпараметры и списки признаков вынесены в `params.yaml`.
3. Данные и веса моделей не коммитятся в Git — для них используется DVC.
4. Секреты и ключи remote хранятся только локально (`.env`, `.dvc/config.local`).
