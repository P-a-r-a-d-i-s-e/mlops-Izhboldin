# Runbook дежурного (Churn Prediction Service)

Общий порядок первичной диагностики при любом инциденте:
1. Открыть `http://localhost:9090/targets` — убедиться, что цель `churn-api` в состоянии `UP`.
2. Открыть `http://localhost:9090/alerts` и дашборд Grafana `http://localhost:3000`.
3. Посмотреть свежие логи сервиса: `docker compose -f docker/docker-compose.yml logs --tail=100 api` (по сквозному `X-Request-ID`).

---

## 0. `ServiceDown` (`severity: critical`)

**Условие:** `up{job="churn-api"} == 0` дольше `30s`.
**Риск:** контейнер `api` остановлен, упал или недоступен по сети для Prometheus — сервис полностью не принимает запросы.

### Как проверить
```bash
docker compose -f docker/docker-compose.yml ps
docker compose -f docker/docker-compose.yml logs --tail=100 api
curl -s http://localhost:8000/health
```

### Что сделать
1. Проверить причину падения в логах (OOM-kill, синтаксическая ошибка, занятый порт `8000`).
2. Поднять или перезапустить контейнер:
   ```bash
   docker compose -f docker/docker-compose.yml up -d api
   ```
3. Убедиться на `http://localhost:9090/targets`, что `churn-api` вернулся в `UP`.

### Кого звать
Если контейнер падает повторно (CrashLoop / OOM) — DevOps/SRE или автора последнего коммита.

---

## 1. `ModelNotLoaded` (`severity: critical`)

**Условие:** `model_loaded == 0` дольше `1m`.
**Риск:** процесс `api` запущен, но модель не загружена; все запросы к `/ready`, `/predict`, `/predict/batch`, `/explain` возвращают `503`.

### Как проверить
```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
docker compose -f docker/docker-compose.yml logs --tail=50 api
ls -lh models/model.joblib
```

### Что сделать
1. Проверить доступность MLflow Registry (`http://localhost:5000`) и контейнеров `mlflow` / `postgres` / `minio`:
   ```bash
   docker compose -f docker/docker-compose.yml ps
   ```
2. Убедиться, что файл фолбэка `models/model.joblib` существует на хосте и смонтирован в `/app/models/model.joblib`. При отсутствии локального файла восстановить его (`dvc pull` или `make train`).
3. После восстановления источника вызвать перезагрузку без рестарта контейнера:
   ```bash
   curl -s -X POST http://localhost:8000/reload
   curl -s http://localhost:8000/health
   ```
4. Убедиться, что `"model_loaded": true` и метрика `model_loaded` вернулась в `1`.

### Кого звать
Если `models/model.joblib` отсутствует и `MLflow` не отвечает после `docker compose restart mlflow` — эскалировать владельцу ML-пайплайна / платформенному инженеру.

---

## 2. `HighLatencyP95` (`severity: warning`)

**Условие:** `histogram_quantile(0.95, sum(rate(prediction_latency_seconds_bucket[5m])) by (le)) > 0.5` дольше `5m`.
**Риск:** хвост времени ответа превысил 500 мс (выше комфортного порога диалога в колл-центре).

### Как проверить
1. Посмотреть `docker stats --no-stream` (не упёрся ли контейнер `api` в лимит `1.0 CPU` / `384M` RAM и нет ли активного троттлинга или swap).
2. На дашборде Grafana `RPS по эндпоинтам` и `Latency p50 / p95 / p99` определить, какой эндпоинт тормозит (`/predict` vs `/predict/batch` vs `/explain`).
3. Проверить логи `api` на крупные батчи (до 1000 строк) или частые вызовы `/reload`:
   ```bash
   docker compose -f docker/docker-compose.yml logs --tail=100 api | grep duration_ms
   ```

### Что сделать
1. Если нагрузка вызвана тяжёлой моделью (`random_forest` / `gradient_boosting`) после недавнего промоута — сравнить latency с baseline (`logreg`) и при необходимости откатить алиас `@champion` на предыдущую версию в MLflow + `POST /reload`.
2. Если клиент шлёт тысячи одиночных `POST /predict` — перевести клиента на батчевый `POST /predict/batch` (сотни объектов за один вызов вместо поштучных HTTP-запросов).
3. Если контейнер упёрся в CPU — временно поднять лимит CPU/памяти для `api` в `docker/docker-compose.yml`.

### Кого звать
При деградации сразу после промоута модели — ML-инженера; при нехватке ресурсов хоста — DevOps/SRE.

---

## 3. `HighErrorRate` (`severity: critical`)

**Условие:** доля запросов `prediction_requests_total{status="error"}` за 5 минут превысила `5 %` и держится `5m`.
**Риск:** существенная часть клиентов не получает прогнозы (ответы `503`/`500`).

### Как проверить
```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/model/info
docker compose -f docker/docker-compose.yml logs --tail=100 api | grep -E "ERROR|status=50[03]"
```

### Что сделать
1. Если причина — `503` (модель потеряна или битая) — перейти к сценарию `ModelNotLoaded`.
2. Если `500` начались после выката новой модели (`signature` / схема признаков / ошибка в `explain`) — немедленно откатить `@champion` в MLflow Registry на предыдущую версию и выполнить `POST /reload`.
3. Если `500` вызваны регрессией кода после нового тега образа — откатить тег образа Docker на предыдущую стабильную версию (`v1.0.0` / `v1.1.0`).

### Кого звать
Ответственного за последний релиз сервиса или промоут модели (в зависимости от оси изменения — код или модель).

---

## 4. `ErrorBudgetBurningFast` (`severity: warning`)

**Условие:** за последний час доля запросов медленнее `300 мс` превысила `14 %` (`0.01 * 14`) в течение `15m`.
**Риск:** при таком темпе месячный бюджет ошибок SLO (`1 %`) сгорит за ~2 дня.

### Как проверить
1. Открыть панели `Остаток бюджета ошибок SLO` и `Latency p50 / p95 / p99` в Grafana.
2. Снять метрики по эндпоинтам:
   ```promql
   histogram_quantile(0.95, sum by (endpoint, le) (rate(prediction_latency_seconds_bucket[15m])))
   ```
3. Проверить события последних деплоев/промоутов модели и трафик (всплеск RPS или размера батчей).

### Что сделать
1. Выполнить шаги диагностики из `HighLatencyP95` (определить причину роста latency: новая модель, большой батч, нехватка CPU).
2. Если остаток бюджета ошибок по SLO опустился до `0 %` — объявить **заморозку релизов (release freeze)** на новые фичи до стабилизации `p95 < 300 мс` и проведения короткого разбора инцидента (postmortem).

### Кого звать
Техлида / владельца сервиса (для решения о заморозке релизов) и ML-инженера, если замедление вызвано новой версией модели.

---

## 5. Обнаружен дрейф (`PredictionDistributionShift` / `dataset_drift == true`)

**Условие:** сдвиг медианы `prediction_probability > 0.25` в Prometheus (`for: 10m`) или `dataset_drift == true` в `reports/drift.json`.
**Риск:** входной поток клиентов отличается от обучающей выборки (`train.csv`), качество предсказаний может деградировать без роста технических ошибок `5xx`.

### Как проверить, что это не ложная тревога
1. Сравнить с контрольной проверкой (`train.csv` против `val.csv`) — убедиться, что сам пайплайн предобработки не сломался и не изменился порядок колонок/типы.
2. Запустить детальный отчёт Evidently и посмотреть `reports/drift.html`:
   ```bash
   python -m src.monitoring.drift --current data/raw/fresh.csv
   ```
3. Проверить три критерия вместе:
   - статистически дрейфуют **значимые для модели признаки** (`monthly_charges`, `tenure_months`, `num_support_calls`, `contract_type`, `internet_service`), а не шумный признак или артефакт огромной выборки;
   - нет технического сбоя в источнике данных (упавший ETL, подмена `null` на `0`, сбой кодировки категорий);
   - сдвинулась ли онлайн-медиана `prediction_probability` в Grafana и упал ли `ROC-AUC` / `PR-AUC` на доступной отложенной разметке или по сегментам (`reports/SEGMENTS.md`).

### Какие данные собрать перед переобучением
1. Накопить свежий срез минимум в **1000–5000 записей** с уже пришедшим фактическим таргетом `churn` (дождаться окна оттока, чтобы метки были достоверными).
2. Проверить свежую выборку валидатором схемы и пропусков (`src/data/validate.py`) и прогнать срезный анализ качества по `contract_type`, `internet_service`, `tenure_bucket`.

### При каких условиях переобучать
Переобучение запускается только при одновременном выполнении условий:
1. Технические баги ETL исключены;
2. Дрейфуют важные признаки и/или медиана `prediction_probability` устойчиво сместилась;
3. На свежей размеченной выборке `ROC-AUC` опустился ниже порога (например `< 0.78` или ниже `min_roc_auc_segment = 0.70` в ключевом сегменте), а новая модель уверенно побила `@champion` на свежей валидации с учётом `min_delta`.

### Кто принимает решение
- **Окно регулярного авто-переобучения (по регламенту):** автоматический пайплайн запускает обучение и промоут в MLflow Registry только при прохождении всех quality gates (общий `ROC-AUC`, сегментный gate, прирост `>= min_delta`).
- **При внеочередном сдвиге / подозрении на сбой данных или concept drift:** решение принимают совместно **ML-инженер и владелец продукта** после разбора `reports/drift.html`.
