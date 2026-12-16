# Нагрузочный эксперимент: `/predict` против `/predict/batch`

Проверка проведена на запущенном сервере `uvicorn src.service.app:app` с моделью `logreg` (`500` объектов, `examples/request.json`, предварительный прогрев + снятие счётчиков с `GET /metrics`).

| Режим | Вызовов HTTP | Общее время | Пропускная способность | p50 (на запрос) | p95 (на запрос) | p99 (на запрос) |
|---|---|---|---|---|---|---|
| `POST /predict` (1 объект) | 500 | `11.623 с` | `43.0 obj/s` | `21.66 мс` | `32.45 мс` | `40.96 мс` |
| `POST /predict/batch` (100 объектов) | 5 | `0.131 с` | `3810.4 obj/s` | `26.43 мс` | `30.82 мс` | `31.66 мс` |

![Сравнение latency и времени обработки /predict и /predict/batch](load_test_latency.png)

## Срез Prometheus `/metrics` после прогона

```text
prediction_requests_total{endpoint="predict",status="ok"} 501.0
prediction_requests_total{endpoint="predict_batch",status="ok"} 6.0
prediction_latency_seconds_count{endpoint="predict"} 501.0
prediction_latency_seconds_sum{endpoint="predict"} 9.166030258998944
prediction_latency_seconds_count{endpoint="predict_batch"} 6.0
prediction_latency_seconds_sum{endpoint="predict_batch"} 0.12124157800008106
prediction_probability_count 1101.0
model_loaded 1.0
```

## Объяснение разницы

Время одного HTTP-вызова `/predict/batch` на 100 клиентов (`p50 = 26.43 мс`, `p95 = 30.82 мс`) практически совпадает со временем одного вызова `/predict` на 1 клиента (`p50 = 21.66 мс`, `p95 = 32.45 мс`). Основная доля задержки при малых запросах приходится на фиксированные накладные расходы (HTTP-маршрутизация, парсинг JSON, валидация Pydantic, сборка `pandas.DataFrame` и вызов `Pipeline`), тогда как векторизованное преобразование матрицы `100 x 10` и линейный логит выполняются за единицы миллисекунд. В результате батчинг по 100 записей амортизирует накладные расходы и ускоряет обработку 500 клиентов в **88.6 раза** (с `11.623 с` до `0.131 с`).
