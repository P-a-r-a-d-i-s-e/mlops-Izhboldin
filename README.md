# Churn MLOps

Сервис и воспроизводимый ML-пайплайн для предсказания оттока клиентов телеком-оператора (бинарная классификация).

## Задача

По характеристикам клиента (срок обслуживания, тариф, сумма начислений, тип контракта, способ оплаты, обращения в поддержку и др.) предсказать вероятность его ухода (`churn`) и обеспечить полный MLOps-цикл: воспроизводимую подготовку данных, сравнение моделей через конфиг, тестирование, CI/CD, инференс-сервис и мониторинг.

## Что уже реализовано

- Генерация синтетического датасета (`src/data/generate.py`) с фиксированным `seed` и поддержкой режима дрейфа.
- Воспроизводимая подготовка данных (`src/data/prepare.py`): осмысленное заполнение пропусков `total_charges` и стратифицированное разбиение `train / val / test`.
- Единый `Pipeline` (`src/features.py`, `src/train.py`): `ColumnTransformer` для числовых, категориальных и бинарных признаков вместе с моделью.
- Управление признаками и выбором модели (`logreg`, `random_forest`, `gradient_boosting`) через `params.yaml`.
- Сравнение моделей и анализ метрик (`reports/train_metrics.json`, `reports/EXPERIMENTS.md`).
- Защита репозитория: `.gitignore` для данных/моделей/секретов, `.env.example`, `pre-commit` (`ruff`, проверка YAML и больших файлов).

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

Проверка окружения и запуск пайплайна:

```bash
python -m src.smoke_check
python -m src.data.generate
python -m src.data.prepare
python -m src.train
```

Проверки качества кода и тесты:

```bash
ruff check src tests
pytest
```

## Правила проекта

1. Абсолютные пути запрещены — пути резолвятся через `src.config.resolve()`.
2. Гиперпараметры и списки признаков вынесены в `params.yaml`.
3. Данные и веса моделей не коммитятся в Git.
4. Секреты хранятся только в переменных окружения (`.env` в `.gitignore`).
