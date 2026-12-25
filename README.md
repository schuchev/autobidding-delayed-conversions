# Автобиддинг при запаздывающих покупках

Исследуем, как задержка регистрации покупок влияет на управление ставками и помогает ли использовать для обновления только более старые показы. Эксперименты проводятся в синтетическом аукционе первой цены с бюджетом и целевым CPA.

## Структура

- `scripts/` — симулятор, подбор параметров и эксперименты.
- `tests/` — проверки симулятора.
- `notebooks/` — предварительный анализ среды и результатов.
- `results/` — параметры validation, таблицы и графики экспериментов.
- `docs/` — proposal и презентация.
- `materials/` — локальные материалы курса; в репозиторий не добавляются.

Одна кампания соответствует одному seed: train — `0–59`, validation — `1000–1019`, test — `2000–2039`. На validation подбираются параметры ставок; итоговые эксперименты используют сохранённый план `results/experiment_plan.json`. Дополнительные сценарии в `results/train_grid/` исследовательские, не независимая оценка на test.

## Установка и проверка

Все команды запускаются из корня проекта.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

## Воспроизведение результатов

Готовые таблицы и графики уже находятся в `results/`. Для повторного расчёта основных тестовых результатов с сохранёнными параметрами:

```bash
.venv/bin/python scripts/test_experiment.py --run --output-dir results/reproduced_test
.venv/bin/python scripts/fixed_windows_test.py --output-dir results/reproduced_fixed_windows
```

Первая команда повторяет основные сценарии; вторая сравнивает окна `W = 0, 6, 12, 24` при одинаковых параметрах ставок. Скрипты не перезаписывают существующие папки результатов: для повторного запуска укажите новое имя в `--output-dir`. Эти же test-кампании уже просматривались, поэтому повторный запуск не является новой независимой оценкой.

Дополнительные эксперименты на train:

```bash
.venv/bin/python scripts/explore_grid.py --campaigns 3
.venv/bin/python scripts/plot_grid_diagnostics.py
.venv/bin/python scripts/startup_ablation.py --campaigns 20
.venv/bin/python scripts/delay_robustness.py --campaigns 20
```

Последние две команды заново записывают соответствующие таблицы и графики в `results/train_grid/`. Перебор `explore_grid.py` продолжает сохранённый запуск и может занимать много времени.

## Подбор параметров

Подбор использует Optuna и validation-кампании; сохранённые результаты находятся в `results/validation/`, `results/paired_validation/` и `results/window_validation/`.

```bash
.venv/bin/python scripts/validation_tuning.py --baselines-only --trials 10
.venv/bin/python scripts/paired_validation.py --trials 10
.venv/bin/python scripts/window_tuning.py --trials 10
.venv/bin/python scripts/prepare_experiment_plan.py
```

Подбор может продолжить существующую Optuna-базу и изменить результаты. Создание плана не перезаписывает существующий `results/experiment_plan.json`; его контрольные суммы связывают план с параметрами validation.
