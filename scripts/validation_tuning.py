"""Подбор Optuna на validation. Итоговый test этот скрипт не использует."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import tempfile

import optuna
from optuna.samplers import TPESampler

from simulator import (TRAIN_SEEDS, VALIDATION_SEEDS, constant_bid, linear_bid,
                       make_campaign, simulate, simulate_adaptive)

BUDGET = 1000.0
TARGET_CPA = 5.0
HOURS = 168
MEAN_DELAY = 6.0
SAMPLER_SEED = 0
METHODS = ('constant', 'linear', 'adaptive_now', 'adaptive_wait')
CONFIG = dict(budget=BUDGET, target_cpa=TARGET_CPA, hours=HOURS, mean_delay=MEAN_DELAY,
              seeds=list(VALIDATION_SEEDS), sampler_seed=SAMPLER_SEED,
              search=dict(bid=[0.02, 0.15], k=[1.0, 10.0], step=[0.01, 0.15],
                          wait=[6, 12, 24]), n_startup_trials=5,
              objective='max_mean_purchases_subject_to_pooled_cpa', schema=1)


def suggest(trial, method):
    if method == 'constant':
        return {'bid': trial.suggest_float('bid', 0.02, 0.15)}
    if method == 'linear':
        return {'k': trial.suggest_float('k', 1.0, 10.0)}
    params = {'k': trial.suggest_float('k', 1.0, 10.0),
              'step': trial.suggest_float('step', 0.01, 0.15)}
    params['wait'] = 0 if method == 'adaptive_now' else trial.suggest_categorical('wait', [6, 12, 24])
    return params


def run_campaign(stream, method, params):
    if method == 'constant':
        return simulate(stream, BUDGET, constant_bid, params['bid'], HOURS)
    if method == 'linear':
        return simulate(stream, BUDGET, linear_bid, params['k'], HOURS)
    return simulate_adaptive(stream, BUDGET, TARGET_CPA, params['k'], params['step'],
                             HOURS, wait_hours=params['wait'])


def make_objective(method, seeds):
    def objective(trial):
        params = suggest(trial, method)
        purchases, spend, violations = [], 0.0, 0
        for seed in seeds:
            stream = make_campaign(seed, hours=HOURS, mean_delay=MEAN_DELAY)
            result = run_campaign(stream, method, params)
            n = result['purchases_final']
            purchases.append(n)
            spend += result['spend']
            violations += result['spend'] > TARGET_CPA * n + 1e-8
        total_purchases = sum(purchases)
        pooled_cpa = spend / total_purchases if total_purchases else None
        feasible = total_purchases > 0 and spend <= TARGET_CPA * total_purchases + 1e-8
        trial.set_user_attr('mean_purchases', mean(purchases))
        trial.set_user_attr('pooled_cpa', pooled_cpa)
        trial.set_user_attr('total_spend', spend)
        trial.set_user_attr('total_purchases', total_purchases)
        trial.set_user_attr('violations', violations)
        trial.set_user_attr('campaigns', len(seeds))
        trial.set_user_attr('feasible', feasible)
        # Любой допустимый вариант выше недопустимого. Среди допустимых
        # максимизируем покупки; недопустимые упорядочиваем по превышению CPA.
        return mean(purchases) if feasible else -(pooled_cpa - TARGET_CPA if pooled_cpa is not None else 1e9)
    return objective


def save_summaries(studies, directory):
    rows, selected = [], {}
    for method, study in studies.items():
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        for trial in completed:
            a = trial.user_attrs
            rows.append(dict(method=method, trial=trial.number, params=json.dumps(trial.params, sort_keys=True),
                             mean_purchases=a['mean_purchases'], pooled_cpa=a['pooled_cpa'],
                             violations=a['violations'], campaigns=a['campaigns'],
                             feasible=a['feasible'], score=trial.value))
        feasible = [t for t in completed if t.user_attrs.get('feasible')]
        if feasible:
            best = max(feasible, key=lambda t: t.user_attrs['mean_purchases'])
            selected[method] = dict(params=best.params, **best.user_attrs)
        else:
            selected[method] = None
    columns = ('method', 'trial', 'params', 'mean_purchases', 'pooled_cpa', 'violations', 'campaigns', 'feasible', 'score')
    with (directory / 'trials.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (directory / 'selected.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n')


def run(directory, seeds, methods, n_trials, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(CONFIG, seeds=list(seeds), smoke=smoke, optuna_version=optuna.__version__)
    config_path = directory / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f'Настройки не совпадают с {config_path}; выберите новую папку')
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    storage = f'sqlite:///{(directory / "optuna.sqlite3").resolve()}'
    studies = {}
    for method in methods:
        study = optuna.create_study(study_name=method, direction='maximize', storage=storage,
                                    load_if_exists=True, sampler=TPESampler(seed=SAMPLER_SEED))
        studies[method] = study
        done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        print(f'{method}: готово {done}, цель {n_trials} попыток', flush=True)
        # Результаты всех попыток сохраняются в SQLite сразу после их завершения.
        def report(study, trial):
            a = trial.user_attrs
            print(f"  попытка {trial.number}: покупок={a['mean_purchases']:.1f}, "
                  f"общий CPA={a['pooled_cpa']}, допустимо={a['feasible']}", flush=True)
            save_summaries(studies, directory)
        # Отдельный seed для каждой попытки обеспечивает повторяемое продолжение
        # после остановки процесса, не начиная случайный поток заново.
        for _ in range(max(0, n_trials - done)):
            sampler = TPESampler(seed=SAMPLER_SEED + len(study.trials), n_startup_trials=5)
            study = optuna.load_study(study_name=method, storage=storage, sampler=sampler)
            studies[method] = study
            study.optimize(make_objective(method, seeds), n_trials=1, callbacks=[report])
        save_summaries(studies, directory)
    print(f'Результаты: {directory.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='одна попытка на одном train-seed')
    parser.add_argument('--trials', type=int, default=10, help='общее число попыток на стратегию')
    parser.add_argument('--baselines-only', action='store_true', help='подбирать только постоянную и линейную ставки')
    parser.add_argument('--output-dir', type=Path, default=Path('results/validation'))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials должно быть положительным')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix='autobidding_smoke_') as tmp:
            run(Path(tmp), TRAIN_SEEDS[:1], ('constant',), 1, smoke=True)
    else:
        run(args.output_dir, VALIDATION_SEEDS, METHODS[:2] if args.baselines_only else METHODS, args.trials)


if __name__ == '__main__':
    main()
