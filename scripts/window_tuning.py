"""Отдельно настраивает каждое окно ожидания на validation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import optuna
from optuna.samplers import TPESampler

from paired_validation import (BUDGET, TARGET_CPA, HOURS, DELAY, policy, suggest,
                               summarize)
from simulator import TRAIN_SEEDS, VALIDATION_SEEDS, make_campaign

METHODS = ('cpa', 'cpa_pacing')
WINDOWS = (0, 6, 12, 24)


def tune(output, seeds, methods, windows, trials, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    config = dict(seeds=list(seeds), methods=list(methods), windows=list(windows),
                  budget=BUDGET, target_cpa=TARGET_CPA, hours=HOURS, delay=DELAY,
                  search={'k': [1.0, 8.0], 'cpa_step': [0.01, 0.10],
                          'pacing_step': [0.05, 0.50]},
                  selection='max_mean_purchases_subject_to_pooled_cpa',
                  startup_trials=5, optuna_version=optuna.__version__, smoke=smoke)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f'Настройки в {config_path} отличаются: выберите новую папку')
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    storage = f'sqlite:///{(output / "optuna.sqlite3").resolve()}'
    selected, all_trials = {}, []
    for method in methods:
        selected[method] = {}
        for window in windows:
            name = f'{method}_w{window}'
            study = optuna.create_study(study_name=name, direction='maximize',
                                        storage=storage, load_if_exists=True)
            completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
            print(f'{name}: готово {completed}, цель {trials}', flush=True)

            def objective(trial):
                params = suggest(trial, method)
                runs = [policy(make_campaign(seed, hours=HOURS, mean_delay=DELAY),
                               method, params, window) for seed in seeds]
                stats = summarize(runs)
                for key, value in stats.items():
                    trial.set_user_attr(key, value)
                return (stats['mean_purchases'] if stats['feasible'] else
                        -(stats['pooled_cpa'] - TARGET_CPA if stats['pooled_cpa'] is not None else 1e9))

            for _ in range(max(0, trials - completed)):
                sampler = TPESampler(seed=len(study.trials), n_startup_trials=5)
                study = optuna.load_study(study_name=name, storage=storage, sampler=sampler)
                study.optimize(objective, n_trials=1)
                t = study.trials[-1]
                print(f"  попытка {t.number}: покупки={t.user_attrs['mean_purchases']:.1f}, "
                      f"CPA={t.user_attrs['pooled_cpa']}, допустимо={t.user_attrs['feasible']}", flush=True)
            complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            for t in complete:
                all_trials.append(dict(method=method, window=window, trial=t.number,
                                       params=json.dumps(t.params, sort_keys=True),
                                       mean_purchases=t.user_attrs['mean_purchases'],
                                       pooled_cpa=t.user_attrs['pooled_cpa'],
                                       feasible=t.user_attrs['feasible']))
            feasible = [t for t in complete if t.user_attrs.get('feasible')]
            if feasible:
                best = max(feasible, key=lambda t: t.user_attrs['mean_purchases'])
                selected[method][str(window)] = {'params': best.params, **best.user_attrs}
            else:
                selected[method][str(window)] = None
                print('  Допустимых настроек не найдено', flush=True)
            (output / 'selected.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n')
            with (output / 'trials.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['method', 'window', 'trial', 'params',
                    'mean_purchases', 'pooled_cpa', 'feasible'])
                writer.writeheader(); writer.writerows(all_trials)

    # Повторные прогоны нужны для попарных разниц на тех же validation-кампаниях.
    per_campaign = []
    for seed in seeds:
        stream = make_campaign(seed, hours=HOURS, mean_delay=DELAY)
        for method in methods:
            for window in windows:
                result = selected[method][str(window)]
                if result is None:
                    continue
                run = policy(stream, method, result['params'], window)
                per_campaign.append(dict(seed=seed, method=method, window=window,
                                         purchases=run['purchases_final'], spend=run['spend']))
    summary = []
    for method in methods:
        baseline = {r['seed']: r for r in per_campaign if r['method'] == method and r['window'] == 0}
        for window in windows:
            group = [r for r in per_campaign if r['method'] == method and r['window'] == window]
            if not group:
                continue
            total = sum(r['purchases'] for r in group)
            diffs = [r['purchases'] - baseline[r['seed']]['purchases'] for r in group] if baseline else []
            summary.append(dict(method=method, window=window, campaigns=len(group),
                mean_purchases=mean(r['purchases'] for r in group),
                pooled_cpa=sum(r['spend'] for r in group) / total if total else None,
                violations=sum(r['spend'] > TARGET_CPA * r['purchases'] + 1e-8 for r in group),
                paired_difference=mean(diffs) if diffs else None,
                paired_sd=stdev(diffs) if len(diffs) > 1 else None))
    for name, rows in (('per_campaign.csv', per_campaign), ('summary.csv', summary)):
        if rows:
            with (output / name).open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f'Результаты: {output.resolve()}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials', type=int, default=10, help='число попыток на каждое сочетание метода и окна')
    p.add_argument('--smoke', action='store_true', help='проверка на одной train-кампании')
    p.add_argument('--output-dir', type=Path, default=Path('results/window_validation'))
    args = p.parse_args()
    if args.trials < 1:
        p.error('--trials должно быть положительным')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        with TemporaryDirectory(prefix='window_tuning_') as tmp:
            tune(Path(tmp), TRAIN_SEEDS[:1], ('cpa',), (0, 6), 1, smoke=True)
    else:
        tune(args.output_dir, VALIDATION_SEEDS, METHODS, WINDOWS, args.trials)


if __name__ == '__main__':
    main()
