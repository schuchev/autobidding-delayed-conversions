"""Подбор и парное сравнение адаптивных правил на validation, без test."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import optuna
from optuna.samplers import TPESampler
from simulator import TRAIN_SEEDS, VALIDATION_SEEDS, make_campaign, simulate_adaptive, simulate_paced

BUDGET, TARGET_CPA, HOURS = 1000.0, 5.0, 168
DELAY = 6.0
WINDOWS = (6, 12, 24)
METHODS = ('cpa', 'cpa_pacing')
CONFIG = dict(budget=BUDGET, target_cpa=TARGET_CPA, hours=HOURS, delay=DELAY,
              windows=list(WINDOWS), seeds=list(VALIDATION_SEEDS), sampler_seed=0,
              selection='max_mean_purchases_subject_to_pooled_cpa',
              search={'k': [1.0, 8.0], 'cpa_step': [0.01, 0.10],
                      'pacing_step': [0.05, 0.50]}, startup_trials=5, schema=1)


def policy(stream, method, params, window):
    if method == 'cpa':
        return simulate_adaptive(stream, BUDGET, TARGET_CPA, params['k'],
                                 params['cpa_step'], HOURS, wait_hours=window)
    return simulate_paced(stream, BUDGET, TARGET_CPA, params['k'], params['cpa_step'],
                          params['pacing_step'], HOURS, wait_hours=window)


def summarize(runs):
    total_n = sum(r['purchases_final'] for r in runs)
    total_s = sum(r['spend'] for r in runs)
    return dict(mean_purchases=mean(r['purchases_final'] for r in runs),
                sd_purchases=stdev([r['purchases_final'] for r in runs]) if len(runs) > 1 else None,
                pooled_cpa=total_s / total_n if total_n else None,
                spend_fraction=total_s / (len(runs) * BUDGET),
                violations=sum(r['spend'] > TARGET_CPA * r['purchases_final'] + 1e-8 for r in runs),
                campaigns=len(runs),
                feasible=total_n > 0 and total_s <= TARGET_CPA * total_n + 1e-8)


def suggest(trial, method):
    params = {'k': trial.suggest_float('k', 1.0, 8.0),
              'cpa_step': trial.suggest_float('cpa_step', .01, .10)}
    if method == 'cpa_pacing':
        params['pacing_step'] = trial.suggest_float('pacing_step', .05, .50)
    return params


def objective(trial, method, seeds):
    params = suggest(trial, method)
    runs = [policy(make_campaign(seed, hours=HOURS, mean_delay=DELAY), method, params, 0)
            for seed in seeds]
    result = summarize(runs)
    for key, value in result.items():
        trial.set_user_attr(key, value)
    return result['mean_purchases'] if result['feasible'] else -(result['pooled_cpa'] - TARGET_CPA if result['pooled_cpa'] is not None else 1e9)


def export_trials(studies, directory):
    columns = ('method', 'trial', 'params', 'mean_purchases', 'sd_purchases', 'pooled_cpa',
               'spend_fraction', 'violations', 'campaigns', 'feasible', 'score')
    with (directory / 'trials.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for method, study in studies.items():
            for trial in study.trials:
                if trial.state != optuna.trial.TrialState.COMPLETE:
                    continue
                writer.writerow(dict(method=method, trial=trial.number,
                    params=json.dumps(trial.params, sort_keys=True), score=trial.value,
                    **{k: trial.user_attrs[k] for k in columns[3:-1]}))


def run(directory, seeds, n_trials, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(CONFIG, seeds=list(seeds), smoke=smoke, optuna_version=optuna.__version__)
    config_path = directory / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f'Настройки в {config_path} отличаются: выберите новую папку')
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    storage = f'sqlite:///{(directory / "optuna.sqlite3").resolve()}'
    studies, chosen = {}, {}
    for method in METHODS:
        study = optuna.create_study(study_name=method, direction='maximize', storage=storage,
                                    load_if_exists=True)
        studies[method] = study
        done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        print(f'{method}: готово {done}, цель {n_trials} попыток', flush=True)
        for _ in range(max(0, n_trials - done)):
            study = optuna.load_study(study_name=method, storage=storage,
                sampler=TPESampler(seed=len(study.trials), n_startup_trials=5))
            studies[method] = study
            study.optimize(lambda trial: objective(trial, method, seeds), n_trials=1)
            t = study.trials[-1]
            print(f"  попытка {t.number}: покупки={t.user_attrs['mean_purchases']:.1f}, "
                  f"общий CPA={t.user_attrs['pooled_cpa']}, допустимо={t.user_attrs['feasible']}", flush=True)
            export_trials(studies, directory)
        feasible = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
                    and t.user_attrs.get('feasible')]
        if feasible:
            best = max(feasible, key=lambda t: t.user_attrs['mean_purchases'])
            chosen[method] = dict(best.params)
        else:
            chosen[method] = None
            print(f'{method}: допустимых настроек не найдено', flush=True)

    records, summaries, selection = [], [], {}
    for method, params in chosen.items():
        if params is None:
            selection[method] = None
            continue
        groups = [('без задержки', 0, 0), ('задержка, без ожидания', DELAY, 0)]
        groups += [(f'задержка, ожидание {w} ч', DELAY, w) for w in WINDOWS]
        grouped = {}
        for label, delay, window in groups:
            runs = []
            for seed in seeds:
                r = policy(make_campaign(seed, hours=HOURS, mean_delay=delay), method, params, window)
                runs.append(r)
                records.append(dict(method=method, scenario=label, seed=seed, delay=delay, wait=window,
                                    purchases=r['purchases_final'], spend=r['spend']))
            grouped[window, delay] = runs
            stats = summarize(runs)
            if delay == DELAY and window:
                base = grouped[0, DELAY]
                diffs = [r['purchases_final'] - b['purchases_final'] for r, b in zip(runs, base)]
                stats['paired_difference'] = mean(diffs)
                stats['paired_sd'] = stdev(diffs) if len(diffs) > 1 else None
            else:
                stats['paired_difference'] = stats['paired_sd'] = None
            summaries.append(dict(method=method, scenario=label, wait=window, delay=delay, **stats))
            print(f"{method}, {label}: покупки={stats['mean_purchases']:.1f}, "
                  f"общий CPA={stats['pooled_cpa']}, допустимо={stats['feasible']}", flush=True)
        possible = [s for s in summaries if s['method'] == method and s['delay'] == DELAY
                    and s['wait'] in WINDOWS and s['feasible']]
        best_window = max(possible, key=lambda s: s['mean_purchases'])['wait'] if possible else None
        selection[method] = dict(params=params, chosen_wait=best_window)
    for filename, rows in (('per_campaign.csv', records), ('scenarios.csv', summaries)):
        if rows:
            with (directory / filename).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (directory / 'selected.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
    print(f'Результаты: {directory.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=10, help='общее число попыток на правило')
    parser.add_argument('--smoke', action='store_true', help='проверка одной попытки на train')
    parser.add_argument('--output-dir', type=Path, default=Path('results/paired_validation'))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials должно быть положительным')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.smoke:
        with TemporaryDirectory(prefix='paired_smoke_') as tmp:
            run(Path(tmp), TRAIN_SEEDS[:1], 1, smoke=True)
    else:
        run(args.output_dir, VALIDATION_SEEDS, args.trials)


if __name__ == '__main__':
    main()
