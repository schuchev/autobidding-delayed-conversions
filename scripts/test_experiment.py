"""Заранее заданная итоговая оценка. Test запускается только с --run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from simulator import (TRAIN_SEEDS, TEST_SEEDS, constant_bid, linear_bid, make_campaign,
                       simulate, simulate_adaptive, simulate_paced)

PLAN_PATH = Path('results/experiment_plan.json')


def run_adaptive(stream, plan, method, params, wait):
    if method == 'cpa':
        return simulate_adaptive(stream, plan['budget'], plan['target_cpa'],
            params['k'], params['cpa_step'], plan['hours'], wait_hours=wait)
    if method == 'cpa_pacing':
        return simulate_paced(stream, plan['budget'], plan['target_cpa'],
            params['k'], params['cpa_step'], params['pacing_step'],
            plan['hours'], wait_hours=wait)
    raise ValueError(f'Неизвестный метод: {method}')


def run(plan, seeds, output):
    if output.exists():
        raise FileExistsError(f'{output} уже существует; используйте новую папку или сохранённые результаты')
    rows = []
    for seed in seeds:
        for scenario in plan['scenarios']:
            stream = make_campaign(seed, hours=plan['hours'], auctions_per_hour=plan['auctions_per_hour'],
                mean_delay=scenario['mean_delay'],
                conversion_multiplier_after_midpoint=scenario['shift_multiplier'])
            for name, params in plan['baselines'].items():
                bid_fn = constant_bid if name == 'constant' else linear_bid
                parameter = params['bid'] if name == 'constant' else params['k']
                result = simulate(stream, plan['budget'], bid_fn, parameter, plan['hours'])
                rows.append(dict(seed=seed, method=name, scenario=scenario['name'],
                    delay=scenario['mean_delay'], shift_multiplier=scenario['shift_multiplier'], wait=0,
                    purchases=result['purchases_final'], spend=result['spend']))
            for method, info in plan['methods'].items():
                if info is None or info['chosen_wait'] is None:
                    continue
                params = info['params']
                for wait in (0, info['chosen_wait']):
                    result = run_adaptive(stream, plan, method, params, wait)
                    rows.append(dict(seed=seed, method=method, scenario=scenario['name'],
                        delay=scenario['mean_delay'], shift_multiplier=scenario['shift_multiplier'], wait=wait,
                        purchases=result['purchases_final'], spend=result['spend']))
            for method, windows in plan.get('tuned_windows', {}).items():
                for window, params in windows.items():
                    wait = int(window)
                    result = run_adaptive(stream, plan, method, params, wait)
                    rows.append(dict(seed=seed, method=method + '_tuned', scenario=scenario['name'],
                        delay=scenario['mean_delay'], shift_multiplier=scenario['shift_multiplier'], wait=wait,
                        purchases=result['purchases_final'], spend=result['spend']))
        print(f'Обработана кампания seed={seed}', flush=True)
    if not rows:
        raise ValueError('Нет выбранных параметров или окон; сравнение не проведено')

    summary = []
    all_methods = {name: None for name in plan['baselines']}
    all_methods.update(plan['methods'])
    all_methods.update({name + '_tuned': windows for name, windows in plan.get('tuned_windows', {}).items()})
    for method, info in all_methods.items():
        if method in plan['baselines']:
            windows = (0,)
        elif method.endswith('_tuned'):
            windows = tuple(sorted(int(w) for w in info))
        elif info is None or info['chosen_wait'] is None:
            continue
        else:
            windows = (0, info['chosen_wait'])
        for scenario in plan['scenarios']:
            subset = [r for r in rows if r['method'] == method and r['scenario'] == scenario['name']]
            base = {r['seed']: r for r in subset if r['wait'] == 0}
            for wait in windows:
                group = [r for r in subset if r['wait'] == wait]
                purchases = [r['purchases'] for r in group]
                spend, total = sum(r['spend'] for r in group), sum(purchases)
                differences = [r['purchases'] - base[r['seed']]['purchases'] for r in group]
                summary.append(dict(method=method, scenario=scenario['name'], wait=wait,
                    campaigns=len(group), mean_purchases=mean(purchases),
                    sd_purchases=stdev(purchases) if len(group) > 1 else None,
                    pooled_cpa=spend / total if total else None, spend_fraction=spend / (len(group) * plan['budget']),
                    violations=sum(r['spend'] > plan['target_cpa'] * r['purchases'] + 1e-8 for r in group),
                    paired_difference=mean(differences) if wait else None,
                    paired_sd=stdev(differences) if wait and len(differences) > 1 else None))
    output.mkdir(parents=True)
    for filename, values in (('per_campaign.csv', rows), ('summary.csv', summary)):
        with (output / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (output / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    print(f'Результаты сохранены: {output.resolve()}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true', help='запустить test по experiment_plan.json')
    mode.add_argument('--smoke', action='store_true', help='проверить программу только на train')
    p.add_argument('--output-dir', type=Path, default=Path('results/test_final'))
    args = p.parse_args()
    if not PLAN_PATH.exists():
        p.error('сначала выполните python3 prepare_experiment_plan.py')
    plan = json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    for filename, expected in plan['validation_sha256'].items():
        source = Path(filename)
        if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            p.error(f'{filename} отсутствует или изменён после создания плана; проверьте настройки')
    if args.smoke:
        with TemporaryDirectory(prefix='test_script_smoke_') as tmp:
            run(plan, TRAIN_SEEDS[:1], Path(tmp) / 'smoke')
    else:
        run(plan, TEST_SEEDS, args.output_dir)


if __name__ == '__main__':
    main()
