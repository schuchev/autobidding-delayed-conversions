"""Поисковый перебор условий на train; test этот скрипт не использует."""
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'autobid-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from simulator import TRAIN_SEEDS, make_campaign, simulate_adaptive, simulate_paced

PLAN = Path('results/experiment_plan.json')
OUTPUT = Path('results/train_grid')
FIELDS = ('seed', 'delay', 'budget', 'target_cpa', 'method', 'window', 'purchases', 'spend', 'wins')


def policy(stream, method, params, budget, target, hours, window):
    if method == 'cpa':
        return simulate_adaptive(stream, budget, target, params['k'], params['cpa_step'], hours,
                                 wait_hours=window)
    if method == 'cpa_pacing':
        return simulate_paced(stream, budget, target, params['k'], params['cpa_step'],
                              params['pacing_step'], hours, wait_hours=window)
    raise ValueError(f'Неизвестный метод: {method}')


def load_existing(path):
    if not path.exists():
        return {}
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f'Неизвестный формат {path}')
        result = {}
        for row in reader:
            key = (int(row['seed']), float(row['delay']), float(row['budget']),
                   float(row['target_cpa']), row['method'], int(row['window']))
            if key in result:
                raise ValueError(f'Повторяющийся результат: {key}')
            result[key] = row
        return result


def write_summary(rows, output):
    groups = defaultdict(list)
    for r in rows.values():
        key = (float(r['delay']), float(r['budget']), float(r['target_cpa']), r['method'], int(r['window']))
        groups[key].append(r)
    summary = []
    for (delay, budget, target, method, window), group in sorted(groups.items()):
        zero = {int(r['seed']): r for r in groups.get((delay, budget, target, method, 0), [])}
        if any(int(r['seed']) not in zero for r in group):
            continue
        purchases = [int(r['purchases']) for r in group]
        spends = [float(r['spend']) for r in group]
        diffs = [int(r['purchases']) - int(zero[int(r['seed'])]['purchases']) for r in group]
        total_n = sum(purchases)
        summary.append(dict(delay=delay, budget=budget, target_cpa=target, method=method,
            window=window, campaigns=len(group), mean_purchases=mean(purchases),
            sd_purchases=stdev(purchases) if len(group) > 1 else None,
            mean_wins=mean(int(r['wins']) for r in group),
            pooled_cpa=sum(spends) / total_n if total_n else None,
            budget_fraction=mean(spends) / budget,
            violations=sum(s > target*n + 1e-8 for s, n in zip(spends, purchases)),
            paired_difference=mean(diffs), paired_sd=stdev(diffs) if len(diffs) > 1 else None))
    if summary:
        with (output / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    return summary


def make_graphs(summary, config, output):
    out = output / 'plots'; out.mkdir(exist_ok=True)
    for method in config['methods']:
        for delay in config['delays']:
            fig, axes = plt.subplots(1, len(config['windows'])-1, figsize=(15, 5), squeeze=False,
                                     sharex=True, sharey=True)
            windows = [w for w in config['windows'] if w != 0]
            relevant = [r for r in summary if r['method']==method and r['delay']==delay and r['window'] in windows]
            maxabs = max((abs(r['paired_difference']) for r in relevant), default=1) or 1
            for ax, window in zip(axes[0], windows):
                mat = np.full((len(config['budgets']), len(config['targets'])), np.nan)
                lookup = {(r['budget'],r['target_cpa']):r for r in relevant if r['window']==window}
                for i, budget in enumerate(config['budgets']):
                    for j, target in enumerate(config['targets']):
                        r = lookup.get((float(budget),float(target)))
                        if r:
                            mat[i,j] = r['paired_difference']
                im = ax.imshow(mat, cmap='RdBu', vmin=-maxabs, vmax=maxabs, aspect='auto')
                for (i,j), val in np.ndenumerate(mat):
                    if not math.isnan(val):
                        r = lookup[(float(config['budgets'][i]),float(config['targets'][j]))]
                        marker = '*' if r['pooled_cpa'] is None or r['pooled_cpa'] > r['target_cpa'] else ''
                        color = 'white' if abs(val) > maxabs * .55 else 'black'
                        ax.text(j,i,f'{val:+.1f}{marker}',ha='center',va='center',fontsize=10,color=color)
                ax.set(title=f'W = {window} ч', xlabel='Целевой CPA', xticks=range(len(config['targets'])),
                       xticklabels=config['targets'], yticks=range(len(config['budgets'])),
                       yticklabels=config['budgets'])
                ax.set_ylabel('Бюджет')
            fig.suptitle(f'{method}: ожидание минус W=0, задержка {delay} ч, train', fontsize=13)
            fig.subplots_adjust(bottom=.22)
            fig.colorbar(im, ax=list(axes[0]), label='Разница покупок', shrink=.80)
            fig.text(.10,.035,'* Общий CPA варианта с ожиданием выше целевого. Обе стратегии проверяются в таблице summary.csv.',fontsize=9)
            fig.savefig(out / f'{method}_delay_{delay}.png', dpi=160, bbox_inches='tight'); plt.close(fig)


def run(output, config, plan):
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists():
        old = json.loads(config_path.read_text())
        old_seeds = old.pop('seeds')
        other = {key: value for key, value in config.items() if key != 'seeds'}
        if old != other or config['seeds'][:len(old_seeds)] != old_seeds:
            raise SystemExit('Конфигурация изменилась: используйте новую папку через --output-dir.')
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    raw = output / 'per_campaign.csv'
    rows = load_existing(raw)
    total = (len(config['seeds'])*len(config['delays'])*len(config['budgets'])*
             len(config['targets'])*len(config['methods'])*len(config['windows']))
    done = len(rows)
    if done > total:
        raise ValueError('В файле слишком много записей для этой конфигурации')
    print(f'Готово {done} из {total} прогонов; выборка: train', flush=True)
    with raw.open('a', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0: writer.writeheader(); f.flush()
        for seed in config['seeds']:
            for delay in config['delays']:
                keys = [(seed,float(delay),float(b),float(c),method,w)
                        for b in config['budgets'] for c in config['targets']
                        for method in config['methods'] for w in config['windows']]
                if all(key in rows for key in keys):
                    continue
                stream = make_campaign(seed, hours=config['hours'],
                    auctions_per_hour=config['auctions_per_hour'], mean_delay=delay)
                for key in keys:
                    if key in rows:
                        continue
                    _, _, budget, target, method, window = key
                    params = plan['methods'][method]['params']
                    result = policy(stream, method, params, budget, target, config['hours'], window)
                    row=dict(seed=seed, delay=delay, budget=budget, target_cpa=target,
                             method=method, window=window, purchases=result['purchases_final'],
                             spend=result['spend'], wins=result['wins'])
                    writer.writerow(row); f.flush(); rows[key]=row; done+=1
                print(f'seed={seed}, задержка={delay} ч: готово {done}/{total}', flush=True)
    summary=write_summary(rows, output)
    make_graphs(summary, config, output)
    print(f'Готово: {output.resolve()}', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaigns', type=int, default=3, help='число train-кампаний (по умолчанию 3)')
    p.add_argument('--output-dir', type=Path, default=OUTPUT)
    p.add_argument('--smoke', action='store_true', help='короткая проверка на одном условии и train-seed')
    args=p.parse_args()
    if not 1 <= args.campaigns <= len(TRAIN_SEEDS):
        p.error(f'--campaigns должно быть от 1 до {len(TRAIN_SEEDS)}')
    if not PLAN.exists():
        p.error('сначала создайте results/experiment_plan.json')
    plan_data=PLAN.read_bytes(); plan=json.loads(plan_data)
    config=dict(seeds=list(TRAIN_SEEDS[:1] if args.smoke else TRAIN_SEEDS[:args.campaigns]),
        budgets=[1000] if args.smoke else [500,1000,2000,3000],
        targets=[5] if args.smoke else [2,3,4,5],
        delays=[6] if args.smoke else [0,6,12,24,48],
        windows=[0,6,12,24], methods=['cpa','cpa_pacing'],
        hours=plan['hours'], auctions_per_hour=plan['auctions_per_hour'],
        params={m:plan['methods'][m]['params'] for m in ('cpa','cpa_pacing')},
        plan_sha256=hashlib.sha256(plan_data).hexdigest(),
        simulator_sha256=hashlib.sha256(Path(__file__).with_name('simulator.py').read_bytes()).hexdigest())
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix='grid_smoke_') as tmp: run(Path(tmp),config,plan)
    else:
        run(args.output_dir,config,plan)


if __name__ == '__main__':
    main()
