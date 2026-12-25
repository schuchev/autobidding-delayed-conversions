"""Графики влияния ожидания для двух уже запущенных сценариев."""
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'autobid-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path, scenario=None):
    with path.open(encoding='utf-8', newline='') as f:
        raw = list(csv.DictReader(f))
    if scenario:
        raw = [r for r in raw if r['method'] == 'cpa' and r['scenario'] == scenario]
    result = {}
    for r in raw:
        seed = int(r['seed']); window = int(r.get('window', r.get('wait', 0)))
        if window not in (0, 24):
            continue
        key = (seed, window)
        if key in result:
            raise ValueError(f'Повторяющаяся кампания: {key}')
        result[key] = dict(purchases=int(r['purchases']), spend=float(r['spend']))
    seeds = sorted({seed for seed, _ in result})
    if not seeds or any((seed, w) not in result for seed in seeds for w in (0, 24)):
        raise ValueError(f'Неполные пары W=0 и W=24 в {path}')
    return result, seeds


def calculate(rows, seeds, budget, target):
    groups = {w: [rows[seed, w] for seed in seeds] for w in (0, 24)}
    diffs = [rows[seed, 24]['purchases'] - rows[seed, 0]['purchases'] for seed in seeds]
    result = {}
    for w, group in groups.items():
        purchases = sum(r['purchases'] for r in group)
        result[w] = dict(purchases=mean(r['purchases'] for r in group),
                         budget_percent=100 * mean(r['spend'] for r in group) / budget,
                         cpa=sum(r['spend'] for r in group) / purchases if purchases else None,
                         violations=sum(r['spend'] > target * r['purchases'] + 1e-8 for r in group))
    result['difference'] = mean(diffs)
    result['difference_sd'] = stdev(diffs) if len(diffs) > 1 else None
    return result


def draw(stats, output):
    labels = ['Базовый сценарий\nB=1000, CPA=5', 'Дополнительный сценарий\nB=2000, CPA=3']
    colors = ['#1768ac', '#db5a42']
    x = np.arange(2); width = .30
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [('purchases', 'Покупок в среднем'), ('budget_percent', 'Потрачено бюджета, %'), ('cpa', 'Общий CPA')]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for idx, w in enumerate((0, 24)):
            vals = [s[w][metric] for s in stats]
            if any(v is None for v in vals):
                raise ValueError('CPA не определён: нет покупок')
            bars = ax.bar(x + (idx-.5)*width, vals, width, label=f'W = {w} ч', color=colors[idx])
            ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=9)
        if metric == 'cpa':
            ax.plot(x, [5, 3], 'k_', markersize=22, label='Целевой CPA')
        ax.set_xticks(x, labels, fontsize=9); ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.12)
    axes[0].legend(loc='upper right', fontsize=9)
    axes[2].legend(loc='upper right', fontsize=9)
    fig.suptitle('Ожидание в двух сценариях: правило CPA, средняя задержка 24 ч', fontsize=14)
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'scenarios_comparison.png', dpi=180); plt.close(fig)


def main():
    base_dir=Path('results/fixed_windows_test'); extra_dir=Path('results/exploratory_test')
    for path in (base_dir/'per_campaign.csv', base_dir/'plan.json', extra_dir/'per_campaign.csv', extra_dir/'summary.json'):
        if not path.exists():
            raise SystemExit(f'Нет {path}. Сначала выполните соответствующий эксперимент.')
    base_plan=json.loads((base_dir/'plan.json').read_text())
    extra=json.loads((extra_dir/'summary.json').read_text())['scenario']
    param=base_plan['methods']['cpa']['params']
    if abs(param['k']-extra['initial_k']) > 1e-12 or abs(param['cpa_step']-extra['step']) > 1e-12:
        raise SystemExit('Параметры контроллера различаются; сравнение нужно пересмотреть.')
    base,seeds_a=read_rows(base_dir/'per_campaign.csv', 'задержка 24 ч')
    candidate,seeds_b=read_rows(extra_dir/'per_campaign.csv')
    stats=[calculate(base,seeds_a,base_plan['budget'],base_plan['target_cpa']),
           calculate(candidate,seeds_b,extra['budget'],extra['target_cpa'])]
    for label, s, seeds in zip(('Базовый', 'Дополнительный'), stats, (seeds_a,seeds_b)):
        print(f"{label}, {len(seeds)} кампаний: средняя парная разница {s['difference']:+.1f}, SD {s['difference_sd']:.1f}")
        for w in (0,24):
            print(f"  W={w}: покупки {s[w]['purchases']:.1f}, CPA {s[w]['cpa']:.2f}, "
                  f"расход {s[w]['budget_percent']:.1f}%, нарушений {s[w]['violations']}/{len(seeds)}")
    output=Path('results/plots'); draw(stats, output)
    print(f'График: {output / "scenarios_comparison.png"}')
    print('Сценарии отличаются бюджетом, целью CPA и seed; отдельную причину разницы по ним установить нельзя.')


if __name__ == '__main__':
    main()
