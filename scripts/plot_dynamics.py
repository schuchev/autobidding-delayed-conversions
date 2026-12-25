"""Графики почасовой динамики для уже проведённого сравнения по CPA."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from statistics import mean

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'autobid-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulator import TRAIN_SEEDS, TEST_SEEDS, make_campaign, simulate_adaptive

RESULTS = Path('results/fixed_windows_test')
OUTPUT = Path('results/plots')
SCENARIO = 'задержка 6 ч'
WINDOWS = (0, 6)
COLORS = {0: '#1768ac', 6: '#db5a42'}


def reproduce(plan, seeds, check_results):
    p = plan['methods']['cpa']['params']
    saved = {}
    if check_results:
        with (RESULTS / 'per_campaign.csv').open(encoding='utf-8', newline='') as f:
            saved = {(int(r['seed']), int(r['window'])): r for r in csv.DictReader(f)
                     if r['method'] == 'cpa' and r['scenario'] == SCENARIO
                     and int(r['window']) in WINDOWS}
    runs = {w: [] for w in WINDOWS}
    for seed in seeds:
        stream = make_campaign(seed, hours=plan['hours'], auctions_per_hour=plan['auctions_per_hour'],
                               mean_delay=6.0)
        for w in WINDOWS:
            r = simulate_adaptive(stream, plan['budget'], plan['target_cpa'], p['k'],
                                  p['cpa_step'], plan['hours'], wait_hours=w)
            if check_results:
                old = saved.get((seed, w))
                if old is None or int(old['purchases']) != r['purchases_final'] or abs(float(old['spend'])-r['spend']) > 1e-6:
                    raise ValueError(f'Прогон seed={seed}, W={w} не совпадает с сохранённым test')
            runs[w].append(r)
        print(f'Кампания {seed} готова', flush=True)
    return runs


def plot(runs, budget, out):
    out.mkdir(parents=True, exist_ok=True)
    n = len(runs[0]); hours = list(range(1, len(runs[0][0]['trace']) + 1))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

    fig, (ax, active_ax) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                       gridspec_kw={'height_ratios': [3, 1]})
    last_active = 1
    for w in WINDOWS:
        active_count, k_means = [], []
        for i in range(len(hours)):
            active = [r for r in runs[w] if i == 0 or r['trace'][i-1]['spend'] < budget - 1e-8]
            active_count.append(len(active))
            if active:
                last_active = max(last_active, hours[i])
            k_means.append(mean(r['trace'][i]['k_used'] for r in active) if active else float('nan'))
        ax.plot(hours, k_means, label=f'W = {w} ч', color=COLORS[w])
        active_ax.plot(hours, active_count, color=COLORS[w], label=f'W = {w} ч')
    ax.set(title='Коэффициент ставки в активных кампаниях', ylabel='Средний k в начале часа')
    ax.legend(); ax.grid(alpha=.25)
    active_ax.set(xlabel='Час кампании', ylabel='Активно\nкампаний', ylim=(0, n + 1))
    active_ax.set_xlim(1, min(len(hours), last_active + 2))
    active_ax.grid(alpha=.25)
    fig.suptitle(f'Правило CPA, задержка 6 ч, {n} кампаний', fontsize=13)
    fig.tight_layout(); fig.savefig(out / '01_stavki.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for w in WINDOWS:
        values = [mean(r['trace'][i]['spend'] / budget for r in runs[w]) * 100 for i in range(len(hours))]
        ax.plot(hours, values, label=f'W = {w} ч', color=COLORS[w])
    ax.set(title=f'Расход бюджета: правило CPA, задержка 6 ч, {n} кампаний',
           xlabel='Час кампании', ylabel='Потрачено бюджета, %', ylim=(0, 105))
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / '02_rashod.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    registered = [mean(r['trace'][i]['registered'] for r in runs[0]) for i in range(len(hours))]
    eventual = [mean(r['trace'][i]['eventual_purchases'] for r in runs[0]) for i in range(len(hours))]
    ax.plot(hours, registered, label='Уже зарегистрированы', color=COLORS[0])
    ax.plot(hours, eventual, label='Все покупки от прошедших показов (итог)', color=COLORS[6])
    ax.fill_between(hours, registered, eventual, color='#e5c4ba', alpha=.45,
                    label='Ещё не зарегистрированы')
    ax.set(title=f'Информация о покупках: W = 0, задержка 6 ч, {n} кампаний',
           xlabel='Час кампании', ylabel='Покупок в среднем')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / '03_pokupki.png', dpi=180); plt.close(fig)
    print(f'Графики сохранены: {out.resolve()}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', help='проверка на одной train-кампании')
    args = p.parse_args()
    if not (RESULTS / 'plan.json').exists():
        p.error('сначала выполните fixed_windows_test.py — нужен сохранённый план сравнения')
    plan = json.loads((RESULTS / 'plan.json').read_text(encoding='utf-8'))
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix='plots_smoke_') as tmp:
            plot(reproduce(plan, TRAIN_SEEDS[:1], False), plan['budget'], Path(tmp))
    else:
        runs = reproduce(plan, TEST_SEEDS, True)
        plot(runs, plan['budget'], OUTPUT)


if __name__ == '__main__':
    main()
