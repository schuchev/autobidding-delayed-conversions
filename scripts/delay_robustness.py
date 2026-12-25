"""Train: сравнение позднего старта и окна W=24 при разных задержках."""
import argparse
import csv
import os
import tempfile
from pathlib import Path
from statistics import mean

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulator import TRAIN_SEEDS, make_campaign, simulate_adaptive
from startup_ablation import delayed_start, WINDOW
from plot_grid_diagnostics import load_inputs

DELAYS = (0, 6, 12, 24, 48)
BUDGETS = (1000, 2000)
TARGET = 3
METHODS = ('Без ожидания', 'Поздний старт', 'Старые показы W=24')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaigns', type=int, default=20, help='число train-кампаний')
    args = parser.parse_args()
    if not 1 <= args.campaigns <= len(TRAIN_SEEDS):
        parser.error(f'--campaigns должно быть от 1 до {len(TRAIN_SEEDS)}')
    cfg, plan, _ = load_inputs()
    p = plan['methods']['cpa']['params']
    out = Path(f'results/train_grid/delay_robustness_{args.campaigns}')
    groups = {(d, b, m): [] for d in DELAYS for b in BUDGETS for m in METHODS}
    rows = []
    for seed in TRAIN_SEEDS[:args.campaigns]:
        for delay in DELAYS:
            stream = make_campaign(seed, hours=cfg['hours'], auctions_per_hour=cfg['auctions_per_hour'], mean_delay=delay)
            for budget in BUDGETS:
                sim_args = (stream, budget, TARGET, p['k'], p['cpa_step'], cfg['hours'])
                variants = (simulate_adaptive(*sim_args, wait_hours=0), delayed_start(*sim_args),
                            simulate_adaptive(*sim_args, wait_hours=WINDOW))
                for method, result in zip(METHODS, variants):
                    groups[delay, budget, method].append(result)
                    rows.append(dict(seed=seed, delay=delay, budget=budget, method=method,
                                     purchases=result['purchases_final'], spend=result['spend'], wins=result['wins']))
            print(f'train seed={seed}, задержка={delay} ч: готово', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'per_campaign.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    summary = []
    for delay in DELAYS:
        for budget in BUDGETS:
            baseline = groups[delay, budget, METHODS[0]]
            late = groups[delay, budget, METHODS[1]]
            for method in METHODS:
                rs = groups[delay, budget, method]
                purchases = mean(r['purchases_final'] for r in rs)
                spend = mean(r['spend'] for r in rs)
                summary.append(dict(delay=delay, budget=budget, method=method, campaigns=len(rs),
                                    purchases=purchases, spend=spend, pooled_cpa=spend / purchases if purchases else '',
                                    violations=sum(r['spend'] > TARGET * r['purchases_final'] for r in rs),
                                    delta_vs_no_wait=mean(r['purchases_final'] - x['purchases_final'] for r, x in zip(rs, baseline)),
                                    delta_vs_late=mean(r['purchases_final'] - x['purchases_final'] for r, x in zip(rs, late)),
                                    identical_to_late=sum(r['purchases_final'] == x['purchases_final'] and r['wins'] == x['wins']
                                                          and abs(r['spend'] - x['spend']) < 1e-8 for r, x in zip(rs, late))))
    with (out / 'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0]); writer.writeheader(); writer.writerows(summary)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    colors = ('#1768ac', '#e3a32f', '#db5a42')
    for col, budget in enumerate(BUDGETS):
        for method, color, marker in zip(METHODS, colors, ('o', 's', '^')):
            selection = [r for r in summary if r['budget'] == budget and r['method'] == method]
            style = '--' if method == METHODS[2] else '-'
            axes[0, col].plot(DELAYS, [r['purchases'] for r in selection], marker=marker, linestyle=style, color=color, label=method)
            axes[1, col].plot(DELAYS, [r['pooled_cpa'] for r in selection], marker=marker, linestyle=style, color=color)
        axes[0, col].set_title(f'Бюджет {budget}')
        axes[0, col].set_ylabel('Покупки в среднем')
        axes[1, col].set(xlabel='Средняя задержка, часов', ylabel='Общий CPA', xticks=DELAYS)
        axes[1, col].axhline(TARGET, color='gray', linestyle=':', label='Целевой CPA = 3')
        for ax in axes[:, col]: ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8); axes[1, 0].legend(fontsize=8)
    fig.suptitle(f'Влияние задержки: train, {args.campaigns} кампаний, цель CPA = 3')
    fig.tight_layout(); fig.savefig(out / 'delay_comparison.png', dpi=180); plt.close(fig)
    for row in summary:
        print(f"задержка={row['delay']:2} B={row['budget']} {row['method']}: "
              f"покупок={row['purchases']:.1f}, расход={row['spend']:.1f}, CPA={row['pooled_cpa']:.2f}, "
              f"нарушений={row['violations']}/{args.campaigns}")
    print(f'Результаты: {out}')


if __name__ == '__main__':
    main()
