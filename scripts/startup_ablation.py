"""Train: отделяем поздний старт обновлений от отбора старых показов."""
import argparse
import csv
import os
from pathlib import Path
from statistics import mean
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulator import TRAIN_SEEDS, make_campaign, simulate_adaptive, linear_bid
from plot_grid_diagnostics import load_inputs

OUT = Path('results/train_grid/startup_ablation')
WINDOW = 24


def delayed_start(stream, budget, target, k, step, hours):
    """W=0, но обновления начинаются на той же границе часа, что при W=24."""
    spend, wins, trace, position = 0.0, [], [], 0
    for hour in range(hours):
        used_k = k
        while position < len(stream) and stream[position].hour == hour:
            impression = stream[position]
            position += 1
            bid = linear_bid(impression.probability, max(0.0, budget - spend), k)
            if bid > 0 and bid >= impression.competitor_bid:
                spend += bid
                wins.append((bid, hour + impression.delay if impression.purchase else None))
        now = hour + 1
        registered = sum(reg is not None and reg <= now for _, reg in wins)
        if now >= WINDOW and spend < budget and wins:
            if spend > target * registered:
                k *= 1 - step
            elif spend < target * registered:
                k *= 1 + step
        trace.append(dict(spend=spend, k_used=used_k, k_next=k))
    return dict(wins=len(wins), spend=spend,
                purchases_final=sum(reg is not None for _, reg in wins), trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaigns', type=int, help='число train-кампаний (по умолчанию как в переборе)')
    args = parser.parse_args()
    cfg, plan, saved = load_inputs()
    p = plan['methods']['cpa']['params']
    if args.campaigns is not None and not 1 <= args.campaigns <= len(TRAIN_SEEDS):
        parser.error(f'--campaigns должно быть от 1 до {len(TRAIN_SEEDS)}')
    seeds = list(TRAIN_SEEDS[:args.campaigns]) if args.campaigns is not None else cfg['seeds']
    out = OUT if args.campaigns is None else OUT.parent / f'startup_ablation_{len(seeds)}'
    names = ('Без ожидания', 'Поздний старт', 'Старые показы W=24')
    groups = {(b, name): [] for b in (1000, 2000) for name in names}
    rows = []
    for seed in seeds:
        stream = make_campaign(seed, hours=cfg['hours'], auctions_per_hour=cfg['auctions_per_hour'], mean_delay=48)
        for b in (1000, 2000):
            args = (stream, b, 3, p['k'], p['cpa_step'], cfg['hours'])
            variants = (simulate_adaptive(*args, wait_hours=0), delayed_start(*args),
                        simulate_adaptive(*args, wait_hours=WINDOW))
            for window, result in ((0, variants[0]), (WINDOW, variants[2])):
                old = saved.get((seed, b, window))
                if old is None:
                    continue
                if (int(old['purchases']) != result['purchases_final'] or int(old['wins']) != result['wins']
                        or abs(float(old['spend']) - result['spend']) > 1e-6):
                    raise ValueError(f'Прогон не совпал с train-перебором: seed={seed}, B={b}, W={window}')
            for name, result in zip(names, variants):
                groups[b, name].append(result)
                rows.append(dict(seed=seed, budget=b, method=name, purchases=result['purchases_final'],
                                 spend=result['spend'], wins=result['wins']))
        print(f'train seed={seed}: готово', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'per_campaign.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = []
    for b in (1000, 2000):
        base = groups[b, names[0]]
        for name in names:
            rs = groups[b, name]
            purchases = mean(r['purchases_final'] for r in rs)
            spend = mean(r['spend'] for r in rs)
            summary.append(dict(budget=b, method=name, campaigns=len(rs), purchases=purchases, spend=spend,
                                pooled_cpa=spend / purchases if purchases else '',
                                difference=mean(r['purchases_final'] - x['purchases_final'] for r, x in zip(rs, base)),
                                violations=sum(r['spend'] > 3 * r['purchases_final'] for r in rs)))
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    colors = ('#1768ac', '#e3a32f', '#db5a42')
    for ax, b in zip(axes, (1000, 2000)):
        for name, color in zip(names, colors):
            rs = groups[b, name]
            ax.plot(range(1, cfg['hours'] + 1), [mean(r['trace'][i]['k_used'] for r in rs)
                    for i in range(cfg['hours'])], label=name, color=color)
        ax.axvline(WINDOW, color='gray', linestyle=':', alpha=.7)
        ax.set(title=f'Бюджет {b}', xlabel='Час кампании', ylabel='Средний коэффициент k')
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=9)
    fig.suptitle(f'Поздний старт и отбор старых показов: train, {len(seeds)} камп., CPA 3, задержка 48 ч')
    fig.tight_layout(); fig.savefig(out / 'coefficients.png', dpi=180); plt.close(fig)
    for row in summary:
        print(f"B={row['budget']} {row['method']}: покупок={row['purchases']:.1f}, расход={row['spend']:.1f}, CPA={row['pooled_cpa']:.2f}, нарушений={row['violations']}/{len(seeds)}")
    print(f'Результаты: {out}')


if __name__ == '__main__':
    main()
