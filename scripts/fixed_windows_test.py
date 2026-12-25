"""Дополнительное сравнение всех окон при одинаковых параметрах на test."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from simulator import TEST_SEEDS, make_campaign
from test_experiment import run_adaptive

PLAN = Path('results/experiment_plan.json')
OUT = Path('results/fixed_windows_test')
WINDOWS = (0, 6, 12, 24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f'{args.output_dir} уже существует; данные не перезаписаны')
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    rows = []
    for seed in TEST_SEEDS:
        for scenario in plan['scenarios']:
            stream = make_campaign(seed, hours=plan['hours'], auctions_per_hour=plan['auctions_per_hour'],
                mean_delay=scenario['mean_delay'],
                conversion_multiplier_after_midpoint=scenario['shift_multiplier'])
            for method, info in plan['methods'].items():
                if info is None:
                    continue
                for window in WINDOWS:
                    result = run_adaptive(stream, plan, method, info['params'], window)
                    rows.append(dict(seed=seed, method=method, scenario=scenario['name'], window=window,
                                     purchases=result['purchases_final'], spend=result['spend']))
        print(f'Кампания {seed} готова', flush=True)
    summary = []
    for method in plan['methods']:
        for scenario in plan['scenarios']:
            runs = [r for r in rows if r['method']==method and r['scenario']==scenario['name']]
            base = {r['seed']:r for r in runs if r['window']==0}
            if not base:
                continue
            for window in WINDOWS:
                group = [r for r in runs if r['window']==window]
                n = sum(r['purchases'] for r in group)
                spend = sum(r['spend'] for r in group)
                diffs = [r['purchases']-base[r['seed']]['purchases'] for r in group]
                summary.append(dict(method=method, scenario=scenario['name'], window=window,
                    campaigns=len(group), mean_purchases=mean(r['purchases'] for r in group),
                    sd_purchases=stdev([r['purchases'] for r in group]) if len(group) > 1 else None,
                    pooled_cpa=spend/n if n else None, budget_fraction=spend/(len(group)*plan['budget']),
                    violations=sum(r['spend']>plan['target_cpa']*r['purchases']+1e-8 for r in group),
                    paired_difference=mean(diffs), paired_sd=stdev(diffs) if len(diffs) > 1 else None))
    args.output_dir.mkdir(parents=True)
    for filename, data in (('per_campaign.csv',rows),('summary.csv',summary)):
        with (args.output_dir / filename).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=data[0].keys()); writer.writeheader(); writer.writerows(data)
    (args.output_dir/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    print(f'Результаты: {args.output_dir}',flush=True)

if __name__ == '__main__':
    main()
