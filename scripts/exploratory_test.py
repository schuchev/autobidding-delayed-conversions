import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from simulator import make_campaign, simulate_adaptive

OUTPUT = Path('results/exploratory_test')
SEEDS = range(3000, 3040)
BUDGET, TARGET, DELAY, WAIT = 2000, 3, 24, 24
K, STEP = 4.051964314994026, 0.01233336086451022

def main():
    if OUTPUT.exists():
        raise SystemExit(f'{OUTPUT} уже существует; результаты не перезаписаны')
    rows = []
    for seed in SEEDS:
        stream = make_campaign(seed, mean_delay=DELAY)
        for wait in (0, WAIT):
            r = simulate_adaptive(stream, BUDGET, TARGET, K, STEP, 168, wait_hours=wait)
            rows.append(dict(seed=seed, wait=wait, purchases=r['purchases_final'],
                spend=r['spend'], wins=r['wins'],
                violation=r['spend'] > TARGET * r['purchases_final'] + 1e-8,
                end_k_24=r['trace'][23]['k_next'], spend_24=r['trace'][23]['spend']))
        print(f'seed {seed} готов', flush=True)
    OUTPUT.mkdir(parents=True)
    with (OUTPUT/'per_campaign.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    stats={}
    for wait in (0,WAIT):
        group=[r for r in rows if r['wait']==wait]
        buys=[r['purchases'] for r in group]
        stats[str(wait)]={'mean_purchases':mean(buys),'sd_purchases':stdev(buys),
            'pooled_cpa':sum(r['spend'] for r in group)/sum(buys),
            'mean_spend':mean(r['spend'] for r in group),
            'violation_count':sum(r['violation'] for r in group),
            'mean_wins':mean(r['wins'] for r in group),
            'mean_k_24':mean(r['end_k_24'] for r in group),
            'mean_spend_24':mean(r['spend_24'] for r in group)}
    before={r['seed']:r for r in rows if r['wait']==0}
    differences=[r['purchases']-before[r['seed']]['purchases'] for r in rows if r['wait']==WAIT]
    avg=mean(differences); sd=stdev(differences); margin=2.023*sd/sqrt(len(differences))
    result={'scenario':{'budget':BUDGET,'target_cpa':TARGET,'mean_delay_hours':DELAY,
              'wait_hours':WAIT,'initial_k':K,'step':STEP,'test_seeds':'3000–3039',
              'selection':'Сценарий найден на train после первоначального test; параметры k и шага ранее выбраны на validation при CPA 5 и задержке 6 ч.'},
            'methods':stats,'paired_difference':{'mean':avg,'sd':sd,
              'approx_95_ci':[avg-margin,avg+margin]}}
    (OUTPUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == '__main__': main()
