"""Почасовая диагностика двух условий из train-перебора."""
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'autobid-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'autobid-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulator import make_campaign, simulate_adaptive

GRID = Path('results/train_grid')
PLAN = Path('results/experiment_plan.json')
OUTPUT = GRID / 'diagnostics'
BUDGETS, WINDOWS = (1000, 2000), (0, 24)
TARGET, DELAY = 3, 48
COLORS = {0: '#1768ac', 24: '#db5a42'}


def load_inputs():
    cfg = json.loads((GRID / 'config.json').read_text(encoding='utf-8'))
    plan_data = PLAN.read_bytes()
    if hashlib.sha256(plan_data).hexdigest() != cfg['plan_sha256']:
        raise ValueError('План изменился после перебора; графики нельзя связать с этими результатами.')
    if hashlib.sha256(Path(__file__).with_name('simulator.py').read_bytes()).hexdigest() != cfg['simulator_sha256']:
        raise ValueError('Симулятор изменился после перебора; графики нельзя связать с этими результатами.')
    data = {}
    with (GRID / 'per_campaign.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if (r['method']=='cpa' and float(r['delay'])==DELAY and float(r['target_cpa'])==TARGET
                    and int(float(r['budget'])) in BUDGETS and int(r['window']) in WINDOWS):
                key=(int(r['seed']), int(float(r['budget'])), int(r['window']))
                if key in data: raise ValueError(f'Дублируется {key}')
                data[key]=r
    return cfg, json.loads(plan_data), data


def replay(cfg, plan, saved, seeds):
    runs = {(b,w): [] for b in BUDGETS for w in WINDOWS}
    p=plan['methods']['cpa']['params']
    for seed in seeds:
        stream=make_campaign(seed, hours=cfg['hours'], auctions_per_hour=cfg['auctions_per_hour'], mean_delay=DELAY)
        for budget in BUDGETS:
            for window in WINDOWS:
                r=simulate_adaptive(stream, budget, TARGET, p['k'], p['cpa_step'],
                                    cfg['hours'], wait_hours=window)
                old=saved.get((seed,budget,window))
                if old is None or int(old['purchases']) != r['purchases_final'] or int(old['wins']) != r['wins'] or abs(float(old['spend'])-r['spend']) > 1e-6:
                    raise ValueError(f'Результат не совпал с train-перебором: seed={seed}, B={budget}, W={window}')
                runs[budget,window].append(r)
        print(f'train seed={seed}: данные совпали', flush=True)
    return runs


def plot(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11,'axes.spines.top': False,'axes.spines.right': False})
    hours=list(range(1, len(runs[1000,0][0]['trace'])+1))
    n=len(runs[1000,0]); last=1

    fig, axes=plt.subplots(2,2,figsize=(13,7),sharex=True,
                           gridspec_kw={'height_ratios':[3,1]})
    for col,b in enumerate(BUDGETS):
        for w in WINDOWS:
            values=[]; counts=[]
            for i,h in enumerate(hours):
                active=[r for r in runs[b,w] if i==0 or r['trace'][i-1]['spend'] < b-1e-8]
                counts.append(len(active)); values.append(mean(r['trace'][i]['k_used'] for r in active) if active else math.nan)
                if active: last=max(last,h)
            axes[0,col].plot(hours,values,color=COLORS[w],label=f'W = {w} ч')
            axes[1,col].plot(hours,counts,color=COLORS[w])
        axes[0,col].set(title=f'Бюджет {b}',ylabel='Средний k активных кампаний')
        axes[1,col].set(xlabel='Час кампании',ylabel='Активно кампаний',ylim=(0,n+.5))
        axes[0,col].grid(alpha=.25); axes[1,col].grid(alpha=.25)
    for ax in axes[1]: ax.set_xlim(1,min(len(hours),last+2))
    axes[0,0].legend(); fig.suptitle(f'Ставки: CPA = {TARGET}, задержка = {DELAY} ч, train ({n} камп.)')
    fig.tight_layout(); fig.savefig(out/'01_koefficient.png',dpi=180); plt.close(fig)

    fig, axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,b in zip(axes,BUDGETS):
        for w in WINDOWS:
            values=[mean(r['trace'][i]['spend'] for r in runs[b,w])/b*100 for i in range(len(hours))]
            ax.plot(hours,values,color=COLORS[w],label=f'W = {w} ч')
        ax.set(title=f'Бюджет {b}',xlabel='Час кампании',ylabel='Потрачено бюджета, %',ylim=(0,105))
        ax.grid(alpha=.25)
    axes[0].legend(); fig.suptitle(f'Расход бюджета: CPA = {TARGET}, задержка = {DELAY} ч, train ({n} камп.)')
    fig.tight_layout(); fig.savefig(out/'02_budget.png',dpi=180); plt.close(fig)

    fig, axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for i,b in enumerate(BUDGETS):
        for j,w in enumerate(WINDOWS):
            group=runs[b,w]
            known=[mean(r['trace'][h]['registered'] for r in group) for h in range(len(hours))]
            eventual=[mean(r['trace'][h]['eventual_purchases'] for r in group) for h in range(len(hours))]
            ax=axes[i,j]; ax.plot(hours,known,color=COLORS[0],label='Уже зарегистрированы')
            ax.plot(hours,eventual,color=COLORS[24],label='Все покупки от прошедших показов (итог)')
            ax.fill_between(hours,known,eventual,color='#e5c4ba',alpha=.45)
            ax.set(title=f'Бюджет {b}, W = {w} ч',xlabel='Час кампании',ylabel='Покупок в среднем')
            ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8); fig.suptitle(f'Информация о покупках: CPA = {TARGET}, задержка = {DELAY} ч, train ({n} камп.)')
    fig.text(.5,.01,'Покупки по всем выигранным показам; при W > 0 для расчёта CPA используется только часть показов.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.03,1,.96)); fig.savefig(out/'03_feedback.png',dpi=180); plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for idx,(title,fn) in enumerate((('Покупок',lambda r:r['purchases_final']),
                                     ('Выиграно показов',lambda r:r['wins']),
                                     ('Расход',lambda r:r['spend']))):
        ax=axes[idx]
        for j,w in enumerate(WINDOWS):
            xs=[i+(-.18 if j==0 else .18) for i in range(len(BUDGETS))]
            vals=[mean(fn(r) for r in runs[b,w]) for b in BUDGETS]
            bars=ax.bar(xs,vals,.36,color=COLORS[w],label=f'W = {w} ч')
            ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=9)
        ax.set(title=title,xticks=range(len(BUDGETS)),xticklabels=[f'Бюджет {b}' for b in BUDGETS])
        ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True); ax.set_ylim(top=ax.get_ylim()[1]*1.12)
    axes[0].legend();fig.suptitle(f'Итоги кампании: CPA = {TARGET}, задержка = {DELAY} ч, train ({n} камп.)')
    fig.tight_layout();fig.savefig(out/'04_results.png',dpi=180);plt.close(fig)
    print(f'Графики сохранены: {out.resolve()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='проверка на первом доступном train-seed')
    args=parser.parse_args()
    cfg,plan,saved=load_inputs()
    seeds=cfg['seeds'][:1] if args.smoke else cfg['seeds']
    runs=replay(cfg,plan,saved,seeds)
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix='grid_diag_') as tmp: plot(runs,Path(tmp))
    else:
        plot(runs,OUTPUT)

if __name__ == '__main__': main()
