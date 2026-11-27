"""Read completed equilibria, verify provenance, and generate comparison artifacts."""
from pathlib import Path
import csv, hashlib, json, sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'results/simulations/mfg_smoothing_equilibria_20261101'
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
CASES=['current','original_lp','one_fifth','one_fiftieth']
LABELS=['Current smoothing','Original LP','1/5 smoothing','1/50 smoothing']
COLORS=['#bd3c40','#222831','#2675b9','#15917b']
STYLES=['-','--','-','-']
TYPES=['no_solar','small_pv_battery','medium_pv_battery','large_pv_battery']
TYPELABELS=['No PV, no battery','Small PV + battery','Medium PV + battery','Large PV + battery']
data={c:np.load(OUT/f'pvowner100pct/{c}/equilibrium.npz') for c in CASES}
summ={c:json.loads((OUT/f'pvowner100pct/{c}/summary.json').read_text()) for c in CASES}
types={c:{r['type']:r for r in csv.DictReader((OUT/f'pvowner100pct/{c}/types.csv').open())} for c in CASES}
hour=data['original_lp']['hour']; dt=24/len(hour)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
design=json.loads((OUT/'design.json').read_text())
source_checks={p:sha(ROOT/p)==h for p,h in design['sources'].items()}
assert all(source_checks.values()),source_checks
before=json.loads((OUT/'paper_before.json').read_text())
after={str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'paper',ROOT/'exports/overleaf'] if folder.exists() for p in folder.rglob('*') if p.is_file()}
assert before==after
assert all(summ[c]['converged'] and summ[c]['active_policies']==1 for c in CASES)
for c in CASES:
    assert summ[c]['max_type_regret']<1e-8
    assert summ[c]['balance_error']<1e-9
    assert np.max(np.abs(sum(float(types[c][t]['share'])*data[c]['type_'+t] for t in TYPES)-data[c]['aggregate']))<1e-10

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titleweight':'medium','axes.grid':True,'grid.alpha':.18,'grid.linewidth':.6,
 'legend.frameon':False,'savefig.facecolor':'white','font.family':'DejaVu Sans'})
def draw(ax,fn):
    for c,label,col,ls in zip(CASES,LABELS,COLORS,STYLES):
        ax.plot(hour,fn(data[c]),label=label,color=col,ls=ls,lw=1.8 if c!='original_lp' else 1.6,zorder=5 if c=='original_lp' else 3)
    ax.set_xlim(0,24); ax.set_xticks([0,6,12,18,24]); ax.set_xlabel('Hour')
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=200);plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
draw(axs[0,0],lambda a:a['price']);axs[0,0].set(title='(a) Equilibrium settlement price',ylabel='R$ / kWh')
draw(axs[0,1],lambda a:a['aggregate'][:,3]);axs[0,1].set(title='(b) Mean battery power',ylabel='kW / population household');axs[0,1].axhline(0,c='#aab0b5',lw=.7)
draw(axs[1,0],lambda a:a['aggregate'][:,2]);axs[1,0].set(title='(c) Mean stored energy',ylabel='kWh / population household')
draw(axs[1,1],lambda a:a['aggregate'][:,0]);axs[1,1].plot(hour,data['original_lp']['baseline'],color='#888888',ls=':',label='No battery',lw=1.3)
axs[1,1].set(title='(d) Mean net grid demand',ylabel='kW / population household')
axs[0,0].legend(fontsize=8.8,loc='lower right');axs[1,1].legend(fontsize=8.5,loc='upper left')
save(fig,'equilibrium_overview')

fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
for j,t in enumerate(TYPES[1:]):
    P=float(types['original_lp'][t]['P']);E=float(types['original_lp'][t]['E'])
    draw(axs[0,j],lambda a:a['type_'+t][:,3]);axs[0,j].set_title(TYPELABELS[j+1]);axs[0,j].axhline(0,c='#aaa',lw=.6)
    draw(axs[1,j],lambda a:a['type_'+t][:,2])
    axs[0,j].set_ylabel('Mean power (kW / owner)');axs[1,j].set_ylabel('Mean stored energy (kWh / owner)')
axs[0,0].legend(fontsize=8)
save(fig,'type_controls')

fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
x=np.arange(4);width=.23
for i,c in enumerate(['current','one_fifth','one_fiftieth']):
    k=CASES.index(c)
    delta=np.array([float(types[c][t]['bill'])-float(types['original_lp'][t]['bill']) for t in TYPES])
    axs[0].bar(x+(i-1)*width,delta,width,label=LABELS[k],color=COLORS[k])
axs[0].set_xticks(x,['No PV','Small PV','Medium PV','Large PV']);axs[0].axhline(0,c='#777',lw=.7)
axs[0].set(title='(a) Settlement bill difference from LP',ylabel='R$ / type-household / day');axs[0].legend(fontsize=8.5)
axs[1].bar(np.arange(4),[summ[c]['throughput'] for c in CASES],color=COLORS)
axs[1].set_xticks(np.arange(4),['Current','LP','1/5','1/50'])
axs[1].set(title='(b) Expected battery throughput',ylabel='kWh / population household / day')
save(fig,'bills_and_cycling')

fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained');selected={}
for j,t in enumerate(TYPES[1:]):
    demand=np.loadtxt(OUT/f'pvowner100pct/households/{t}_sample_demand.csv',delimiter=',')
    idx=int(np.argsort(demand[:,:len(hour)].sum(axis=1),kind='stable')[len(demand)//2]);selected[t]=idx
    draw(axs[j],lambda a:a['samples_'+t][idx]);axs[j].set(title=TYPELABELS[j+1],ylabel='Battery power (kW)');axs[j].axhline(0,c='#aaa',lw=.6)
axs[0].legend(fontsize=8)
save(fig,'matched_households')

metrics=[]
for c in CASES:
    for t in TYPES:
        a=data[c]['type_'+t]; b=data['original_lp']['type_'+t]; P=float(types[c][t]['P'])
        r=dict(case=c,type=t,bill=float(types[c][t]['bill']),bill_minus_lp=float(types[c][t]['bill'])-float(types['original_lp'][t]['bill']),
          private_cost=float(types[c][t]['private_cost']),power_rms_pct_limit=100*np.sqrt(np.mean((a[:,3]-b[:,3])**2))/P if P else 0.,
          expected_charge_kwh=.5*dt*np.sum(a[:,5]+a[:,3]),expected_discharge_kwh=.5*dt*np.sum(a[:,5]-a[:,3]),
          expected_throughput_kwh=dt*np.sum(a[:,5]),peak_mean_soc_kwh=float(max(a[:,2])))
        assert r['expected_charge_kwh']>=-1e-12 and r['expected_discharge_kwh']>=-1e-12
        metrics.append(r)
with (OUT/'type_comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
cycling={c:{'throughput_change_pct':100*(summ[c]['throughput']/summ['original_lp']['throughput']-1),
            'peak_soc_change_pct':100*(summ[c]['peak_soc']/summ['original_lp']['peak_soc']-1)} for c in CASES}
failed=list(csv.DictReader((OUT/'pvowner25pct/original_lp/history.csv').open()))[-1]
validation=dict(completed_cases=CASES,ownership_pct=100,pv_adoption_pct=100*(1-float(types['original_lp']['no_solar']['share'])),
  source_hashes_unchanged=all(source_checks.values()),paper_unchanged=True,paper_files_checked=len(before),
  max_type_regret=max(summ[c]['max_type_regret'] for c in CASES),max_balance_error=max(summ[c]['balance_error'] for c in CASES),
  matched_sample_indices_zero_based=selected,cycling=cycling,
  optional_25pct={'status':'failed_equilibrium_certificate_excluded','iteration':int(failed['iteration']),
                 'aggregate_regret':float(failed['gap']),'target':1e-8},
  interpretation='Verified numerical equilibria of the fixed discretization; no continuum convergence or all-penetration claim.')
(OUT/'validation.json').write_text(json.dumps(validation,indent=2))
print(json.dumps(validation,indent=2))
