"""Validate matched mechanism experiments and generate manuscript assets."""
from pathlib import Path
import csv,json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'.local/python/ons_bess_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'model_extensions/ons_operator_production'))
from reporting import average as report_average
from settings import REPORT_DT
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parents[2]
SAVED=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'results/simulations/operator_penetration_beta0_20261014'
OUT=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/'results/simulations/mechanism_comparisons_20261025'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
TYPES=['small_pv_battery','medium_pv_battery','large_pv_battery']
SHORT=['Small PV','Medium PV','Large PV']
COL={'tou':'#be7900','mfg':'#008c73','frozen':'#3973ad','vpp':'#7b2cbf','private_vpp':'#bc4146'}
LAB={'tou':'ToU','mfg':'MFG','frozen':'Frozen baseline price','vpp':'VPP'}
dt=.024;hours=np.arange(1000)*dt
def existing(p):return p if p.exists() else p.with_suffix(p.suffix+'.gz')
def table(p):return np.genfromtxt(existing(p),delimiter=',',names=True,ndmin=1)
def summary(p):return next(csv.DictReader(p.open()))
def savecsv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def saved(pct,case):return table(SAVED/f'pvowner{pct}pct'/case/'trajectory.csv')
def coefficients(pct):return list(csv.DictReader((SAVED/f'pvowner{pct}pct'/'household_coefficients.csv').open()))
def base(name):return table(OUT/(name+'_baseline.csv'))['Q']
def entry(pct,typ,case):
    d=OUT/f'pvowner{pct}pct'/typ/case
    return {'ts':table(d/'trajectory.csv'),'cv':table(d/'conditional_values.csv'),
            's':summary(d/'summary.csv'),'path':d}
def combined(parts,weights):
    r={}
    for name in ['ts','cv']:
        r[name]={k:sum(w*p[name][k] for p,w in zip(parts,weights)) for k in parts[0][name].dtype.names}
    r['s']={k:sum(w*float(p['s'][k]) for p,w in zip(parts,weights))
             for k in ['bill','local_cost','private_cost']}
    r['parts']=parts;r['weights']=weights
    return r
def sample_power(e):
    if 'parts' not in e:return np.loadtxt(existing(e['path']/'sample_power.csv'),delimiter=',')
    arrays=[np.loadtxt(existing(p['path']/'sample_power.csv'),delimiter=',') for p in e['parts']]
    rng=np.random.default_rng(20261025);chosen=np.searchsorted(np.cumsum(e['weights']),rng.random(arrays[0].shape[0]))
    return np.array([arrays[j][i] for i,j in enumerate(chosen)])

data={};aggregate={};checks=[];private=[];sync=[]
for pct in [25,100]:
    coeff=coefficients(pct);shares={r['type']:float(r['share']) for r in coeff}
    owner_share=sum(shares[t] for t in TYPES)
    weights=np.loadtxt(SAVED/f'pvowner{pct}pct/vpp_solver/policy_weights.csv',delimiter=',',ndmin=1)
    idx=np.flatnonzero(weights>0)
    for typ in TYPES:
        for case in ['tou','mfg','frozen','private_vpp','private_mfg']:
            data[pct,typ,case]=entry(pct,typ,case)
        parts=[entry(pct,typ,f'vpp_component_{i+1}') for i in idx]
        data[pct,typ,'vpp']=combined(parts,weights[idx])
        for e in [data[pct,typ,k] for k in ['tou','mfg','frozen','private_vpp','private_mfg']]+parts:
            if 'bellman_weighted_error' in e['s']:
                assert float(e['s']['bellman_weighted_error'])<1e-9
                assert float(e['s']['bellman_relative_error'])<1e-12
            else:
                assert float(e['s']['bellman_error'])<1e-8
            for metric in ['evaluation_error','mass_error','soc_error','replay_soc_error']:
                assert float(e['s'][metric])<1e-8,(pct,typ,metric)
        m,v,br,bm=[data[pct,typ,k] for k in ['mfg','vpp','private_vpp','private_mfg']]
        probs=m['cv']['probability'];rv=v['cv']['cost']-br['cv']['cost'];rm=m['cv']['cost']-bm['cv']['cost']
        assert min(rv.min(),rm.min())>-1e-8,(pct,typ,rv.min(),rm.min())
        delta=v['cv']['cost']-m['cv']['cost']
        private.append(dict(penetration=pct,type=typ,share=shares[typ],
            vpp_regret=float(probs@rv),mfg_regret=float(probs@rm),
            vpp_minus_mfg_cost=float(probs@delta),
            fraction_initial_states_worse=float(np.clip(probs@(delta>1e-6),0,1)),
            vpp_bill=float(v['s']['bill']),mfg_bill=float(m['s']['bill']),
            vpp_cost=float(v['s']['private_cost']),mfg_cost=float(m['s']['private_cost'])))
        savecsv(f'conditional_regret_{pct}_{typ}.csv',[dict(initial_demand=float(d),probability=float(w),
            vpp_regret=float(a),mfg_regret=float(b),vpp_minus_mfg_cost=float(c))
            for d,w,a,b,c in zip(m['cv']['initial_demand'],probs,rv,rm,delta)])
    uncontrolled=sum(float(r['share'])*base(r['type']) for r in coeff if float(r['power_kw'])==0)
    for case in ['tou','mfg','vpp','frozen']:
        agg={field:sum(shares[t]*data[pct,t,case]['ts'][field] for t in TYPES)
             for field in ['Q','power','absolute_power','positive_power','negative_power','charging_fraction','exchange_penalty']}
        agg['Q']=agg['Q']+uncontrolled
        agg['charging_fraction']/=owner_share
        aggregate[pct,case]=agg
        if case!='frozen':
            old=saved(pct,case)
            qerr=float(max(abs(agg['Q']-old['Q'])))
            ferr=float(max(abs(agg['exchange_penalty']+.003*agg['absolute_power']-old['local_penalty'])))
            perr=float(max(abs(agg['power']-old['power'])))
            assert max(qerr,ferr,perr)<1e-8,(pct,case,qerr,ferr,perr)
            checks.append(dict(penetration=pct,case=case,aggregate_error=qerr,local_rate_error=ferr,power_error=perr))
        reported={key:report_average(values,hours) for key,values in agg.items()}
        sync.append(dict(penetration=pct,case=case,maximum_charging_fraction=float(max(reported['charging_fraction'])),
            peak_positive_battery_power=float(max(reported['positive_power'])),peak_load=float(max(reported['Q'])),
            maximum_absolute_ramp=float(max(abs(np.diff(reported['Q'])))/REPORT_DT),reporting_minutes=60*REPORT_DT))
        savecsv(f'aggregate_{pct}_{case}.csv',[dict(hour=float(hours[i]),**{k:float(v[i]) for k,v in agg.items()}) for i in range(1000)])
savecsv('private_incentives.csv',private);savecsv('synchronization.csv',sync)

benefits=[];r0=saved(25,'baseline')['market_price']
for pct in [10,25,50,75,100]:
    for r in coefficients(pct):
        if float(r['power_kw'])>0:continue
        q=base(r['type']);baseline_bill=float(dt*(r0@q))
        for case in ['mfg','vpp']:
            bill=float(dt*(saved(pct,case)['market_price']@q))
            benefits.append(dict(penetration=pct,type=r['type'],case=case,share=float(r['share']),
                baseline_bill=baseline_bill,bill=bill,bill_saving=baseline_bill-bill,
                population_weighted_saving=float(r['share'])*(baseline_bill-bill)))
savecsv('nonowner_benefits.csv',benefits)

# Check aggregate settlement accounting, including all uncontrolled households.
accounting=[]
for pct in [25,100]:
    for case in ['mfg','vpp']:
        owners=sum(r['share']*r[f'{case}_cost'] for r in private if r['penetration']==pct)
        nonowners=sum(r['share']*r['bill'] for r in benefits if r['penetration']==pct and r['case']==case)
        original=float(summary(SAVED/f'pvowner{pct}pct'/case/'summary.csv')['collective_bill_objective'])
        err=abs(owners+nonowners-original);assert err<1e-8
        accounting.append(dict(penetration=pct,case=case,owner_cost=owners,nonowner_cost=nonowners,
                               total=owners+nonowners,reference=original,error=err))
savecsv('settlement_accounting.csv',accounting)

plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'legend.fontsize':7.5,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def finish(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)

# A high-penetration mechanism illustration, with exact population statistics.
fig=plt.figure(figsize=(7.35,5.25),layout='constrained')
grid=fig.add_gridspec(2,6)
heat_axes=[fig.add_subplot(grid[0,:3]),fig.add_subplot(grid[0,3:])]
lower_axes=[fig.add_subplot(grid[1,2*i:2*i+2]) for i in range(3)]
for ax,case,letter in zip(heat_axes,['tou','mfg'],'ab'):
    arr=sample_power(data[100,'medium_pv_battery',case])/5.2089
    im=ax.imshow(arr,aspect='auto',extent=[0,24,len(arr),0],cmap='RdBu_r',vmin=-1,vmax=1,rasterized=True)
    ax.set(title=f'({letter}) {LAB[case]}',xlabel='Hour',ylabel='Matched household')
    ax.set_xticks([0,6,12,18,24])
fig.colorbar(im,ax=heat_axes,label='Battery power / power limit',fraction=.025,pad=.02)
edges=np.array([5+40/60,7,17,18,21,22]);touq=aggregate[100,'tou']['Q']
jumps=[np.max(abs(np.diff(touq[max(0,int(e/dt)-2):int(e/dt)+3]))) for e in edges]
zoom=float(edges[np.argmax(jumps)])
for case in ['tou','mfg']:
    a=aggregate[100,case]
    report_hours=np.arange(288)*REPORT_DT
    q=report_average(a['Q'],hours)
    lower_axes[0].plot(report_hours,report_average(a['power'],hours),color=COL[case],label=LAB[case],lw=1.3)
    lower_axes[1].plot(report_hours[1:],np.diff(q)/REPORT_DT,color=COL[case],lw=1.3)
    lower_axes[2].plot(report_hours,q,color=COL[case],lw=1.3)
baseline=saved(100,'baseline')['Q']
baseline5=report_average(baseline,hours)
lower_axes[1].plot(report_hours[1:],np.diff(baseline5)/REPORT_DT,color='.4',ls=':',lw=1,label='No battery')
lower_axes[2].plot(report_hours,baseline5,color='.4',ls=':',lw=1,label='No battery')
lower_axes[0].axhline(0,color='.5',lw=.6)
lower_axes[0].set(title='(c) Fleet battery\npower',ylabel='kW / population household',xlabel='Hour')
lower_axes[0].legend(loc='lower left',frameon=False,fontsize=6.5)
lower_axes[1].set(title='(d) Five-minute\nnet-demand ramp',ylabel='kW / household / hour',xlabel='Hour')
lower_axes[1].legend(loc='upper left',frameon=False)
zoom_minutes=round(60*zoom)
window=(report_hours>=zoom-.5)&(report_hours<=zoom+.5)
zoom_values=np.concatenate([report_average(aggregate[100,case]['Q'],hours)[window]
    for case in ['tou','mfg']]+[baseline5[window]])
margin=.08*np.ptp(zoom_values)
lower_axes[2].set(title=f'(e) Net demand at\n{zoom_minutes//60:02d}:{zoom_minutes%60:02d} transition',
    ylabel='kW / household',xlabel='Hour',xlim=(zoom-.5,zoom+.5),
    ylim=(zoom_values.min()-margin,zoom_values.max()+margin))
lower_axes[2].axvline(zoom,color='.5',lw=.7,ls='--')
for ax in lower_axes:ax.grid(alpha=.2)
finish(fig,'synchronization')

fig,axs=plt.subplots(2,2,figsize=(7.35,4.35),layout='constrained')
x=np.arange(3);width=.34
for pct,offset,color in [(25,-width/2,'#3973ad'),(100,width/2,'#7b2cbf')]:
    subset=[next(r for r in private if r['penetration']==pct and r['type']==t) for t in TYPES]
    axs[0,0].bar(x+offset,[r['vpp_regret'] for r in subset],width,color=color,label=f'{pct}% battery ownership')
    ac={r['case']:r for r in accounting if r['penetration']==pct}
    axs[0,1].bar(x+offset,[100*(ac['vpp'][key]-ac['mfg'][key]) for key in ['owner_cost','nonowner_cost','total']],
        width,color=color)
for ax in axs[0]:
    ax.axhline(0,color='.3',lw=.8);ax.set_xticks(x,SHORT);ax.set_ylabel('R$ / owner / day');ax.grid(axis='y',alpha=.2)
axs[0,0].set_title('(a) Avoidable private cost under VPP')
axs[0,0].legend(frameon=False)
axs[0,1].set_title('(b) Cost change: VPP minus MFG')
axs[0,1].set_xticks(x,['Battery\nowners','Without\nbatteries','Whole\npopulation'])
axs[0,1].set_ylabel('Population-weighted change\n(centavos / household / day)')
for ax,field,y in [(axs[0,0],'vpp_regret',.65)]:
    tiny=max(abs(r[field]) for r in private if r['penetration']==100)
    if tiny<.001:
        bound=(np.floor(tiny*1e5)+1)/1e5
        ax.text(.03,y,f'100% ownership: all bars < R${bound:.5f}/day',transform=ax.transAxes,
                fontsize=6.8,color=COL['vpp'],va='top')
illustration_pct=25
vpp=saved(illustration_pct,'vpp')
operator_vpp=np.load(SAVED/f'pvowner{illustration_pct}pct/vpp/solution.npz')
axs[1,0].plot(np.arange(288)*REPORT_DT,operator_vpp['price'],color='.25',label='Settlement price')
axs[1,0].plot(np.arange(288)*REPORT_DT,operator_vpp['signal'],color=COL['vpp'],label='VPP optimization signal')
axs[1,0].set(title=f'(c) Prices at {illustration_pct}% ownership',xlabel='Hour',ylabel='R$ / kWh');axs[1,0].legend(frameon=False)
demand=np.loadtxt(existing(OUT/f'pvowner{illustration_pct}pct/medium_pv_battery/demand_paths.csv'),delimiter=',')
energy=demand[:,:-1].sum(axis=1)*dt;representative=int(np.argsort(energy)[len(energy)//2])
for case,label in [('vpp','Assigned VPP policy'),('private_vpp','Private optimum at VPP price')]:
    path=sample_power(data[illustration_pct,'medium_pv_battery',case])[representative]
    axs[1,1].plot(hours,path,color=COL[case],label=label,lw=1.2)
axs[1,1].axhline(0,color='.5',lw=.6)
axs[1,1].set(title=f'(d) Matched household, {illustration_pct}% ownership',xlabel='Hour',ylabel='Battery power (kW)')
axs[1,1].legend(frameon=False,fontsize=6.8)
for ax in axs[1]:ax.grid(alpha=.2)
finish(fig,'private_incentives')

fig,axs=plt.subplots(2,2,figsize=(7.35,4.8),layout='constrained')
groups=['no_solar','small_pv_no_battery','medium_pv_no_battery','large_pv_no_battery']
names=['No PV, no battery','Small PV, no battery','Medium PV, no battery','Large PV, no battery']
for ax,typ,name,letter in zip(axs.flat,groups,names,'abcd'):
    for case in ['mfg','vpp']:
        rows=[r for r in benefits if r['type']==typ and r['case']==case]
        ax.plot([r['penetration'] for r in rows],[r['bill_saving'] for r in rows],
                marker='o' if case=='mfg' else '^',color=COL[case],label=LAB[case],lw=1.4,ms=4)
    ax.axhline(0,color='.4',lw=.7);ax.grid(alpha=.2)
    ax.set(title=f'({letter}) {name}',xlabel='PV owners with batteries (%)',ylabel='Bill saving (R$ / household / day)',xticks=[10,25,50,75,100])
    ax.legend(frameon=False)
finish(fig,'nonowner_benefits')

report={'reproduction_checks':checks,'settlement_accounting':accounting,
        'maximum_mfg_regret':max(r['mfg_regret'] for r in private),
        'minimum_vpp_regret':min(r['vpp_regret'] for r in private),
        'zoom_hour':zoom,'private_illustration_penetration':illustration_pct,'representative_path_index_zero_based':representative,
        'sample_paths_per_type':192,'figure_names':['synchronization','private_incentives','nonowner_benefits'],
        'scope':'Conditional expected costs and population statistics use the exact discrete adjoint law. Physical-SOC path replays are illustrations; global VPP optimality is not asserted.'}
(OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'private':private,'synchronization':sync,'validation':report},indent=2))
