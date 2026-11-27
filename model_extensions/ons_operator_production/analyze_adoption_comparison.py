"""Validate the expanded comparison and create the three main-results figures."""
from pv_growth import *
from bess_common_cost import REV as BESS_REFERENCE
from analyze import COL,LAB
from plot_cost import plot_cost
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STUDY=ROOT/'results/simulations/adoption_comparison_20261108'
FIGS=STUDY/'figures'
SOLARS=[REFERENCE_SHARE,.05,.10]
METHODS=['baseline','tou','mfg','vpp','bess','bmp']

def location(solar,pct,method):
    if solar==REFERENCE_SHARE:
        return (BESS_REFERENCE/f'pvowner{pct}pct') if method=='bess' else OUT/f'pvowner{pct}pct'/method
    return GROWTH/f'pv{int(round(100*solar))}pct'/f'pvowner{pct}pct'/method

def loadcsv(path):return np.genfromtxt(path,delimiter=',',names=True,ndmin=1)

def save(fig,name):
    FIGS.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(FIGS/(name+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)

def validate(partial=False):
    operator=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    original=json.loads((STUDY/'before_hashes.json').read_text())
    unchanged={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in original.items() if name.replace('\\','/').startswith('results/')}
    assert all(unchanged.values()),[n for n,ok in unchanged.items() if not ok]
    rows=[];checks=[];trajectories={};certs=[]
    for solar in SOLARS:
        for pct in PENETRATIONS:
            source=OUT/f'pvowner{pct}pct' if solar==REFERENCE_SHARE else GROWTH/f'pv{int(100*solar)}pct'/f'pvowner{pct}pct'
            base=loadcsv(source/'baseline/trajectory.csv')
            baseline=average(base['Q'],base['hour'])
            config=np.loadtxt(source/'households_production/household_config.csv',delimiter=',')
            assert abs(config[2]-solar*pct/100)<1e-12
            assert abs(config[3]-.16/(REFERENCE_SHARE*pct/100))<1e-9
            for method in METHODS:
                dest=location(solar,pct,method)
                if partial and (not (dest/'summary.csv').exists() or (method=='bess' and not (dest/'certificate.json').exists()) or (method=='vpp' and solar!=REFERENCE_SHARE and not (dest/'adoption_certificate.json').exists())):continue
                raw=next(csv.DictReader((dest/'summary.csv').open()))
                row={k:(v if k in ['method','converged'] else float(v)) for k,v in raw.items()}
                if method!='bess':
                    for key,expected in dict(entropy=ENTROPY,barrier=BARRIER,operator_steps=288,household_steps=1000,reporting_steps=288,Nb=141,Nd=141).items():assert row[key]==expected,(solar,pct,method,key)
                a=loadcsv(dest/'trajectory.csv');assert len(a)==1000
                assert max(abs(a['hour']-np.arange(1000)*.024))<1e-11
                assert max(abs(a['Q']-base['Q']-a['power']))<1e-9
                assert max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-8
                E=row['capacity_kwh'];P=row['power_kw']
                assert min(a['B_start'])>-1e-8 and max(a['B_end'])<E+1e-8
                assert max(abs(a['power']))<P+1e-8
                assert min(a['absolute_power']-abs(a['power']))>-1e-9
                if method!='baseline':assert abs(E-config[0])<1e-12 and abs(P-config[1])<1e-12
                assert abs(row['throughput_cost']-.003*.024*sum(a['absolute_power']))<1e-9
                assert abs(row['common_cost']-row['physical_cost']-row['throughput_cost'])<1e-9
                assert row['balance_error']<1e-8 and row['operator_stationarity']<1e-8 and row['reserve_margin_gw']>0
                q=average(a['Q'],a['hour']);trajectories[solar,pct,method]=(q,average(a['power'],a['hour']))
                if method in ['mfg','vpp','bess']:
                    if method=='bess':
                        cert=json.loads((dest/'certificate.json').read_text());assert cert['passed'] and cert['linear_oracle_gap']<1e-8
                        assert cert['entropy']==ENTROPY and cert['barrier']==BARRIER
                        assert cert['control_steps']==1000 and cert['operator_steps']==288 and cert['reporting_minutes']==5
                    else:
                        cert=json.loads((dest/'summary.json').read_text());assert cert['converged'] and cert['fresh_hjb_gap']<1e-8
                        if method=='mfg':assert cert['signal_residual']<1e-6
                    if method=='vpp' and solar!=REFERENCE_SHARE:
                        more=json.loads((dest/'adoption_certificate.json').read_text())
                        assert more['passed'] and len(more['probe_checks'])==2 and all(p['passed'] for p in more['probe_checks'])
                        assert more['entropy']==ENTROPY and more['barrier']==BARRIER
                        assert more['control_steps']==1000 and more['operator_steps']==288 and more['reporting_minutes']==5
                        newconfig=np.loadtxt(source/'vpp_hull_households/household_config.csv',delimiter=',')
                        assert max(abs(newconfig-config))<1e-10
                        if not partial or (dest/'bill_derivative_check.json').exists():
                            derivative=json.loads((dest/'bill_derivative_check.json').read_text())
                            assert derivative['passed'] and derivative['solution_sha256']==hashlib.sha256((dest/'solution.npz').read_bytes()).hexdigest()
                    certs.append(dict(pv_share=solar,battery_ownership=pct,method=method,certificate=cert))
                    solution=np.load(dest/'solution.npz')
                    assert max(abs(solution['q']-q))<1e-9
                    supply=solution['hydro']+operator.fixed+solution['wind']+solution['solar']+operator.incidence@solution['flow']
                    for region in range(4):supply[region]+=solution['thermal'][operator.plant_regions==region].sum(axis=0)
                    load=operator.household_load(q,ref)
                    balance=float(np.max(abs(supply-load)));assert balance<1e-8
                    resource=np.vstack([solution['hydro'],solution['thermal']])
                    assert np.min(resource-operator.lower)>-1e-8 and np.max(resource-operator.caps)<1e-8
                    hourly=resource@operator.hour_average.T;caps=operator.caps@operator.hour_average.T
                    change=np.diff(np.c_[operator.initial,hourly],axis=1)
                    previous=np.c_[np.maximum(operator.initial,caps[:,0]),caps[:,:-1]]
                    assert np.max(change-operator.up[:,None])<1e-8
                    assert np.max(-change-np.maximum(operator.down[:,None],previous-caps))<1e-8
                    assert np.max(abs(solution['flow'])-operator.flow_caps[:,None])<1e-8
                    assert np.min(solution['reservoir'])>-1e-8
                    deliverable=np.minimum(operator.caps-resource,operator.up[:,None]*operator.cfg['reserve_response_hours'])
                    reserve=float(np.min(deliverable.sum(axis=0)-operator.rho*load.sum(axis=0)));assert reserve>0
                    H=solution['hydro'];energy=H.sum(axis=1)*operator.dt
                    physical=(np.sum(solution['thermal']*np.array(operator.data['thermal_cost_brl_mwh'])[:,None])*operator.dt+
                        np.sum(.5*operator.kappa*H*H/operator.hcap)*operator.dt+
                        np.sum(operator.a*energy+.5*operator.beta/operator.Smax*energy**2))/(1000*(operator.cfg['households']/1e6))
                    assert abs(physical-row['physical_cost'])<1e-8
                    checks.append(dict(pv_share=solar,battery_ownership=pct,method=method,balance_error=balance,reserve_margin=reserve,physical_cost_error=float(abs(physical-row['physical_cost']))))
                row.update(pv_share=solar,battery_ownership=pct,**terms(q,baseline))
                rows.append(row)
        subset=[r for r in rows if r['pv_share']==solar]
        b=next(r for r in subset if r['method']=='baseline')
        best=next(r for r in subset if r['method']=='bmp' and r['battery_ownership']==100)
        denominator=b['shape_stress']-best['shape_stress'];assert denominator>0
        for r in subset:
            r['recovery_percent']=100*(b['shape_stress']-r['shape_stress'])/denominator
            r['cost_saving_percent']=100*(b['common_cost']-r['common_cost'])/b['common_cost']
        for pct in PENETRATIONS:
            matches={r['method']:r for r in subset if r['battery_ownership']==pct}
            if 'bess' in matches:assert matches['bess']['common_cost']<=min(matches[m]['common_cost'] for m in ['mfg','vpp'])+1e-8
    # Heterogeneous summary schemas are normalized before CSV export.
    fields=['pv_share','battery_ownership','method','common_cost','physical_cost','throughput_cost','capacity_kwh','power_kw','recovery_percent','cost_saving_percent','shape_stress','maximum_absolute_ramp','peak_load','minimum_load','balance_error','operator_stationarity','reserve_margin_gw']
    prefix='partial_' if partial else ''
    savecsv(STUDY/(prefix+'summary.csv'),[{k:r[k] for k in fields} for r in rows])
    (STUDY/(prefix+'summary.json')).write_text(json.dumps(rows,indent=2))
    savecsv(STUDY/(prefix+'physical_checks.csv'),checks)
    validation=dict(passed=True,complete=not partial,total_cases=len(rows),new_vpp_cases=sum(r['method']=='vpp' and r['pv_share']!=REFERENCE_SHARE for r in rows),new_bess_cases=sum(r['method']=='bess' and r['pv_share']!=REFERENCE_SHARE for r in rows),
        reused_non_bess_files_unchanged=len(unchanged),maximum_balance=max(c['balance_error'] for c in checks),
        maximum_physical_cost_error=max(c['physical_cost_error'] for c in checks),minimum_reserve_margin=min(c['reserve_margin'] for c in checks),
        maximum_vpp_gap=max(c['certificate']['fresh_hjb_gap'] for c in certs if c['method']=='vpp'),
        maximum_bess_gap=max(c['certificate']['linear_oracle_gap'] for c in certs if c['method']=='bess'),
        operator_steps=288,control_steps=1000,reporting_minutes=5,entropy=ENTROPY,barrier=BARRIER,
        global_optimality_claim=False)
    if not partial:assert len(rows)==90 and len(certs)==45
    (STUDY/(prefix+'validation.json')).write_text(json.dumps(validation,indent=2))
    return rows,trajectories,validation

def figures(rows,trajectories,reference_only=False):
    FIGS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    hours=np.arange(288)/12
    fig,axes=plt.subplots(1,2,figsize=(8.3,2.85),sharex=True,layout='constrained')
    for method in ['tou','mfg','vpp','bess']:
        q,p=trajectories[REFERENCE_SHARE,50,method]
        axes[0].plot(hours,p,label=LAB[method],color=COL[method],lw=1.5)
        axes[1].plot(hours,q,label=LAB[method],color=COL[method],lw=1.5)
    axes[0].axhline(0,color='.55',lw=.7)
    axes[1].plot(hours,trajectories[REFERENCE_SHARE,50,'baseline'][0],color='.4',ls='--',label='No battery',lw=1.2)
    axes[0].set(title='(a) Aggregate battery operation',ylabel='Battery power (kW / household)')
    axes[1].set(title='(b) Net demand',ylabel='Net demand (kW / household)')
    for ax in axes:
        ax.set(xlim=(0,24),xticks=[0,6,12,18,24],xlabel='Hour');ax.grid(alpha=.18)
    axes[1].legend(frameon=False,fontsize=8,ncol=2)
    save(fig,'operation_comparison')
    ref=[dict(r,penetration_percent=r['battery_ownership']) for r in rows if r['pv_share']==REFERENCE_SHARE]
    plot_cost(ref,FIGS,COL,LAB,figsize=(8.3,4.25),compact_legend=True)
    if reference_only:return
    fig,axes=plt.subplots(2,2,figsize=(8.3,4.8),sharex=True,sharey='row',layout='constrained')
    focused=[r['recovery_percent'] for r in rows if r['pv_share'] in [.05,.10] and r['method'] in ['mfg','vpp','bess']]
    detail_limits=(min(-15,min(focused)-5),max(110,max(focused)+5))
    full_tou=[r['recovery_percent'] for r in rows if r['pv_share'] in [.05,.10] and r['method']=='tou']
    tou_limits=(min(full_tou)-35,max(50,max(full_tou)+10))
    for col,solar in enumerate([.05,.10]):
        for method in ['tou','mfg','vpp','bess']:
            data=sorted([r for r in rows if r['pv_share']==solar and r['method']==method],key=lambda r:r['battery_ownership'])
            for row,key in [(0,'cost_saving_percent'),(1,'recovery_percent')]:
                axes[row,col].plot(PENETRATIONS,[r[key] for r in data],color=COL[method],label=LAB[method],marker='o',ms=3.5,lw=1.5)
        axes[0,col].set_title(f'{100*solar:.0f}% of households with PV')
        axes[1,col].axhline(0,color='.5',lw=.7)
        axes[1,col].set_ylim(*detail_limits)
        axes[1,col].set_xlabel('PV owners with batteries (%)')
        inset=axes[1,col].inset_axes([.075,.64,.32,.28])
        tou=sorted([r for r in rows if r['pv_share']==solar and r['method']=='tou'],key=lambda r:r['battery_ownership'])
        inset.plot(PENETRATIONS,[r['recovery_percent'] for r in tou],color=COL['tou'],marker='o',ms=2.5,lw=1.2)
        inset.axhline(0,color='.6',lw=.5)
        inset.set(title='ToU: full range',xlim=(10,100),ylim=tou_limits,xticks=[10,100])
        inset.title.set_fontsize(8);inset.tick_params(labelsize=7.5,pad=1)
        inset.grid(alpha=.15)
        for row in [0,1]:axes[row,col].set(xticks=PENETRATIONS);axes[row,col].grid(alpha=.18)
    axes[0,0].set_ylabel('Common-cost saving (%)')
    axes[1,0].set_ylabel('Duck-curve recovery (%)')
    axes[0,0].legend(frameon=False,fontsize=8,ncol=2)
    save(fig,'adoption_comparison')

def main():
    if '--partial-check' in sys.argv:
        _,_,validation=validate(partial=True);print(json.dumps(validation,indent=2));return
    if '--reference-only' in sys.argv:
        rows=json.loads((BESS_REFERENCE/'sweep_summary.json').read_text());trajectories={}
        for r in rows:
            r.update(pv_share=REFERENCE_SHARE,battery_ownership=r['penetration_percent'])
            if r['battery_ownership']==50:
                a=loadcsv(location(REFERENCE_SHARE,50,r['method'])/'trajectory.csv')
                trajectories[REFERENCE_SHARE,50,r['method']]=(average(a['Q'],a['hour']),average(a['power'],a['hour']))
        figures(rows,trajectories,reference_only=True);return
    rows,trajectories,validation=validate();figures(rows,trajectories)
    print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
