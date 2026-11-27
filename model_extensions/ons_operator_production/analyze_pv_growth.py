"""Validate adoption scenarios and create the two compact growth figures."""
from pv_growth import *
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS=[(REFERENCE_SHARE,OUT)]+[(p/100,GROWTH/f'pv{p}pct') for p in [5,10]]
METHODS=['baseline','tou','mfg','bmp']

def main():
    op=core.Operator(n=OPERATOR_STEPS,blocks=800,regional=True,ramp_mode='hourly_average')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    dt=24/HOUSEHOLD_STEPS;rows=[];trajectories={};certs=[];masserrors=[];baselines={}
    for solar,root in SCENARIOS:
        if solar!=REFERENCE_SHARE:
            design=json.loads((root/'design.json').read_text())
            initial=np.loadtxt(root/'initial_distributions.csv',delimiter=',',skiprows=1)
            original=np.loadtxt(OLD/'inputs/initial_distributions.csv',delimiter=',',skiprows=1)
            shares=np.r_[1-solar,solar*MIX];refshares=np.r_[1-REFERENCE_SHARE,REFERENCE_SHARE*MIX]
            error=float(max(abs(initial[:,1:]@shares-original[:,1:]@refshares)))
            assert error<1e-13;masserrors.append(error)
        baseline=np.loadtxt(root/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        baselines[solar]=baseline
        for pct in PENETRATIONS:
            folder=root/f'pvowner{pct}pct'
            assert json.loads((folder/'complete.json').read_text())['configuration_signature']==signature()
            config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
            assert abs(config[2]-solar*pct/100)<1e-12
            assert abs(config[3]-.16/(REFERENCE_SHARE*pct/100))<1e-9
            fullbase=np.loadtxt(folder/'households_production/baseline_full.csv',delimiter=',')[:-1]
            assert max(abs(average(fullbase,np.arange(HOUSEHOLD_STEPS)*dt)-baseline))<1e-10
            for method in METHODS:
                dest=folder/method
                raw=next(csv.DictReader((dest/'summary.csv').open()))
                row={k:(v if k in ['method','converged'] else float(v)) for k,v in raw.items()}
                assert row['converged'].lower()=='true'
                for key,value in dict(entropy=ENTROPY,barrier=BARRIER,operator_steps=OPERATOR_STEPS,
                    household_steps=HOUSEHOLD_STEPS,Nb=NB,Nd=ND,reporting_steps=REPORT_STEPS).items():assert row[key]==value
                a=np.genfromtxt(dest/'trajectory.csv',delimiter=',',names=True)
                assert len(a)==HOUSEHOLD_STEPS
                assert max(abs(a['hour']-np.arange(HOUSEHOLD_STEPS)*dt))<1e-11
                assert max(abs(a['Q']-fullbase-a['power']))<1e-9
                assert max(abs(a['B_end']-a['B_start']-dt*a['power']))<1e-8
                assert min(a['B_start'])>-1e-9 and max(a['B_end'])<row['capacity_kwh']+1e-8
                assert max(abs(a['power']))<row['power_kw']+1e-8
                assert row['balance_error']<1e-8 and row['operator_stationarity']<1e-8
                assert row['reserve_margin_gw']>0
                q=average(a['Q'],a['hour']);trajectories[solar,pct,method]=q
                d=np.genfromtxt(dest/'dispatch.csv',delimiter=',',names=True)
                expected=op.household_load(q,ref)
                assert max(abs(d['national_grid_requirement_gw']-expected.sum(axis=0)))<1e-8
                assert max(abs(d['national_grid_requirement_gw']-d['hydro_gw']-d['thermal_gw']-d['wind_gw']-d['solar_gw']))<1e-8
                assert abs(row['collective_bill_objective']-(dt*a['market_price']@a['Q']+row['local_penalty']))<1e-8
                if method=='mfg':
                    c=json.loads((dest/'summary.json').read_text())
                    assert c['converged'] and c['signal_residual']<1e-6 and c['fresh_hjb_gap']<1e-8
                    if c.get('algorithm','').startswith('Newton'):
                        derivative=json.loads((dest/'newton_derivative_checks.json').read_text())
                        assert derivative['passed'] and min(derivative['household_jvp_relative_errors'])<2e-3
                    if 'dispatch_relative_newton_correction' in c:
                        derivative=json.loads((dest/'coupled_dispatch_derivative_checks.json').read_text())
                        assert derivative['passed'] and min(derivative['relative_errors'])<3e-3
                        assert c['dispatch_relative_newton_correction']<1e-4
                    certs.append(dict(pv_share=solar,battery_ownership=pct,**c))
                    physical=np.load(dest/'solution.npz')
                    supply=physical['hydro']+op.fixed+physical['wind']+physical['solar']+op.incidence@physical['flow']
                    for r in range(op.nr):supply[r]+=physical['thermal'][op.plant_regions==r].sum(axis=0)
                    assert np.max(abs(supply-expected))<1e-8
                    resource=np.vstack([physical['hydro'],physical['thermal']])
                    assert np.max(resource-op.caps)<1e-8 and np.min(resource-op.lower)>-1e-8
                    assert np.max(abs(physical['flow'])-op.flow_caps[:,None])<1e-8
                    assert np.min(physical['reservoir'])>-1e-8
                    hourly=resource@op.hour_average.T;cap_hour=op.caps@op.hour_average.T
                    change=np.diff(np.c_[op.initial,hourly],axis=1)
                    previous=np.c_[np.maximum(op.initial,cap_hour[:,0]),cap_hour[:,:-1]]
                    assert np.max(change-op.up[:,None])<1e-8
                    assert np.max(-change-np.maximum(op.down[:,None],previous-cap_hour))<1e-8
                row.update(pv_share=solar,battery_ownership=pct,**terms(q,baseline))
                if method=='bmp':
                    qp=json.loads((folder/'bmp_qp_diagnostics.json').read_text())
                    assert qp['household_steps']==HOUSEHOLD_STEPS and qp['reporting_steps']==REPORT_STEPS
                    assert qp['physical_error']<1e-8 and qp['unscaled_primal_dual_gap']<1e-8
                    assert abs(qp['objective']-row['shape_stress']-.02*dt*sum(abs(a['power'])))<1e-8
                rows.append(row)
        subset=[r for r in rows if r['pv_share']==solar]
        b=next(r for r in subset if r['method']=='baseline')
        full=next(r for r in subset if r['method']=='bmp' and r['battery_ownership']==100)
        denominator=b['shape_stress']-full['shape_stress'];assert denominator>0
        for r in subset:r['recovery_percent']=100*(b['shape_stress']-r['shape_stress'])/denominator
        print('VALIDATED PV SHARE',solar,flush=True)
    # Fixed demand and proportional PV production imply this exact scaling.
    profile=(baselines[.05]-ref)/(.05-REFERENCE_SHARE)
    scaling=max(float(max(abs(baselines[s]-ref-(s-REFERENCE_SHARE)*profile))) for s in [.1])
    assert scaling<1e-10
    savecsv(GROWTH/'summary.csv',rows)
    (GROWTH/'summary.json').write_text(json.dumps(rows,indent=2))
    validation=dict(passed=True,cases=len(rows),mfg_cases=len(certs),reporting_minutes=60*REPORT_DT,
        published_pv_shares=[s for s,_ in SCENARIOS],
        excluded_pv_shares=[.15],exclusion_reason='15% sweep incomplete; user requested publication of completed studies',
        configuration_signature=signature(),maximum_mfg_residual=max(c['signal_residual'] for c in certs),
        maximum_mfg_gap=max(c['fresh_hjb_gap'] for c in certs),
        maximum_population_mass_error=max(masserrors),baseline_pv_scaling_error=scaling,
        maximum_balance_error=max(r['balance_error'] for r in rows),
        maximum_stationarity=max(r['operator_stationarity'] for r in rows),
        minimum_reserve_margin_gw=min(r['reserve_margin_gw'] for r in rows),certificates=certs)
    (GROWTH/'validation.json').write_text(json.dumps(validation,indent=2))
    figdir=GROWTH/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors=['#325a87','#54a4a1','#b77a22','#803d90']
    fig,axes=plt.subplots(1,2,figsize=(8.2,2.6),layout='constrained')
    for (solar,_),color,marker in zip(SCENARIOS,colors,['o','s','^','D']):
        selected=[r for r in rows if r['pv_share']==solar and r['method']=='mfg']
        axes[0].plot(PENETRATIONS,[r['recovery_percent'] for r in selected],color=color,marker=marker,ms=4,label=f'{100*solar:.2f}%' if solar==REFERENCE_SHARE else f'{100*solar:.0f}%')
    axes[0].set(title='(a) MFG recovery as batteries spread',xlabel='PV owners with batteries (%)',ylabel='Duck-curve recovery (%)',xticks=PENETRATIONS)
    axes[0].axhline(0,color='.6',lw=.7);axes[0].legend(title='Households with PV',frameon=False,fontsize=8,title_fontsize=8)
    for method,label,color,marker in [('baseline','No battery','.4','s'),('tou','ToU, 50% batteries','#be7900','^'),('mfg','MFG, 50% batteries','#008c73','o')]:
        selected=[next(r for r in rows if r['pv_share']==s and r['method']==method and r['battery_ownership']==50) for s,_ in SCENARIOS]
        axes[1].plot([100*s for s,_ in SCENARIOS],[r['maximum_absolute_ramp'] for r in selected],color=color,marker=marker,ms=4,label=label)
    axes[1].set(title='(b) Largest five-minute net-demand ramp',xlabel='Households with PV (%)',ylabel='kW / household / hour',xticks=[100*REFERENCE_SHARE,5,10],xticklabels=['3.63','5','10'])
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(alpha=.18)
    for ext in ['png','pdf']:fig.savefig(figdir/('recovery_and_ramps.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8.2,2.5),sharex=True,sharey=True,layout='constrained')
    hours=np.arange(REPORT_STEPS)*REPORT_DT
    for ax,solar,letter in zip(axes,[REFERENCE_SHARE,.05,.1],'abc'):
        for pct,method,label,color,style in [(10,'baseline','No battery','.4','--'),(50,'mfg','MFG, 50% batteries','#56a99b','-'),(100,'mfg','MFG, 100% batteries','#005d50','-')]:
            ax.plot(hours,trajectories[solar,pct,method],label=label,color=color,ls=style,lw=1.5)
        ax.axhline(0,color='.6',lw=.6)
        ax.set(title=f'({letter}) {100*solar:.2f}% of households with PV' if solar==REFERENCE_SHARE else f'({letter}) {100*solar:.0f}% of households with PV',xlabel='Hour',xticks=[0,6,12,18,24],xlim=(0,24))
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Net demand (kW / household)')
    axes[0].legend(frameon=False,fontsize=7)
    for ext in ['png','pdf']:fig.savefig(figdir/('net_demand.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)
    snapshot=GROWTH/'source_snapshot';hashes={}
    sources=list(HERE.glob('*.py'))+list(HERE.glob('*.jl'))+list((ROOT/'src').glob('*.jl'))+[
        ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
        ROOT/'model_extensions/mfg_smoothing_equilibria/household_jvp.jl']
    for source in sources:
        target=snapshot/source.relative_to(ROOT);target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source,target);hashes[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
    (GROWTH/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps({k:v for k,v in validation.items() if k!='certificates'},indent=2))

if __name__=='__main__':main()
