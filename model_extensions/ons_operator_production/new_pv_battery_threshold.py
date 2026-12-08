"""New-PV battery attachment experiment with a fixed legacy fleet and preferences.

Run with --solar 5 --rates 0 25 50 75 100, or without arguments for the
complete experiment and its threshold refinements. Every MFG point is solved;
ToU mixtures are exact because its fixed tariff makes policies independent
of cohort weights. No interpolation is used to claim an MFG equilibrium.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from paper_weight70 import *
from reporting import average
from run_all import export

EXPERIMENT=ROOT/'results/simulations/new_pv_battery_threshold_20261126'
P0=REFERENCE_SHARE
CHI=SCALE/(P0*.25)
CAPACITIES=np.array([2.9946,5.2089,11.9278])
FUTURE=[.05,.075,.10]
GRID=[0,25,50,75,100]
POLICY_RATES=[0,25,50,75,85,90,100]
_WORKERS={}
_OPERATORS={}


def score(q):
    """Translation-invariant daily flatness plus internal five-minute ramps."""
    q=np.asarray(q)
    flat=float(np.sum((q-q.mean())**2)/12)
    ramp=float(24*np.sum(np.diff(q)**2))
    return dict(score=flat+ramp,flatness=flat,ramping=ramp,
                maximum_ramp=float(12*max(abs(np.diff(q)))),
                midday_minimum=float(min(q[9*12:16*12])),
                evening_peak=float(max(q[17*12:22*12])))


def reference():
    a=loadcsv(location(P0,25,'baseline')/'trajectory.csv')
    return average(a['Q'],a['hour'])


def solar_dir(s):return EXPERIMENT/f'pv{100*s:g}pct'
def case(s,r):return solar_dir(s)/f'attach{r:g}pct'


def population(s,r,folder):
    """Keep legacy PV laws fixed; convert only the non-PV stock into new PV.

    IPF splits the reference non-PV demand law into remaining non-PV and
    three new-PV size groups, preserving the demand marginal exactly and
    using the original PV/demand odds ratios. Battery attachment is random
    within each new-PV size group, independently of household demand.
    """
    raw=np.loadtxt(REFERENCE/'initial_distributions.csv',delimiter=',',skiprows=1)
    demand=raw[:,0];old=raw[:,1:]
    delta=s-P0;weights=np.r_[1-s,delta*MIX]
    # Reference PV/non-PV odds supply a non-independent conversion prior.
    joint=old*weights
    marginal=(1-P0)*old[:,0]
    for iteration in range(10000):
        joint*=weights/joint.sum(axis=0)
        joint*=np.divide(marginal,joint.sum(axis=1),out=np.zeros_like(marginal),where=joint.sum(axis=1)>0)[:,None]
        if max(abs(joint.sum(axis=0)-weights))<1e-14:break
    else:raise RuntimeError('Cohort balancing did not converge')
    new=joint/weights
    laws=np.column_stack([new[:,0],old[:,1:],new[:,1:]])
    rows=[[1-s,0,0,1]]
    for k,K in enumerate(CAPACITIES):
        rows.extend([[P0*MIX[k],K,0,k+2],
                     [delta*MIX[k]*(1-r/100),K,0,k+5],
                     [delta*MIX[k]*r/100,K,2*K,k+5]])
    rows=np.asarray(rows);rows=rows[rows[:,0]>1e-15]
    expected=old@np.r_[1-P0,P0*MIX]
    actual=sum(w*laws[:,int(c)-1] for w,K,E,c in rows)
    assert max(abs(actual-expected))<1e-13
    assert abs(sum(rows[:,0])-1)<1e-12
    assert abs(sum(rows[rows[:,2]>0,0])-delta*r/100)<1e-13
    folder.mkdir(parents=True,exist_ok=True)
    np.savetxt(folder/'initial_law.csv',np.column_stack([demand,laws]),delimiter=',',
        header='demand_kw,remaining_nonpv,old_small,old_medium,old_large,new_small,new_medium,new_large',comments='')
    worker_folder=folder/'households_production';worker_folder.mkdir(exist_ok=True)
    np.savetxt(worker_folder/'population.csv',rows,delimiter=',',header='share,pv_kwp,battery_kwh,law_column',comments='')
    checks=dict(pv_share=s,attachment_percent=r,legacy_battery_share=0,
        battery_share_all_households=delta*r/100,exchange_scale=CHI,
        maximum_demand_marginal_error=float(max(abs(actual-expected))),
        legacy_pv_laws_unchanged=True,population_mass=float(sum(rows[:,0])),
        balancing_iterations=iteration+1)
    (folder/'cohort_checks.json').write_text(json.dumps(checks,indent=2))
    return folder/'initial_law.csv'


def solve(s,r):
    folder=case(s,r);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    law=population(s,r,folder);worker=None
    if r==0:
        # With no legacy or new batteries the fixed-demand baseline is the
        # already certified no-storage trajectory, independent of cohort split.
        source=location(s,25,'baseline')
        for method in ('baseline','tou','mfg'):
            shutil.copytree(source,folder/method,dirs_exist_ok=True)
        (folder/'complete.json').write_text(json.dumps(dict(passed=True,pv_share=s,
            attachment_percent=r,exchange_scale=CHI,no_storage_source=str(source)),indent=2))
        return
    try:
        if s not in _OPERATORS:
            _OPERATORS[s]=GrowthOperator(n=288)
            _OPERATORS[s].retain_sensitivity=False
            _OPERATORS[s].native_iteration_limit=1500
            _OPERATORS[s].newton_iteration_limit=500
        op=_OPERATORS[s]
        shared=solar_dir(s)/'household_worker';shared.mkdir(exist_ok=True)
        shutil.copyfile(folder/'households_production/population.csv',shared/'population.csv')
        if s not in _WORKERS:
            _WORKERS[s]=Worker(shared,1.,op.edges,pv_share=s,initial_distribution=law,exchange_scale=CHI)
        else:
            _WORKERS[s].proc.stdin.write('REWEIGHT\n');_WORKERS[s].proc.stdin.flush()
            _WORKERS[s].wait('REWEIGHTED')
            _WORKERS[s].config=np.loadtxt(shared/'household_config.csv',delimiter=',')
        worker=_WORKERS[s]
        for name in ('baseline.csv','baseline_full.csv','household_config.csv','initial_distributions.csv'):
            shutil.copyfile(shared/name,folder/'households_production'/name)
        (folder/'worker_source.json').write_text(json.dumps(dict(path=str(shared.relative_to(ROOT))),indent=2))
        E,P,owner,chi=worker.config
        assert abs(owner-(s-P0)*r/100)<1e-12 and chi==CHI
        ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        if not hasattr(op,'attachment_reference_set'):
            op.op.reference+=op.op.weights[:,None]*op.S*(worker.baseline-ref)
            op.attachment_reference_set=True
        baseline=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
        source=location(s,25,'baseline')
        known=loadcsv(source/'trajectory.csv')
        assert max(abs(baseline-known['Q']))<1e-10
        if not (folder/'baseline/summary.csv').exists():
            shutil.copytree(source,folder/'baseline')
        warm=location(s,25,'mfg')/'dispatch_warm.npz'
        if warm.exists() and op.previous is None:
            with np.load(warm) as point:op.previous={k:point[k].copy() for k in ('v','b')}
        if not (folder/'tou/summary.csv').exists():
            tariff=tou_tariff(op.edges);response=worker.response(tariff)
            dest=folder/'tou';dest.mkdir(exist_ok=True)
            a=response['full']
            savecsv(dest/'trajectory.csv',[dict(hour=i*.024,Q=row[0],B_start=row[1],
                B_end=row[2],power=row[3],absolute_power=row[4],local_penalty=row[5])
                for i,row in enumerate(a)])
            savecsv(dest/'summary.csv',[dict(method='tou',capacity_kwh=E,power_kw=P,
                bellman_error=response['bellman'],mass_error=response['mass'],soc_error=response['soc'],
                local_penalty=response['local'],household_feasible=True,
                note='Dispatch feasibility checked independently during validation; no operating-cost claim')])
            np.savez_compressed(folder/'tou/response.npz',full=response['full'],q=response['q'])
        if not (folder/'mfg/summary.csv').exists():
            if r==0:
                shutil.copytree(folder/'baseline',folder/'mfg',dirs_exist_ok=True)
            else:
                # Same fixed preference as reference 25%; nearest completed
                # cohort case is only a numerical initialization.
                available=[]
                for path in solar_dir(s).glob('attach*pct/mfg/solution.npz'):
                    rate=float(path.parent.parent.name[6:-3]);available.append((abs(rate-r),path))
                seed=np.load(min(available)[1])['price'] if available else np.load(location(s,25,'mfg')/'solution.npz')['price']
                try:
                    response,d,cert=equilibrium(worker,op,'mfg',folder/'mfg',maxiter=35,initial_signal=seed,relaxation=.5)
                except RuntimeError:
                    from mfg_coupled_newton import equilibrium_coupled
                    history=list(csv.DictReader((folder/'mfg/history.csv').open()))
                    best=min(history,key=lambda row:float(row['residual']))
                    seed=np.loadtxt(worker.folder/f"request_{int(best['response_id'])}.csv.gz",delimiter=',')
                    response,d,cert=equilibrium_coupled(worker,op,folder/'mfg',seed,maxiter=45)
                export(folder,'mfg',response,d,op,d['price'],E,P,cert)
        (folder/'complete.json').write_text(json.dumps(dict(passed=True,pv_share=s,attachment_percent=r,exchange_scale=CHI),indent=2))
        print('COMPLETE',s,r,flush=True)
    finally:
        # Keep the compiled household oracle and regional point across rates.
        # Only weights change; demand laws, preferences and baseline are fixed.
        pass


def read_score(s,r,method):
    a=loadcsv(case(s,r)/method/'trajectory.csv')
    return score(average(a['Q'],a['hour']))['score']


def refine(s):
    target=score(reference())['score']
    for r in sorted(set(GRID+POLICY_RATES)):solve(s,r)
    values=[read_score(s,r,'mfg')-target for r in GRID]
    intervals=[]
    for lo,hi,flo,fhi in zip(GRID,GRID[1:],values,values[1:]):
        if flo>0 and fhi<=0:
            while hi-lo>1.:
                # A secant estimate locates the next solve only. The published
                # bracket always comes from two actual equilibrium solutions.
                estimate=lo+flo/(flo-fhi)*(hi-lo)
                mid=float(np.clip(round(estimate),lo+.5,hi-.5));solve(s,mid)
                value=read_score(s,mid,'mfg')-target
                if value<=0:hi,fhi=mid,value
                else:lo,flo=mid,value
            intervals.append(dict(failing_percent=lo,passing_percent=hi))
    result=dict(pv_share=s,mfg_crossings=intervals,mfg_grid_monotone=bool(np.all(np.diff(values)<=1e-9)),
        grid_rates=GRID,grid_score_changes=values,resolution_percentage_points=1.)
    # ToU policies do not depend on adoption; the complete path is an EXACT
    # affine mixture of its two cohort responses. Its score is quadratic.
    a=loadcsv(case(s,0)/'tou/trajectory.csv');b=loadcsv(case(s,100)/'tou/trajectory.csv')
    q0=average(a['Q'],a['hour']);q1=average(b['Q'],b['hour']);direction=q1-q0
    func=lambda x:score(q0+x*direction)['score']-target
    coefs=np.polyfit([0,.5,1],[func(0),func(.5),func(1)],2)
    roots=sorted(float(z.real) for z in np.roots(coefs) if abs(z.imag)<1e-9 and 0<=z.real<=1)
    boundaries=[0]+roots+[1];passing=[]
    for lo,hi in zip(boundaries,boundaries[1:]):
        if func((lo+hi)/2)<=0:passing.append([100*lo,100*hi])
    # Verify exact affine aggregation against independently solved policies.
    affine_errors=[]
    for rate in POLICY_RATES:
        a=loadcsv(case(s,rate)/'tou/trajectory.csv')
        affine_errors.append(float(max(abs(average(a['Q'],a['hour'])-(q0+rate/100*direction)))))
    assert max(affine_errors)<1e-10
    result.update(tou_passing_intervals_percent=passing,tou_roots_percent=[100*x for x in roots],
        tou_maximum_affine_error=max(affine_errors),verified_policy_rates=POLICY_RATES)
    (solar_dir(s)/'thresholds.json').write_text(json.dumps(result,indent=2))
    print('THRESHOLDS',json.dumps(result),flush=True)


def initialize():
    EXPERIMENT.mkdir(parents=True,exist_ok=True)
    if not (EXPERIMENT/'before_paper.zip').exists():
        with zipfile.ZipFile(EXPERIMENT/'before_paper.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in (ROOT/'paper').rglob('*'):
                if p.is_file() and p.suffix in ('.tex','.bib','.pdf'):z.write(p,p.relative_to(ROOT))
    design=dict(reference_pv_share=P0,legacy_battery_ownership=0.,new_pv_shares=FUTURE,
        attachment_grid_percent=GRID,policy_rates_percent=POLICY_RATES,
        constant_household_exchange_scale=CHI,
        preference_reference='Paper preference at 25% reference-PV battery ownership, held constant',
        exchange_weight_factor=FACTOR,
        battery_energy_kwh_per_kwp=2.,battery_power_kw_per_kwp=1.,
        legacy_pv_demand_laws='Fixed exactly',new_pv_laws='IPF split of reference non-PV cohort',
        score='dt*sum((Q-mean(Q))^2)+2/dt*sum(diff(Q)^2); five-minute means; no boundary jump',
        comparison='Same score at current PV penetration without storage',**configuration())
    (EXPERIMENT/'design.json').write_text(json.dumps(design,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--solar',type=float)
    parser.add_argument('--rates',type=float,nargs='+');args=parser.parse_args()
    initialize()
    try:
        for s in ([args.solar/100] if args.solar else FUTURE):
            if args.rates:
                for r in args.rates:solve(s,r)
            else:refine(s)
            if s in _WORKERS:_WORKERS.pop(s).close()
            _OPERATORS.pop(s,None)
    finally:
        for worker in _WORKERS.values():worker.close()
