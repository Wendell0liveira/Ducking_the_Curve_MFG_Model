"""Full population MFG at 10% exchange weight, isolated from the paper campaign."""
from campaign import *
from run_all import export,full_price
from reporting import average
from run_q2_weight_sensitivity import protected_files,digest

STUDY=ROOT/'results/simulations/q2_equilibrium_10pct_20261110'
FIXED=ROOT/'results/simulations/q2_weight_sensitivity_20261110'
SAVED=ROOT/'results/simulations/ons_regional_operator_entropy0125_20261103'
CASE=STUDY/'population'
FACTOR=.1
PV=.0362836702330571


def prepare():
    STUDY.mkdir(parents=True,exist_ok=True);CASE.mkdir(exist_ok=True)
    inputs=STUDY/'inputs';inputs.mkdir(exist_ok=True)
    guard=STUDY/'protected_hashes.json'
    if not guard.exists():
        files=protected_files()+[p for p in FIXED.rglob('*') if p.is_file()]
        files+=[ROOT/'output/pdf/q2_weight_sensitivity.pdf']
        guard.write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in files},indent=2))
    for p in (FIXED/'inputs').iterdir():
        if p.is_file() and p.name!='prices.csv':shutil.copyfile(p,inputs/p.name)
    design=json.loads((FIXED/'design.json').read_text())
    design.update(weight_factors=[FACTOR],pv_share=PV,battery_ownership_among_pv=.25,
        price_mode='Full MFG equilibrium recomputed; unchanged prescribed ToU tariff',
        population_weight_change='Every battery-owning PV type receives 10% of its original gamma',
        operator_configuration=configuration(),paper_update=False)
    (STUDY/'design.json').write_text(json.dumps(design,indent=2))
    sources=list((ROOT/'src').glob('*.jl'))+list(HERE.glob('*.py'))+[
        HERE/'household_worker.jl',HERE/'q2_weight_sensitivity.jl',
        ROOT/'model_extensions/mechanism_comparisons/run.jl',
        ROOT/'model_extensions/penetration_sweep/run_sweep.jl',
        ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
        ROOT/'model_extensions/mfg_smoothing_equilibria/household_jvp.jl']
    hashes={}
    for p in sources:
        relative=p.relative_to(ROOT);dest=STUDY/'source_snapshot'/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        hashes[str(relative)]=digest(p)
    (STUDY/'source_hashes.json').write_text(json.dumps(hashes,indent=2))


def solve():
    if (CASE/'complete.json').exists():return
    op=SmoothOperator(n=288);op.retain_sensitivity=False;worker=None
    oldscale=float(np.loadtxt(SAVED/'pvowner25pct/households_production/household_config.csv',delimiter=',')[3])
    try:
        worker=Worker(CASE/'households_production',.25,op.edges,pv_share=PV,
            initial_distribution=STUDY/'inputs/initial_distributions.csv',exchange_scale=FACTOR*oldscale)
        E,P,owner,scale=worker.config
        reference=np.loadtxt(SAVED/'pvowner25pct/households_production/baseline.csv',delimiter=',')
        assert max(abs(worker.baseline-reference))<1e-12
        assert abs(owner-PV*.25)<1e-12 and abs(scale-FACTOR*oldscale)<1e-12
        op.initial_dispatch=op.solve(worker.baseline,worker.baseline)
        baseline=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
        zero=np.zeros((1000,6));zero[:,0]=baseline
        export(CASE,'baseline',dict(q=worker.baseline,full=zero,local=0.,bellman=0.,mass=0.),
               op.initial_dispatch,op,op.initial_dispatch['price'],0.,0.)
        target=CASE/'mfg'
        if not (target/'summary.csv').exists():
            seed=np.load(SAVED/'pvowner25pct/mfg/solution.npz')['price']
            history=target/'history.csv'
            if history.exists():
                old=list(csv.DictReader(history.open()))
                if old:
                    best=min(old,key=lambda r:float(r['residual']))
                    request=worker.folder/f"request_{int(best['response_id'])}.csv.gz"
                    if request.exists():seed=np.loadtxt(request,delimiter=',')
            r,d,cert=equilibrium(worker,op,'mfg',target,maxiter=100,initial_signal=seed,relaxation=.5)
            # The converged household input and the operator price differ only
            # by the certified actual fixed-point residual.
            price=np.load(target/'solution.npz')['signal']
            export(CASE,'mfg',r,d,op,price,E,P,cert)
        tariff=core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45]),
             np.array([0.,5+40/60,7.,17.,18.,21.,22.]),op.edges)
        if not (CASE/'tou/summary.csv').exists():
            r=worker.response(tariff);d=op.solve(r['q'],worker.baseline)
            export(CASE,'tou',r,d,op,tariff,E,P)
        (CASE/'complete.json').write_text(json.dumps(dict(passed=True,weight_factor=FACTOR,
            original_exchange_scale=oldscale,reduced_exchange_scale=scale,
            pv_share=PV,battery_ownership=.25,configuration=configuration()),indent=2))
    finally:
        if worker:worker.close()


def replay():
    a=np.genfromtxt(CASE/'mfg/trajectory.csv',delimiter=',',names=True)
    b=np.genfromtxt(CASE/'tou/trajectory.csv',delimiter=',',names=True)
    np.savetxt(STUDY/'inputs/prices.csv',np.c_[a['hour'],a['signal'],b['signal']],
        delimiter=',',header='hour,mfg,tou',comments='')
    subprocess.run([JULIA,'--startup-file=no','--threads=2',str(HERE/'q2_weight_sensitivity.jl'),
        str(SAVED),str(STUDY),'0.1'],cwd=ROOT,check=True)


def analyze():
    cert=json.loads((CASE/'mfg/summary.json').read_text())
    assert cert['converged'] and cert['signal_residual']<1e-6 and cert['fresh_hjb_gap']<1e-8
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    baseline=np.loadtxt(CASE/'households_production/baseline.csv',delimiter=',')
    sol=np.load(CASE/'mfg/solution.npz');q=sol['q']
    supply=sol['hydro']+op.fixed+sol['wind']+sol['solar']+op.incidence@sol['flow']
    for region in range(4):supply[region]+=sol['thermal'][op.plant_regions==region].sum(axis=0)
    load=op.household_load(q,baseline);balance=float(max(abs(supply-load).ravel()));assert balance<1e-8
    resources=np.vstack([sol['hydro'],sol['thermal']])
    assert np.min(resources-op.lower)>-1e-8 and np.max(resources-op.caps)<1e-8
    hourly=resources@op.hour_average.T;caps=op.caps@op.hour_average.T
    change=np.diff(np.c_[op.initial,hourly],axis=1)
    previous=np.c_[np.maximum(op.initial,caps[:,0]),caps[:,:-1]]
    assert np.max(change-op.up[:,None])<1e-8
    assert np.max(-change-np.maximum(op.down[:,None],previous-caps))<1e-8
    assert np.max(abs(sol['flow'])-op.flow_caps[:,None])<1e-8 and np.min(sol['reservoir'])>-1e-8
    reserve=float(np.min(np.minimum(op.caps-resources,op.up[:,None]*op.cfg['reserve_response_hours']).sum(axis=0)-op.rho*load.sum(axis=0)))
    assert reserve>0
    measured={}
    for method in ['mfg','tou']:
        a=np.genfromtxt(STUDY/f'cases/weight_0.1/{method}/trajectory.csv',delimiter=',',names=True)
        old=np.genfromtxt(FIXED/f'cases/weight_0.1/{method}/trajectory.csv',delimiter=',',names=True)
        assert np.array_equal(a['demand'],old['demand']) and np.array_equal(a['solar'],old['solar'])
        assert np.max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-10
        assert min(a['B_start'])>-1e-9 and max(a['B_end'])<10.4178+1e-9
        assert max(abs(a['power']))<5.2089+1e-9
        if method=='tou':assert max(abs(a['power']-old['power']))<1e-10
        pop=np.genfromtxt(CASE/f'{method}/trajectory.csv',delimiter=',',names=True)
        assert max(abs(a['price']-pop['signal']))<1e-12
        row=next(csv.DictReader((CASE/f'{method}/summary.csv').open()))
        assert float(row['balance_error'])<1e-8 and float(row['operator_stationarity'])<1e-8
        assert float(row['reserve_margin_gw'])>0
        assert max(abs(pop['Q']-pop['power']-np.loadtxt(CASE/'households_production/baseline_full.csv',delimiter=',')[:-1]))<1e-9
        measured[method]=a
    checks=list(csv.DictReader((STUDY/'case_checks.csv').open()));assert len(checks)==2
    assert all(abs(float(r['gamma'])-.06500948459214299)<1e-12 for r in checks)
    difference=measured['mfg']['power']-measured['tou']['power']
    oldprice=np.genfromtxt(SAVED/'pvowner25pct/mfg/trajectory.csv',delimiter=',',names=True)['market_price']
    newprice=measured['mfg']['price'];price_change=newprice-oldprice
    protected=json.loads((STUDY/'protected_hashes.json').read_text())
    assert all(digest(ROOT/name)==h for name,h in protected.items())
    result=dict(passed=True,new_equilibrium=True,weight_factor=FACTOR,
        price_residual=cert['signal_residual'],fresh_hjb_gap=cert['fresh_hjb_gap'],iterations=cert['iterations'],
        independent_dispatch_balance_error=balance,reserve_margin_gw=reserve,
        same_agent_and_demand=True,same_ToU_response=True,paper_unchanged=True,
        unchanged_protected_files=len(protected),
        power_difference_rms_kw=float(np.sqrt(np.mean(difference**2))),
        power_difference_max_kw=float(max(abs(difference))),
        equilibrium_price_change_rms=float(np.sqrt(np.mean(price_change**2))),
        equilibrium_price_change_max=float(max(abs(price_change))))
    (STUDY/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    if not args.plot_only:prepare();solve();replay();analyze()
    else:assert json.loads((STUDY/'validation.json').read_text())['passed']
    subprocess.run([sys.executable,str(HERE/'plot_q2_equilibrium.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
