"""Certified five-percentage-point curves; original publication markers stay fixed."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')

from paper_weight70 import *
from reporting import average, terms
from run_all import export
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import traceback
from contextlib import contextmanager

DENSE = STUDY / 'cost_recovery_5pct'
GRID = list(range(5, 101, 5))
MARKERS = [10, 25, 50, 75, 100]
CURVE_METHODS = ['tou', 'mfg', 'vpp', 'bess', 'bmp']
STATE_KEYS = ['hydro', 'thermal', 'wind', 'solar', 'flow', 'reservoir']


@contextmanager
def compute_lock():
    """Serialize full-grid workers on machines with limited memory."""
    with (DENSE/'compute.lock').open('a+b') as lock:
        lock.seek(0,2)
        if not lock.tell():lock.write(b'0');lock.flush()
        if os.name=='nt':
            import msvcrt,time
            while True:
                lock.seek(0)
                try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:time.sleep(1)
            try:yield
            finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(lock,fcntl.LOCK_UN)


def original_rows():
    return [r for r in json.loads((STUDY/'summary.json').read_text())
            if r['pv_share'] == REFERENCE_SHARE]


def folder_for(p):
    return DENSE / f'pvowner{p}pct'


def candidates(method):
    result = {r['battery_ownership']: location(REFERENCE_SHARE, r['battery_ownership'], method)
              for r in original_rows() if r['method'] == method}
    for p in GRID:
        path = folder_for(p)/method
        if (folder_for(p)/'complete.json').exists():
            result[p] = path
    return result


def bracket(method, p):
    available = candidates(method)
    lower = max((q for q in available if q <= p), default=min(available))
    upper = min((q for q in available if q >= p), default=max(available))
    if lower == upper:
        return [(1., lower, available[lower])]
    a = (p-lower)/(upper-lower)
    return [(1-a, lower, available[lower]), (a, upper, available[upper])]


def initialize():
    DENSE.mkdir(parents=True,exist_ok=True)
    law = DENSE/'initial_distributions.csv'
    if not law.exists():shutil.copyfile(REFERENCE/'initial_distributions.csv', law)
    marker = DENSE/'marker_coordinates.json'
    expected = [r for r in original_rows() if r['battery_ownership'] in MARKERS
                and r['method'] in CURVE_METHODS]
    if marker.exists():
        assert json.loads(marker.read_text()) == expected, 'Published marker coordinates changed'
    else:marker.write_text(json.dumps(expected, indent=2))
    design = dict(pv_share=REFERENCE_SHARE, ownership_grid=GRID, marker_ownership=MARKERS,
                  methods=CURVE_METHODS, weight_factor=FACTOR, exchange_numerator=SCALE,
                  tou_shift=TOU_SHIFT, curves='Straight segments between certified solutions at each 5% increment',
                  warm_starts='Interpolation is used only for initialization; every new point is solved and certified',
                  **configuration())
    (DENSE/'design.json').write_text(json.dumps(design, indent=2))


def operator(folder):
    op = GrowthOperator(n=288)
    op.retain_sensitivity = False
    op.centrality_tolerance = 1e-6
    op.balance_tolerance = 1e-13
    baseline = np.loadtxt(folder/'households_production/baseline.csv', delimiter=',')
    reference = np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv', delimiter=',')
    op.op.reference += op.op.weights[:, None]*op.S*(baseline-reference)
    return op


def export_response(folder, method, response, dispatch, op, signal, E, P, cert=None):
    export(folder, method, response, dispatch, op, signal, E, P, cert)
    np.savez_compressed(folder/method/'dispatch_state.npz',
                        **{key: dispatch[key] for key in STATE_KEYS})


def solve(p):
    if p in MARKERS:return
    folder = folder_for(p)
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        assert json.loads((folder/'complete.json').read_text())['passed']
        return
    if not (folder/'baseline').exists():
        shutil.copytree(REFERENCE/'pvowner25pct/baseline', folder/'baseline')
    published = next((r for r in original_rows() if r['battery_ownership']==p and r['method']=='mfg'), None)
    if published and not (folder/'mfg').exists():
        shutil.copytree(location(REFERENCE_SHARE,p,'mfg'), folder/'mfg')
    worker = None
    try:
        worker = Worker(folder/'households_production', p/100, np.linspace(0,24,289),
                        pv_share=REFERENCE_SHARE, initial_distribution=DENSE/'initial_distributions.csv',
                        exchange_scale=gamma_config(REFERENCE_SHARE,p))
        E,P,owner,scale = worker.config
        assert abs(scale-gamma_config(REFERENCE_SHARE,p))<1e-12
        op = operator(folder)
        if not (folder/'mfg/summary.csv').exists():
            target = folder/'mfg';target.mkdir(exist_ok=True)
            seeds = bracket('mfg',p)
            price = sum(w*np.load(path/'solution.npz')['price'] for w,_,path in seeds)
            q = sum(w*np.load(path/'solution.npz')['q'] for w,_,path in seeds)
            warm = [(w,np.load(path/'dispatch_warm.npz')) for w,_,path in seeds
                    if (path/'dispatch_warm.npz').exists()]
            if len(warm)==len(seeds):
                op.previous = dict(v=sum(w*point['v'] for w,point in warm),b=op.rhs(q,worker.baseline))
            if p < 50:
                try:r,d,cert = equilibrium(worker,op,'mfg',target,maxiter=30,initial_signal=price,relaxation=.5)
                except (RuntimeError,ValueError):
                    from mfg_coupled_newton import equilibrium_coupled
                    r,d,cert = equilibrium_coupled(worker,op,target,price,maxiter=60)
            else:
                from mfg_coupled_newton import equilibrium_coupled
                if not (target/'coupled_checkpoint.npz').exists() and op.previous is not None:
                    np.savez_compressed(target/'coupled_checkpoint.npz',price=price,q=q,
                                        dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
                r,d,cert = equilibrium_coupled(worker,op,target,price,maxiter=60)
            export_response(folder,'mfg',r,d,op,d['price'],E,P,cert)
            np.savez_compressed(target/'dispatch_warm.npz',v=op.previous['v'],b=op.previous['b'])
        if not (folder/'tou/summary.csv').exists():
            op.newton_iteration_limit=500;op.native_iteration_limit=1500
            warm=folder/'mfg/dispatch_warm.npz'
            if warm.exists():
                point=np.load(warm);op.previous={k:point[k] for k in ('v','b')}
            tariff=tou_tariff(op.edges)
            r=worker.response(tariff)
            d=op.solve(r['q'],worker.baseline)
            export_response(folder,'tou',r,d,op,tariff,E,P)
        # A fresh, feasible policy at the nearby VPP signal seeds its policy hull.
        if not (folder/'vpp/adoption_certificate.json').exists():
            anchors=bracket('vpp',p)
            signal=sum(w*np.load(path/'solution.npz')['signal'] for w,_,path in anchors)
            response=worker.response(signal)
            probes=folder/'vpp_probe_households';probes.mkdir(exist_ok=True)
            for name in ('request','response','full_response','checks'):
                filename=f'{name}_{response["id"]}.csv.gz'
                shutil.copyfile(worker.folder/filename,probes/filename)
    finally:
        if worker:worker.close()
    op=None;gc.collect()
    if not (folder/'vpp/adoption_certificate.json').exists():
        # The case already owns its process; reuse it rather than holding a
        # second Python scientific environment in memory during the VPP solve.
        from vpp_hull import main as solve_vpp
        arguments=sys.argv
        try:
            sys.argv=[str(HERE/'vpp_hull.py'),'--solar',f'{100*REFERENCE_SHARE:.16g}',
                      '--pct',str(p),'--case-dir',str(folder)]
            solve_vpp()
        finally:
            sys.argv=arguments
            gc.collect()
    from bess_common_cost import solve_case as solve_bess
    bess=folder/'bess';bess.mkdir(exist_ok=True)
    if not (bess/'checkpoint.npz').exists():
        u=sum(w*np.load(path/'solution.npz')['u'] for w,_,path in bracket('bess',p))
        np.savez_compressed(bess/'checkpoint.npz',u=u)
    solve_bess(p,solar=100*REFERENCE_SHARE,case_dir=folder,lp_comparison=False)
    E,P,_,_=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    if not (folder/'bmp/summary.csv').exists():
        basefull=np.loadtxt(folder/'households_production/baseline_full.csv',delimiter=',')[:-1]
        np.savetxt(folder/'baseline_input.csv',np.c_[np.arange(1000)*.024,basefull],delimiter=',')
        subprocess.run([sys.executable,str(HERE/'solve_bmp_fixed_grid.py'),str(folder),str(E),str(P)],cwd=ROOT,check=True)
        a=loadcsv(folder/'bmp_qp.csv');power=a['power']
        full=np.c_[a['Q'],a['B_start'],a['B_end'],power,abs(power),.08*(power/P)**2+.003*abs(power)]
        q=average(a['Q'],a['hour']);op=operator(folder)
        baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
        d=op.solve(q,baseline)
        r=dict(q=q,full=full,local=float(.024*full[:,5].sum()),bellman=0.,mass=0.)
        export_response(folder,'bmp',r,d,op,np.zeros(288),E,P)
        shutil.copyfile(folder/'bmp_qp_diagnostics.json',folder/'bmp/bmp_qp_diagnostics.json')
    report=audit_case(p)
    (folder/'complete.json').write_text(json.dumps(dict(passed=True,ownership=p,checks=report),indent=2))
    print('DENSE CASE CERTIFIED',p,flush=True)


def audit_case(p):
    """Reconstruct storage, regional dispatch feasibility and physical costs."""
    folder=folder_for(p);base=loadcsv(folder/'baseline/trajectory.csv')
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    assert abs(config[3]-gamma_config(REFERENCE_SHARE,p))<1e-12
    checks=[]
    for method in CURVE_METHODS:
        dest=folder/method;a=loadcsv(dest/'trajectory.csv')
        raw=next(csv.DictReader((dest/'summary.csv').open()))
        r={k:float(v) for k,v in raw.items() if k not in ('method','converged')}
        assert abs(r['capacity_kwh']-config[0])<1e-9 and abs(r['power_kw']-config[1])<1e-9
        if method!='bess':
            assert r['bellman_error']<1e-8 and r['mass_error']<1e-8
            assert all(r[k]==value for k,value in dict(Nb=141,Nd=141,household_steps=1000,operator_steps=288).items())
        assert len(a)==1000 and max(abs(a['Q']-base['Q']-a['power']))<1e-9
        assert abs(a['B_start'][0])<1e-8
        assert max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-8
        assert min(a['B_start'])>-1e-8 and max(a['B_end'])<config[0]+1e-8
        assert max(abs(a['power']))<config[1]+1e-8
        assert abs(r['common_cost']-r['physical_cost']-.003*.024*sum(a['absolute_power']))<1e-9
        assert r['balance_error']<1e-8 and r['operator_stationarity']<1e-8 and r['reserve_margin_gw']>0
        if method in ('mfg','vpp'):
            cert=json.loads((dest/'summary.json').read_text())
            assert cert['converged'] and cert['fresh_hjb_gap']<1e-8
            if method=='mfg':assert cert['signal_residual']<1e-6
            else:
                adoption=json.loads((dest/'adoption_certificate.json').read_text())
                assert adoption['passed'] and all(probe['passed'] for probe in adoption['probe_checks'])
                derivative=json.loads((dest/'bill_derivative_check.json').read_text())
                assert derivative['passed'] and derivative['solution_sha256']==hashlib.sha256((dest/'solution.npz').read_bytes()).hexdigest()
        elif method=='bess':
            cert=json.loads((dest/'certificate.json').read_text())
            assert cert['passed'] and cert['linear_oracle_gap']<1e-8
        elif method=='bmp':
            qp=json.loads((dest/'bmp_qp_diagnostics.json').read_text())
            assert max(qp['primal_residual'],qp['dual_residual'],abs(qp['unscaled_primal_dual_gap']))<1e-8
        elif method=='tou':
            expected=core.average_saved(tou_tariff(np.linspace(0,24,289)),np.arange(288)/12,np.arange(1001)*.024)
            assert max(abs(a['signal']-expected))<1e-12
        q=average(a['Q'],a['hour'])
        if method=='bmp':
            shape=terms(q,average(base['Q'],base['hour']))['shape_stress']
            assert abs(qp['objective']-shape-.02*.024*sum(a['absolute_power']))<1e-8
        state=dest/('solution.npz' if method in ('mfg','vpp','bess') else 'dispatch_state.npz')
        sol=np.load(state)
        if 'q' in sol:assert max(abs(sol['q']-q))<1e-9
        supply=sol['hydro']+op.fixed+sol['wind']+sol['solar']+op.incidence@sol['flow']
        for k in range(op.nr):supply[k]+=sol['thermal'][op.plant_regions==k].sum(axis=0)
        balance=float(max(abs(supply-op.household_load(q,ref)).ravel()));assert balance<1e-8
        resource=np.vstack([sol['hydro'],sol['thermal']])
        assert np.min(resource-op.lower)>-1e-8 and np.max(resource-op.caps)<1e-8
        for name,available in [('wind',op.wind),('solar',op.solar)]:
            assert np.min(sol[name])>-1e-8 and np.max(sol[name]-available)<1e-8
        hourly=resource@op.hour_average.T;caps=op.caps@op.hour_average.T
        change=np.diff(np.c_[op.initial,hourly],axis=1);previous=np.c_[np.maximum(op.initial,caps[:,0]),caps[:,:-1]]
        assert np.max(change-op.up[:,None])<1e-8
        assert np.max(-change-np.maximum(op.down[:,None],previous-caps))<1e-8
        assert np.max(abs(sol['flow'])-op.flow_caps[:,None])<1e-8 and np.min(sol['reservoir'])>-1e-8
        reserve=float(np.min(np.minimum(op.caps-resource,op.up[:,None]*op.cfg['reserve_response_hours']).sum(axis=0)
                             -op.rho*op.household_load(q,ref).sum(axis=0)))
        assert reserve>0
        H=sol['hydro'];energy=H.sum(axis=1)*op.dt
        assert np.max(abs(sol['reservoir']-(op.S0[:,None]-np.cumsum(H,axis=1)*op.dt)))<1e-8
        cost=(np.sum(sol['thermal']*np.array(op.data['thermal_cost_brl_mwh'])[:,None])*op.dt+
              np.sum(.5*op.kappa*H*H/op.hcap)*op.dt+
              np.sum(op.a*energy+.5*op.beta/op.Smax*energy**2))/(1000*op.cfg['households']/1e6)
        error=abs(cost-r['physical_cost']);assert error<1e-8
        checks.append(dict(method=method,balance_error=balance,cost_error=error,reserve_margin_gw=reserve))
    costs={m:float(next(csv.DictReader((folder/m/'summary.csv').open()))['common_cost']) for m in CURVE_METHODS}
    assert costs['bess']<=min(costs['mfg'],costs['vpp'])+1e-8
    return checks


def collect():
    published=original_rows();baseline=next(r for r in published if r['method']=='baseline')
    bmp=next(r for r in published if r['method']=='bmp' and r['battery_ownership']==100)
    denominator=baseline['shape_stress']-bmp['shape_stress']
    rows=[]
    for p in GRID:
        for method in CURVE_METHODS:
            old=next((r for r in published if r['method']==method and r['battery_ownership']==p),None)
            if old:
                r=dict(old,recovery_percent=old['recovery_full_percent'])
            else:
                folder=folder_for(p)
                assert (folder/'complete.json').exists(),f'Missing certified {p}% case'
                raw=next(csv.DictReader((folder/method/'summary.csv').open()))
                r={k:(v if k in ('method','converged') else float(v)) for k,v in raw.items()}
                a=loadcsv(folder/method/'trajectory.csv');base=loadcsv(folder/'baseline/trajectory.csv')
                shape=terms(average(a['Q'],a['hour']),average(base['Q'],base['hour']))
                r.update(**shape,pv_share=REFERENCE_SHARE,battery_ownership=p,penetration_percent=p,
                         recovery_percent=100*(baseline['shape_stress']-shape['shape_stress'])/denominator)
            r.update(marker_visible=p in MARKERS)
            rows.append(r)
    assert len(rows)==100 and sum(r['marker_visible'] for r in rows)==25
    markers=json.loads((DENSE/'marker_coordinates.json').read_text())
    for old in markers:
        new=next(r for r in rows if r['method']==old['method'] and r['battery_ownership']==old['battery_ownership'])
        assert new['common_cost']==old['common_cost'] and new['recovery_percent']==old['recovery_full_percent']
    (DENSE/'curve_summary.json').write_text(json.dumps(rows,indent=2))
    savecsv(DENSE/'curve_coordinates.csv',[{k:r[k] for k in
        ('method','battery_ownership','common_cost','recovery_percent','marker_visible')} for r in rows])
    physical=[check for p in GRID if p not in MARKERS
              for check in json.loads((folder_for(p)/'complete.json').read_text())['checks']]
    mfg=[json.loads((folder_for(p)/'mfg/summary.json').read_text()) for p in GRID if p not in MARKERS]
    vpp=[json.loads((folder_for(p)/'vpp/adoption_certificate.json').read_text()) for p in GRID if p not in MARKERS]
    bess=[json.loads((folder_for(p)/'bess/certificate.json').read_text()) for p in GRID if p not in MARKERS]
    (DENSE/'validation.json').write_text(json.dumps(dict(passed=True,curve_points=100,visible_method_markers=25,
        original_marker_coordinates_unchanged=True,ownership_grid=GRID,weight_factor=FACTOR,tou_shift=TOU_SHIFT,
        additional_method_results=73,additional_ownership_cases=15,physical_method_checks=len(physical),
        max_balance_error=max(c['balance_error'] for c in physical),max_reconstructed_cost_error=max(c['cost_error'] for c in physical),
        max_mfg_price_residual=max(c['signal_residual'] for c in mfg),max_vpp_oracle_gap=max(c['first_order_gap'] for c in vpp),
        max_bess_oracle_gap=max(c['linear_oracle_gap'] for c in bess)),indent=2))
    return rows


def render(rows):
    from plot_cost import plot_cost
    from analyze import COL,LAB
    markers=[dict(r,recovery_percent=r['recovery_full_percent']) for r in original_rows()
             if r['battery_ownership'] in MARKERS]
    plot_cost(markers,DENSE,COL,LAB,figsize=(8.3,4.25),compact_legend=True,
              detail_panel=True,curve_rows=rows)


def main():
    global DENSE
    parser=argparse.ArgumentParser()
    parser.add_argument('--pct',type=int,choices=GRID)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--audit',action='store_true',help='Independently recheck all additional trajectories and certificates.')
    parser.add_argument('--directory',type=Path,default=DENSE,
                        help='Use a new directory to recompute the extra curve points from supplied warm starts.')
    args=parser.parse_args()
    DENSE=args.directory.resolve()
    initialize()
    if args.audit:
        for p in GRID:
            if p not in MARKERS:audit_case(p)
        render(collect());return
    if args.collect:render(collect());return
    if args.pct is not None:
        if args.workers==1:
            with compute_lock():solve(args.pct)
        else:solve(args.pct)
        return
    logs=DENSE/'logs';logs.mkdir(exist_ok=True)
    missing=[p for p in GRID if p not in MARKERS and not (folder_for(p)/'complete.json').exists()]
    state={}
    def launch(p):
        with (logs/f'ownership{p:03d}.log').open('a') as output:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__)),'--pct',str(p),'--directory',str(DENSE),
                                   '--workers',str(args.workers)],cwd=ROOT,
                                  stdout=output,stderr=subprocess.STDOUT)
        return result.returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(launch,p):p for p in missing}
        for future in as_completed(futures):
            p=futures[future];state[str(p)]=dict(returncode=future.result(),complete=(folder_for(p)/'complete.json').exists())
            (DENSE/'progress.json').write_text(json.dumps(state,indent=2))
            print('DENSE CASE FINISHED',p,state[str(p)],flush=True)
    assert all(r['returncode']==0 for r in state.values()),'Some cases need resuming; see logs/'
    render(collect())
    print('All 100 curve points certified; the original 25 method markers are unchanged.',flush=True)


if __name__=='__main__':main()
