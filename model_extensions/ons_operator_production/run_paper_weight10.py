"""Recompute the paper's complete published scenario union at 10% q^2 weight."""
from paper_weight10 import *
from run_all import export
from concurrent.futures import ThreadPoolExecutor,as_completed
import datetime,os


def solve_case(s,p):
    os.environ.setdefault('MFG_HOUSEHOLD_THREADS','4')
    folder=case_dir(s,p);folder.mkdir(parents=True,exist_ok=True)
    methods=['mfg','tou'] if full_case(s,p) else ['mfg']
    law=folder.parent/'initial_distributions.csv'
    if not law.exists():initial_law(s,law)
    # Reuse the already certified reference 25% case from the preceding task.
    prior=ROOT/'results/simulations/q2_equilibrium_10pct_20261110/population'
    if s==REFERENCE_SHARE and p==25:
        for name in ['households_production','mfg','tou','baseline']:
            if not (folder/name).exists():shutil.copytree(prior/name,folder/name)
    clone_method(s,p,'baseline')
    if full_case(s,p):
        for method in ['bess','bmp']:clone_method(s,p,method)
    if not all((folder/m/'summary.csv').exists() for m in ['baseline']+methods):
        op=(SmoothOperator if s==REFERENCE_SHARE else GrowthOperator)(n=288);op.retain_sensitivity=False;worker=None
        try:
            worker=Worker(folder/'households_production',p/100,op.edges,pv_share=s,
                initial_distribution=law,exchange_scale=gamma_config(s,p))
            E,P,owner,scale=worker.config
            assert abs(scale-gamma_config(s,p))<1e-12
            reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
            op.op.reference+=op.op.weights[:,None]*op.S*(worker.baseline-reference)
            baseline=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
            if not (folder/'baseline/summary.csv').exists():
                op.initial_dispatch=op.solve(worker.baseline,worker.baseline)
                zero=np.zeros((1000,6));zero[:,0]=baseline
                export(folder,'baseline',dict(q=worker.baseline,full=zero,local=0.,bellman=0.,mass=0.),
                    op.initial_dispatch,op,op.initial_dispatch['price'],0.,0.)
            if not (folder/'mfg/summary.csv').exists():
                target=folder/'mfg';seed=np.load(original_location(s,p,'mfg')/'solution.npz')['price']
                neighbors=[t for t in SOLARS if t!=s and (location(t,p,'mfg')/'summary.json').exists()]
                qseed=np.load(original_location(s,p,'mfg')/'solution.npz')['q'].copy()
                if neighbors:
                    t=min(neighbors,key=lambda t:abs(np.log(t/s)))
                    correction=np.load(location(t,p,'mfg')/'solution.npz')['price']-np.load(original_location(t,p,'mfg')/'solution.npz')['price']
                    seed=seed+correction*s/t
                    qseed+=(np.load(location(t,p,'mfg')/'solution.npz')['q']-
                        np.load(original_location(t,p,'mfg')/'solution.npz')['q'])*s/t
                    print('REDUCED-WEIGHT NEIGHBOR SEED',100*t,p,flush=True)
                if (target/'history.csv').exists():
                    history=list(csv.DictReader((target/'history.csv').open()))
                    if history:
                        best=min(history,key=lambda r:float(r['residual']))
                        request=worker.folder/f"request_{int(best['response_id'])}.csv.gz"
                        if request.exists():seed=np.loadtxt(request,delimiter=',')
                # Anderson acceleration first; safeguarded Newton remains a
                # fallback with exactly the same residual and oracle tests.
                try:
                    if p>=50:
                        from mfg_coupled_newton import equilibrium_coupled
                        target.mkdir(exist_ok=True)
                        if not (target/'coupled_checkpoint.npz').exists():
                            try:op.solve(qseed,worker.baseline)
                            except (RuntimeError,ValueError):
                                qseed=np.load(original_location(s,p,'mfg')/'solution.npz')['q']
                                op.previous=None;op.solve(qseed,worker.baseline)
                            np.savez_compressed(target/'coupled_checkpoint.npz',price=seed,q=qseed,
                                dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
                        r,d,cert=equilibrium_coupled(worker,op,target,seed,maxiter=60)
                    else:r,d,cert=equilibrium(worker,op,'mfg',target,maxiter=30,initial_signal=seed,relaxation=.5)
                except (RuntimeError,ValueError):
                    from mfg_coupled_newton import equilibrium_coupled
                    if (target/'history.csv').exists():
                        history=list(csv.DictReader((target/'history.csv').open()))
                        if history:
                            best=min(history,key=lambda row:float(row['residual']))
                            seed=np.loadtxt(worker.folder/f"request_{int(best['response_id'])}.csv.gz",delimiter=',')
                    target.mkdir(exist_ok=True)
                    if not (target/'coupled_checkpoint.npz').exists():
                        op.previous=None
                        try:op.solve(qseed,worker.baseline)
                        except (RuntimeError,ValueError):
                            qseed=np.load(original_location(s,p,'mfg')/'solution.npz')['q']
                            op.previous=None;op.solve(qseed,worker.baseline)
                        np.savez_compressed(target/'coupled_checkpoint.npz',price=seed,q=qseed,
                            dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
                    r,d,cert=equilibrium_coupled(worker,op,target,seed,maxiter=60)
                export(folder,'mfg',r,d,op,d['price'],E,P,cert)
                np.savez_compressed(target/'dispatch_warm.npz',v=op.previous['v'],b=op.previous['b'])
            if 'tou' in methods and not (folder/'tou/summary.csv').exists():
                op.newton_iteration_limit=500
                op.native_iteration_limit=1500
                tariff=core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45]),
                    np.array([0.,5+40/60,7.,17.,18.,21.,22.]),op.edges)
                r=worker.response(tariff)
                try:d=op.solve(r['q'],worker.baseline)
                except ValueError:
                    from tou_feasibility_weight10 import certify
                    certify(folder,r,tariff,op)
                else:export(folder,'tou',r,d,op,tariff,E,P)
        finally:
            if worker:worker.close()
    config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    assert abs(config[3]-gamma_config(s,p))<1e-12
    # The existing VPP hull solver reads the saved reduced scale and generates
    # new feasible policies; no original-weight policy costs are reused.
    if full_case(s,p) and not (folder/'vpp/adoption_certificate.json').exists():
        subprocess.run([sys.executable,'-u',str(HERE/'vpp_hull.py'),'--solar',f'{100*s:.16g}',
            '--pct',str(p),'--case-dir',str(folder)],cwd=ROOT,check=True)
    (folder/'weight10_complete.json').write_text(json.dumps(dict(passed=True,pv_share=s,
        battery_ownership=p,exchange_scale=config[3],weight_factor=FACTOR),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--solar',type=float);parser.add_argument('--pct',type=int)
    parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    save_provenance()
    if args.solar is not None:
        s=next(s for s in SOLARS if abs(100*s-args.solar)<1e-10)
        solve_case(s,args.pct);return
    selected=cases();priority=[(REFERENCE_SHARE,25),(REFERENCE_SHARE,100),(REFERENCE_SHARE,10),(.05,25),(.10,25),(.075,25)]
    ordered=priority+[c for c in selected if c not in priority]
    logs=STUDY/'logs';logs.mkdir(exist_ok=True);state={};environment=os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run_case(case):
        s,p=case;name=f'pv{100*s:g}_battery{p}'
        if (case_dir(s,p)/'weight10_complete.json').exists():return case,0
        with (logs/(name+'.log')).open('a') as log:
            for attempt in range(2):
                result=subprocess.run([sys.executable,'-u',str(Path(__file__)),'--solar',f'{100*s:.16g}',
                    '--pct',str(p)],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode==0:break
                print('RETRY FROM SAVED CHECKPOINT',name,attempt+1,file=log,flush=True)
        return case,result.returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_case,c):c for c in ordered}
        for task in as_completed(pending):
            (s,p),code=task.result();name=f'pv{100*s:g}_battery{p}';state[name]='complete' if code==0 else 'failed'
            report=dict(cases=state,complete=sum(v=='complete' for v in state.values()),total=len(selected),
                failed=[k for k,v in state.items() if v=='failed'],updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
            (STUDY/'status.json').write_text(json.dumps(report,indent=2));print(name,state[name],report['complete'],'/',len(selected),flush=True)
    assert not report['failed'],report['failed']


if __name__=='__main__':main()
