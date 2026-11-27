"""Fresh baseline dispatches, BMP QPs and BESS stationarity solves for paper 0.70."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from paper_weight70 import *
from run_all import export
from bess_common_cost import solve_case as solve_bess
from concurrent.futures import ThreadPoolExecutor,as_completed


def baselines():
    records=[]
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    for s in SOLARS:
        folder=case_dir(s,25)
        baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
        full=np.loadtxt(folder/'households_production/baseline_full.csv',delimiter=',')[:-1]
        op=GrowthOperator(n=288);op.retain_sensitivity=False
        op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
        op.op.reference+=op.op.weights[:,None]*op.S*(baseline-ref)
        d=op.solve(baseline,baseline)
        a=np.zeros((1000,6));a[:,0]=full
        r=dict(q=baseline,full=a,local=0.,bellman=0.,mass=0.)
        export(folder,'baseline',r,d,op,d['price'],0.,0.)
        assert d['balance_error']<1e-8 and d['stationarity']<1e-8 and d['reserve_margin_gw']>0
        for ss,p in cases():
            if ss!=s or p==25:continue
            target=case_dir(s,p)
            other=np.loadtxt(target/'households_production/baseline_full.csv',delimiter=',')[:-1]
            assert max(abs(other-full))<1e-11
            shutil.copytree(folder/'baseline',target/'baseline',dirs_exist_ok=True)
        records.append(dict(pv_share=s,passed=True,common_cost=d['physical_cost'],
            balance_error=d['balance_error'],stationarity=d['stationarity'],
            interpretation='One fresh identical no-storage dispatch shared by the ownership cases'))
        print('FRESH BASELINE',s,flush=True)
    (STUDY/'fresh_baseline_checks.json').write_text(json.dumps(records,indent=2))


def _solve_case(s,p):
    folder=case_dir(s,p)
    assert folder.resolve().is_relative_to(STUDY.resolve())
    marker=folder/'benchmarks_refreshed.json'
    if marker.exists():
        assert json.loads(marker.read_text())['passed'];return
    scratch=folder/'benchmark_refresh';scratch.mkdir(exist_ok=True)
    for method in ['baseline','mfg','vpp']:
        dest=scratch/method;dest.mkdir(exist_ok=True)
        for name in ['trajectory.csv','summary.csv']:
            shutil.copy2(folder/method/name,dest/name)
    fresh=scratch/'bess';fresh.mkdir(exist_ok=True)
    if not (fresh/'checkpoint.npz').exists():
        prior=np.load(folder/'bess/solution.npz')
        np.savez_compressed(fresh/'checkpoint.npz',u=prior['u'])
    solve_bess(p,solar=100*s,case_dir=scratch)
    cert=json.loads((fresh/'certificate.json').read_text())
    assert cert['passed'] and cert['linear_oracle_gap']<1e-8
    shutil.copytree(fresh,folder/'bess',dirs_exist_ok=True)
    # Re-solve the unchanged BMP shape problem on the full production grids.
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    basefull=np.loadtxt(folder/'households_production/baseline_full.csv',delimiter=',')[:-1]
    E,P,_,_=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    np.savetxt(folder/'baseline_input.csv',np.c_[np.arange(1000)*.024,basefull],delimiter=',')
    subprocess.run([sys.executable,str(HERE/'solve_bmp_fixed_grid.py'),str(folder),str(E),str(P)],cwd=ROOT,check=True)
    a=loadcsv(folder/'bmp_qp.csv');power=a['power']
    full=np.c_[a['Q'],a['B_start'],a['B_end'],power,abs(power),.08*(power/P)**2+.003*abs(power)]
    q=core.average_saved(a['Q'],a['hour'],np.linspace(0,24,289))
    op=GrowthOperator(n=288);op.retain_sensitivity=False
    op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
    d=op.solve(q,baseline)
    assert d['balance_error']<1e-8 and d['stationarity']<1e-8 and d['reserve_margin_gw']>0
    r=dict(q=q,full=full,local=float(.024*full[:,5].sum()),bellman=0.,mass=0.)
    export(folder,'bmp',r,d,op,np.zeros(288),E,P)
    shutil.copy2(folder/'bmp_qp_diagnostics.json',folder/'bmp/bmp_qp_diagnostics.json')
    qp=json.loads((folder/'bmp_qp_diagnostics.json').read_text())
    assert max(qp['primal_residual'],qp['dual_residual'],abs(qp['unscaled_primal_dual_gap']))<1e-8
    record=dict(passed=True,pv_share=s,battery_ownership=p,bess_fresh_oracle_gap=cert['linear_oracle_gap'],
        bmp_fresh_qp_gap=qp['unscaled_primal_dual_gap'],
        bess_trajectory_sha256=hashlib.sha256((folder/'bess/trajectory.csv').read_bytes()).hexdigest(),
        bmp_trajectory_sha256=hashlib.sha256((folder/'bmp/trajectory.csv').read_bytes()).hexdigest(),
        initialization='Prior objective-identical BESS controls used only as a warm start')
    marker.write_text(json.dumps(record,indent=2))
    print('FRESH BENCHMARKS CERTIFIED',100*s,p,flush=True)



def solve_case(s,p):
    import msvcrt,time
    folder=case_dir(s,p)
    with (folder/'benchmarks.lock').open('a+b') as lock:
        lock.seek(0,2)
        if not lock.tell():lock.write(b'0');lock.flush()
        while True:
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(1)
        try:_solve_case(s,p)
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--solar',type=float);parser.add_argument('--pct',type=int)
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--ready-only',action='store_true');args=parser.parse_args()
    if args.solar is not None:
        s=next(s for s in SOLARS if abs(100*s-args.solar)<1e-10);solve_case(s,args.pct);return
    if not args.ready_only and not (STUDY/'fresh_baseline_checks.json').exists():baselines()
    logs=STUDY/'benchmark_logs';logs.mkdir(exist_ok=True)
    selected=[(s,p) for s,p in cases() if full_case(s,p) and (not args.ready_only or (case_dir(s,p)/'weight70_complete.json').exists())]
    def task(case):
        s,p=case
        with (logs/f'pv{100*s:g}_battery{p}.log').open('a') as log:
            result=subprocess.run([sys.executable,'-u',__file__,'--solar',f'{100*s:.16g}','--pct',str(p)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        return case,result.returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(task,c):c for c in selected}
        failed=[]
        for future in as_completed(pending):
            case,code=future.result()
            if code:failed.append(case)
            print('BENCHMARK REFRESH',case,'failed' if code else 'complete',flush=True)
    assert not failed,failed
    records=[json.loads((case_dir(s,p)/'benchmarks_refreshed.json').read_text()) for s,p in selected]
    (STUDY/('ready_benchmark_checks.json' if args.ready_only else 'fresh_benchmark_checks.json')).write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
