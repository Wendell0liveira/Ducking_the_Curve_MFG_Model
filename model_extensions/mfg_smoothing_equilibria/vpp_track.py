"""Generate a lower-penalty feasible policy near a current mixture's demand.

The convex household dual uses its exact gradient Q_target-Q(p). Its result
is only an extra candidate; the unmodified VPP objective and oracle gap decide
whether it is useful and whether the outer problem has converged.
"""
import argparse,json
from pathlib import Path
import run as base
from scipy.optimize import minimize
np=base.np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetration',type=int,required=True);ap.add_argument('--output',type=Path);args=ap.parse_args();pct=args.penetration
    root=args.output.resolve() if args.output else base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root;folder=root/f'pvowner{pct}pct'
    target=folder/'vpp_tracking';target.mkdir(exist_ok=True);source=folder/'vpp_solver'
    w=np.loadtxt(source/'policy_weights.csv',delimiter=',',ndmin=1);Q=np.loadtxt(source/'columns_q.csv',delimiter=',',ndmin=2)[:,:len(w)]
    F=np.loadtxt(source/'columns_local.csv',delimiter=',',ndmin=1)[:len(w)];q=Q@w;reference=float(F@w)
    op=base.RegularizedOperator(root/'inputs');p=op.solve(q)['signal']
    if (target/'candidate.npz').exists():
        p=np.load(target/'candidate.npz')['signal']
        import shutil,time
        prior=target/f'previous_{int(time.time())}';prior.mkdir()
        for name in ['candidate.npz','summary.json']:shutil.copy2(target/name,prior/name)
    worker=base.Worker(folder/'vpp_tracking_households',pct/100);count=0;cache={}
    try:
        def fg(price):
            nonlocal count,cache
            if 'p' in cache and np.array_equal(price,cache['p']):return cache['value'],cache['grad']
            r=worker.response(price);value=float(op.dt@(price*(q-r['q']))-r['local']);grad=op.dt*(q-r['q']);count+=1
            cache=dict(p=price.copy(),r=r,value=value,grad=grad)
            print('TRACK',pct,count,'load_error',max(abs(q-r['q'])),'local',r['local'],'reference',reference,flush=True)
            return value,grad
        result=minimize(fg,p,jac=True,method='L-BFGS-B',options=dict(maxiter=100,maxfun=180,ftol=1e-15,gtol=1e-11,maxcor=35))
        fg(result.x);r=cache['r']
        np.savez_compressed(target/'candidate.npz',signal=result.x,aggregate=r['a'],target_q=q)
        (target/'summary.json').write_text(json.dumps(dict(local_cost=r['local'],reference_local_cost=reference,
            load_error=float(max(abs(q-r['q']))),dual_objective=cache['value'],response_id=r['id'],evaluations=count,message=str(result.message)),indent=2))
        print('TRACKING CANDIDATE SAVED',pct,flush=True)
    finally:worker.close()
if __name__=='__main__':main()
