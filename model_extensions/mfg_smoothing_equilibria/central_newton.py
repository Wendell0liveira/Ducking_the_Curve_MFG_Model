"""Analytic Bellman/adjoint directional derivatives polish stalled BESS roots."""
import argparse,csv,json,shutil
import central_continuation as cc
base=cc.base;np=cc.np;ROOT=cc.ROOT
from scipy.sparse.linalg import LinearOperator,cg

def jvp(worker,r,v):
    np.savetxt(worker.folder/'jvp_direction.csv',v,delimiter=',')
    worker.proc.stdin.write(f'JVP {r["id"]}\n');worker.proc.stdin.flush();worker.wait(f'JVP {r["id"]}')
    return np.loadtxt(worker.folder/'jvp_response.csv',delimiter=',')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='100,25');a=ap.parse_args()
    out=ROOT/'results/simulations/operator_penetration_smoothing200_20261101';op=cc.RegularizedOperator(out/'inputs')
    for pct in map(int,a.penetrations.split(',')):
        folder=out/f'pvowner{pct}pct';E=.4514143095272578*pct/100;P=E/2
        baseline=np.loadtxt(folder/'central_households/baseline.csv',delimiter=',')
        oldfolder=folder/'central_households'
        worker=cc.CentralWorker(folder/'central_households_precise',baseline,E,P)
        try:
            candidates=[]
            for path in sorted(oldfolder.glob('request_*.csv'),key=lambda p:int(p.stem.split('_')[1]),reverse=True)[:12]:
                i=int(path.stem.split('_')[1])
                if not (oldfolder/f'response_{i}/summary.csv').exists():continue
                price=np.loadtxt(path,delimiter=',');q=np.loadtxt(oldfolder/f'response_{i}/aggregate.csv',delimiter=',')[:,0]
                try:d=op.solve(q);candidates.append((max(abs(d['price']-price)),price))
                except ValueError:pass
            _,p=min(candidates,key=lambda x:x[0]);r=worker.response(p);rng=np.random.default_rng(440);v=rng.normal(size=1000);w=rng.normal(size=1000)
            av=jvp(worker,r,v);aw=jvp(worker,r,w);sym=abs(np.dot(v,aw)-np.dot(w,av))/max(1.,abs(np.dot(v,aw)),abs(np.dot(w,av)))
            errors=[]
            for h in [1e-7,1e-8,1e-9]:
                plus=worker.response(p+h*v);minus=worker.response(p-h*v);fd=(plus['q']-minus['q'])/(2*h)
                errors.append(dict(step=h,error=float(np.linalg.norm(fd-av)/max(1.,np.linalg.norm(av)))))
            error=min(x['error'] for x in errors)
            checks=dict(relative_jvp_error=error,finite_difference_steps=errors,weighted_symmetry_error=float(sym),negative_quadratic_form=float(v@av))
            print('JVP CHECK',pct,checks,flush=True);assert error<1e-4 and sym<1e-7 and v@av<=1e-8
            (folder/'central_jvp_checks.json').write_text(json.dumps(checks,indent=2));history=[]
            for it in range(1,25):
                r=worker.response(p);d=op.solve(r['q']);f=d['price']-p;res=float(max(abs(f)))
                history.append(dict(iteration=it,unrelaxed_price_residual_brl_kwh=res));print('NEWTON',pct,history[-1],flush=True)
                if res<1e-6:
                    oracle=worker.response(d['price']);gap=r['local']-oracle['local']+op.dt@(d['price']*(r['q']-oracle['q']))
                    assert -1e-8<gap<1e-8
                    target=folder/'central_scale_200'
                    np.savez_compressed(target/'equilibrium.npz',aggregate=r['a'],signal=p,price=d['price'])
                    if not (target/'history_anderson.csv').exists():shutil.copyfile(target/'history.csv',target/'history_anderson.csv')
                    base.savecsv(target/'history.csv',history)
                    (target/'summary.json').write_text(json.dumps(dict(residual=res,regret=gap,iterations=it,algorithm='Newton with checked analytic Bellman-adjoint JVP; after Anderson continuation')))
                    break
                A=d['A'];b=d['b'];denom=d['denom'];ab=A*b
                def invH(v):return A*v-ab*(op.dt@(ab*v))/(denom+op.dt@(A*b*b))
                def matvec(v):return invH(v)-jvp(worker,r,v)
                mat=LinearOperator((1000,1000),matvec=matvec,dtype=float)
                pre=LinearOperator((1000,1000),matvec=lambda v:v/(A+P*P/.16),dtype=float)
                step,info=cg(mat,invH(f),rtol=1e-10,atol=1e-17,maxiter=400,M=pre)
                print('CG',pct,it,info,'step',max(abs(step)),flush=True)
                for exponent in range(15):
                    trial=p+step*2**(-exponent);tr=worker.response(trial)
                    try:td=op.solve(tr['q']);nr=float(max(abs(td['price']-trial)))
                    except ValueError:nr=np.inf
                    if nr<res*(1-1e-4*2**(-exponent)) or nr<1e-6:p=trial;break
                else:raise RuntimeError(f'Newton line search stalled at {res}')
            else:raise RuntimeError('Newton did not converge')
        finally:worker.close()
if __name__=='__main__':main()
