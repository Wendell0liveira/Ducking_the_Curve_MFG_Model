"""Polish pure-policy VPP stationarity using checked Bellman/dispatch derivatives.

The stopping criterion remains a fresh-HJB first-order gap, not a Newton step.
This script produces a separate candidate and never publishes on failure.
"""
import argparse,json,time
from pathlib import Path
import run as base
np=base.np
from scipy.special import expit
from scipy.sparse.linalg import LinearOperator,gmres
from scipy.linalg import lu_factor,lu_solve

def bill_hessian(op,q,r):
    costs=op.costs.copy();costs[0]=r['alpha']
    x,y,comp,m=op._supply(r['price'],costs)
    t=np.log(y/comp);den=op.mu+2*op.floor*np.cosh(t)
    dm=m*(1-2*y-2*op.floor*np.sinh(t)/den)/den
    A=m.sum(axis=1);b=m[:,0]/A;C=op.dt@(m[:,0]*(1-b))
    _,_,c=op.water(r['energy']);z=(r['energy']-op.knot)/op.width
    third=(op.b-op.a)*expit(z)*expit(-z)*(1-2*expit(z))/op.width**2+2*op.reserve_weight/(op.storage-r['energy'])**3
    k=c/(1+c*C);H=np.diag(1/A)+k*np.outer(b,op.dt*b)
    da=k*op.dt*b;DA=dm.sum(axis=1)[:,None]*H-np.outer(dm[:,0],da)
    DH=dm[:,0,None]*(H-da[None,:]);Db=(DH-b[:,None]*DA)/A[:,None]
    DC=op.dt@(DH*(1-2*b)[:,None]+b[:,None]**2*DA)
    DE=op.dt*b/(1+c*C);Dk=(third*DE-c*c*DC)/(1+c*C)**2
    S=op.dt@(b*q)
    result=2*H-q[:,None]*DA/A[:,None]**2+k*S*Db+np.outer(b,k*((op.dt*q)@Db)+S*Dk)
    return result

def jvp(worker,r,v):
    started=time.time()
    np.savetxt(worker.folder/'jvp_direction.csv',v,delimiter=',')
    worker.proc.stdin.write(f'JVP {r["id"]}\n');worker.proc.stdin.flush();worker.wait(f'JVP {r["id"]}')
    value=np.loadtxt(worker.folder/'jvp_response.csv',delimiter=',')
    worker.jvp_calls=getattr(worker,'jvp_calls',0)+1
    if worker.jvp_calls%5==0:print('JVP',worker.jvp_calls,'seconds',time.time()-started,flush=True)
    return value

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='25');ap.add_argument('--maxiter',type=int,default=40);args=ap.parse_args()
    root=base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root
    op=base.RegularizedOperator(root/'inputs',warm_start=True)
    for pct in map(int,args.penetrations.split(',')):
        folder=root/f'pvowner{pct}pct';target=folder/'vpp_newton';target.mkdir(exist_ok=True)
        old=folder/'vpp_solver';Q=np.loadtxt(old/'columns_q.csv',delimiter=',');weights=np.loadtxt(old/'policy_weights.csv',delimiter=',')
        p=op.solve(Q[:,:len(weights)]@weights)['signal']
        if (target/'last_signal.csv').exists():p=np.loadtxt(target/'last_signal.csv',delimiter=',')
        worker=base.Worker(folder/'vpp_newton_households',pct/100,jvp=True)
        history=[]
        try:
            r=worker.response(p,fresh=True);rng=np.random.default_rng(20261102);v=rng.normal(size=1000);w=rng.normal(size=1000)
            av=jvp(worker,r,v);aw=jvp(worker,r,w);sym=abs(v@aw-w@av)/max(1.,abs(v@aw),abs(w@av))
            fd=[]
            for h in [1e-6,1e-7]:
                rp=worker.response(p+h*v);rm=worker.response(p-h*v)
                fd.append(float(np.linalg.norm((rp['q']-rm['q'])/(2*h)-av)/max(1e-10,np.linalg.norm(av))))
            d=op.solve(r['q']);H=bill_hessian(op,r['q'],d);hsym=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H)))
            h=1e-8;hd=(op.solve(r['q']+h*v)['signal']-op.solve(r['q']-h*v)['signal'])/(2*h)
            herr=float(np.linalg.norm(hd-H@v)/max(1.,np.linalg.norm(H@v)))
            checks=dict(household_jvp_fd_errors=fd,household_symmetry_error=float(sym),household_quadratic_form=float(v@av),bill_hessian_fd_error=herr,bill_hessian_symmetry_error=hsym)
            (target/'derivative_checks.json').write_text(json.dumps(checks,indent=2));print('DERIVATIVE CHECKS',pct,checks,flush=True)
            assert min(fd)<2e-3 and sym<1e-7 and v@av<1e-8 and herr<1e-3 and hsym<1e-6
            L=sum(t['share']/t['gamma'] for t in worker.types if t['P']>0)
            for iteration in range(1,args.maxiter+1):
                started=time.time();r=worker.response(p,fresh=True);d=op.solve(r['q']);f=d['signal']-p
                residual=float(max(abs(f)));obj=float(r['local']+d['bill'])
                row=dict(iteration=iteration,objective=obj,signal_residual=residual,first_order_gap=None)
                # Strong convexity gives a conservative bound on best-response regret.
                bound=.5*L*float(op.dt@(f*f))
                if bound<1e-8 or residual<1e-5:
                    oracle=worker.response(d['signal']);gap=float(r['local']-oracle['local']+op.dt@(d['signal']*(r['q']-oracle['q'])))
                    row['first_order_gap']=gap
                    if -1e-9<=gap<=1e-8:
                        history.append(row);base.savecsv(target/'history.csv',history)
                        np.savez_compressed(target/'solution.npz',signal=p,market_price=d['price'],coordinator_signal=d['signal'],aggregate=r['a'])
                        (target/'summary.json').write_text(json.dumps(dict(converged=True,first_order_gap=gap,signal_residual=residual,objective=obj,response_id=r['id'],oracle_id=oracle['id'],iterations=iteration,algorithm='Newton with checked Bellman-adjoint and exact aggregate-bill derivatives'),indent=2))
                        print('VPP NEWTON CONVERGED',pct,row,flush=True);break
                    r=worker.response(p,fresh=True)
                history.append(row);base.savecsv(target/'history.csv',history);np.savetxt(target/'last_signal.csv',p,delimiter=',')
                print('NEWTON',pct,row,'gap_bound',bound,flush=True)
                H=bill_hessian(op,r['q'],d);mat=LinearOperator((1000,1000),matvec=lambda v:v-H@jvp(worker,r,v),dtype=float)
                factor=lu_factor(np.eye(1000)+L*H);pre=LinearOperator((1000,1000),matvec=lambda v:lu_solve(factor,v),dtype=float)
                calls=[]
                step,info=gmres(mat,f,M=pre,rtol=1e-3,atol=1e-10,restart=20,maxiter=1,callback=lambda x:calls.append(float(x)),callback_type='pr_norm')
                print('GMRES',pct,iteration,'info',info,'calls',len(calls),'step',max(abs(step)),'seconds',time.time()-started,flush=True)
                if not np.isfinite(step).all():raise RuntimeError('Nonfinite Newton direction')
                norm=np.linalg.norm(f)
                for exponent in range(12):
                    trial=p+2.**(-exponent)*step;tr=worker.response(trial)
                    try:td=op.solve(tr['q']);tf=td['signal']-trial;newnorm=np.linalg.norm(tf)
                    except ValueError:continue
                    if newnorm<(1-1e-4*2.**(-exponent))*norm:
                        p=trial;print('ACCEPT',pct,iteration,exponent,'newres',max(abs(tf)),flush=True);break
                else:raise RuntimeError('Newton line search stalled')
            else:raise RuntimeError('Newton iteration limit')
        finally:worker.close()
if __name__=='__main__':main()
