"""Minimize the actual VPP objective over fresh Bellman policies.

Envelope theorem: d(F(p)+B(Q(p)))/dp = DQ(p)^T Delta (Lambda-p).
The adjoint response derivative is Delta-self-adjoint. Every trial is feasible;
an independent fresh-HJB gap, not the composed gradient, certifies completion.
"""
import argparse,csv,json,time
from pathlib import Path
import run as base
from vpp_newton import jvp,bill_hessian
from scipy.optimize import minimize
np=base.np

class Certified(Exception):pass

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='25');args=ap.parse_args()
    root=base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root
    for pct in map(int,args.penetrations.split(',')):
        folder=root/f'pvowner{pct}pct';old=folder/'vpp_solver';target=folder/'vpp_polish';target.mkdir(exist_ok=True)
        op=base.RegularizedOperator(root/'inputs',warm_start=True)
        Q=np.loadtxt(old/'columns_q.csv',delimiter=',',ndmin=2);F=np.loadtxt(old/'columns_local.csv',delimiter=',',ndmin=1)
        signals=np.loadtxt(old/'policy_signals.csv',delimiter=',',ndmin=2);weights=np.loadtxt(old/'policy_weights.csv',delimiter=',',ndmin=1)
        active=np.where(weights>1e-8)[0];best=min(active,key=lambda j:F[j]+op.solve(Q[:,j])['bill'])
        start=signals[:,best];reference=float(F[:len(weights)]@weights+op.solve(Q[:,:len(weights)]@weights)['bill'])
        if (target/'best_signal.csv').exists():start=np.loadtxt(target/'best_signal.csv',delimiter=',')
        print('POLISH START',pct,'policy',int(best),'mixture reference',reference,flush=True)
        worker=base.Worker(folder/'vpp_polish_households',pct/100,jvp=True)
        history=[];cache={};best_obj=np.inf;calls=0;iteration=0
        try:
            def fg(p):
                nonlocal best_obj,calls,cache
                if 'p' in cache and np.array_equal(cache['p'],p):return cache['obj'],cache['grad']
                started=time.time();r=worker.response(p,fresh=True);d=op.solve(r['q']);obj=float(r['local']+d['bill'])
                grad=op.dt*jvp(worker,r,d['signal']-p)
                cache=dict(p=p.copy(),r=r,d=d,obj=obj,grad=grad);calls+=1
                if obj<best_obj:
                    best_obj=obj;np.savetxt(target/'best_signal.csv',p,delimiter=',')
                print('FG',pct,calls,'objective',obj,'gradient',max(abs(grad)),'seconds',time.time()-started,flush=True)
                return obj,grad
            def certify():
                fg(cache['p']);r=cache['r'];d=cache['d'];oracle=worker.response(d['signal'])
                gap=float(r['local']-oracle['local']+op.dt@(d['signal']*(r['q']-oracle['q'])))
                row=dict(iteration=iteration,objective=cache['obj'],gap=gap,gradient=float(max(abs(cache['grad']))),evaluations=calls)
                history.append(row);base.savecsv(target/'history.csv',history);print('POLISH CHECK',pct,row,flush=True)
                if -1e-9<=gap<=1e-8 and cache['obj']<=reference+1e-9:
                    np.savez_compressed(target/'solution.npz',signal=cache['p'],market_price=d['price'],coordinator_signal=d['signal'],aggregate=r['a'])
                    (target/'summary.json').write_text(json.dumps(dict(converged=True,first_order_gap=gap,objective=cache['obj'],reference_objective=reference,response_id=r['id'],oracle_id=oracle['id'],iterations=iteration,evaluations=calls,algorithm='L-BFGS policy refinement with checked Bellman-adjoint gradient; independent fresh-HJB gap'),indent=2))
                    raise Certified()
            def callback(p):
                nonlocal iteration
                iteration+=1;fg(p)
                if iteration%5==0 or max(abs(cache['grad']))<1e-8:certify()
            for stage in range(10):
                p0=start.copy();fg(p0)
                L=sum(t['share']/t['gamma'] for t in worker.types if t['P']>0)
                H=bill_hessian(op,cache['r']['q'],cache['d'])
                scale=np.clip(1/np.sqrt(op.dt*(L+L*L*np.abs(np.diag(H)))),1e-5,20.)
                print('PRECONDITION',pct,stage,'scale',min(scale),max(scale),flush=True)
                def scaled(x):
                    value,gradient=fg(p0+scale*x);return value,scale*gradient
                result=minimize(scaled,np.zeros(1000),jac=True,method='L-BFGS-B',callback=lambda x:callback(p0+scale*x),
                    options=dict(maxiter=35,maxfun=250,maxls=25,ftol=1e-16,gtol=1e-12,maxcor=25))
                fg(p0+scale*result.x);certify();start=np.loadtxt(target/'best_signal.csv',delimiter=',')
                print('STAGE END',pct,stage,result.message,flush=True)
            raise RuntimeError(f'Uncertified optimizer exit: {result.message}')
        except Certified:print('POLISH CONVERGED',pct,flush=True)
        finally:worker.close()
if __name__=='__main__':main()
