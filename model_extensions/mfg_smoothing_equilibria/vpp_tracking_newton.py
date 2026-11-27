"""Safeguarded Newton refinement initialized by household-demand disaggregation."""
import argparse,csv,json,time
import run as base
from vpp_newton import jvp,bill_hessian
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import LinearOperator,gmres
np=base.np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetration',type=int,default=50);ap.add_argument('--seed',default='candidate.npz');ap.add_argument('--output',type=base.Path);ap.add_argument('--maxiter',type=int,default=60);args=ap.parse_args();pct=args.penetration
    root=args.output.resolve() if args.output else base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root;folder=root/f'pvowner{pct}pct'
    target=folder/'vpp_newton_tracking';target.mkdir(exist_ok=True)
    op=base.RegularizedOperator(root/'inputs',warm_start=True);cold=base.RegularizedOperator(root/'inputs')
    seed=np.load(folder/'vpp_tracking'/args.seed);p=seed['signal'].copy()
    if (target/'last_signal.csv').exists():p=np.loadtxt(target/'last_signal.csv',delimiter=',')
    source=folder/'vpp_solver';Q=np.loadtxt(source/'columns_q.csv',delimiter=',',ndmin=2);F=np.loadtxt(source/'columns_local.csv',delimiter=',',ndmin=1);w=np.loadtxt(source/'weights.csv',delimiter=',',ndmin=1)
    Q=Q[:,:len(w)];F=F[:len(w)];reference=float(F@w+cold.solve(Q@w)['bill'])
    worker=base.Worker(folder/'vpp_newton_tracking_households',pct/100,jvp=True)
    history=list(csv.DictReader((target/'history.csv').open())) if (target/'history.csv').exists() else []
    # last_signal is the last certification checkpoint, before its trial step.
    # Re-evaluate that checkpoint on resume without counting it twice.
    counter=int(history[-1]['iteration'])-1 if history else 0
    if history:history=history[:-1]
    L=sum(t['share']/t['gamma'] for t in worker.types if t['P']>0)
    try:
        for iteration in range(counter+1,counter+args.maxiter+1):
            r=worker.response(p,fresh=True);d=cold.solve(r['q']);f=d['signal']-p;objective=float(r['local']+d['bill'])
            oracle=worker.response(d['signal']);gap=float(r['local']-oracle['local']+op.dt@(d['signal']*(r['q']-oracle['q'])))
            upper=gap+2*oracle['bellman_weighted']
            row=dict(iteration=iteration,objective=objective,gap=gap,gap_upper=upper,signal_residual=float(max(abs(f))))
            history.append(row);base.savecsv(target/'history.csv',history);np.savetxt(target/'last_signal.csv',p,delimiter=',')
            print('TRACKING NEWTON',pct,row,'reference',reference,flush=True)
            if -1e-9<=gap and upper<=1e-8 and objective<=reference+1e-9:
                np.savez_compressed(target/'solution.npz',signal=p,market_price=d['price'],coordinator_signal=d['signal'],aggregate=r['a'])
                (target/'summary.json').write_text(json.dumps(dict(converged=True,first_order_gap=gap,gap_upper=upper,objective=objective,reference_objective=reference,response_id=r['id'],oracle_id=oracle['id'],iterations=iteration,algorithm='Safeguarded Newton from household-demand disaggregation; exact fresh-HJB gap'),indent=2))
                print('TRACKING NEWTON CONVERGED',pct,flush=True);break
            r=worker.response(p,fresh=True)
            H=bill_hessian(op,r['q'],d)
            mat=LinearOperator((1000,1000),matvec=lambda v:v-H@jvp(worker,r,v),dtype=float)
            factor=lu_factor(np.eye(1000)+L*H);pre=LinearOperator((1000,1000),matvec=lambda v:lu_solve(factor,v),dtype=float)
            calls=[];started=time.time()
            step,info=gmres(mat,f,M=pre,rtol=5e-3,atol=1e-10,restart=20,maxiter=5,callback=lambda x:calls.append(float(x)),callback_type='pr_norm')
            js=jvp(worker,r,step);slope=float(op.dt@(f*js))
            linear_error=float(np.linalg.norm(step-H@js-f)/max(1e-16,np.linalg.norm(f)))
            if not np.isfinite(slope) or slope>=0:
                gradient=op.dt*jvp(worker,r,f)
                scaling=op.dt*(L+L*L*np.abs(np.diag(H)))
                step=-gradient/np.maximum(1e-6,scaling);slope=float(gradient@step)
                print('DESCENT FALLBACK',pct,iteration,slope,flush=True)
            print('NEWTON DIRECTION',pct,iteration,info,len(calls),'linear_error',linear_error,'slope',slope,'seconds',time.time()-started,flush=True)
            accepted=False
            for exponent in range(18):
                a=2.**(-exponent);trial=p+a*step;tr=worker.response(trial)
                try:td=op.solve(tr['q']);value=float(tr['local']+td['bill'])
                except (ValueError,RuntimeError,FloatingPointError):continue
                if value<=objective+1e-4*a*slope or (value<=objective+1e-12 and np.linalg.norm(td['signal']-trial)<.8*np.linalg.norm(f)):
                    p=trial;accepted=True;print('OBJECTIVE STEP',pct,iteration,exponent,value,flush=True);break
            if not accepted:raise RuntimeError('Safeguarded Newton line search stalled')
        else:raise RuntimeError('Safeguarded Newton limit')
    finally:worker.close()
if __name__=='__main__':main()
