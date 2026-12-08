"""Optional coupled q/signal Newton proposals; reported VPP tests are unchanged."""
from mfg_newton import jvp,LinearOperator,gmres,lu_factor,lu_solve,np


def propose(worker,op,q,signal,baseline,local,iteration,*,max_steps=16,scaled_merit=False):
    q0=q.copy();q=q.copy();p=signal.copy()
    initial=op.solve(q,baseline)
    value=float(local+initial['bill'])
    incumbent={k:v.copy() for k,v in op.previous.items()}
    owner,exchange=worker.config[2:]
    L=max(float(owner*(np.array([.3481,.3866,.2653])@np.array([2.9946,5.2089,11.9278])**2)/exchange),1e-12)
    retained=False;r=None
    try:
        for step in range(1,max_steps+1):
            d=op.solve(q,baseline)
            r=worker.response(p,hold=True)
            f1=r['q']-q;f2=d['signal']-p
            merit=max(float(max(abs(f1)))/L,float(max(abs(f2))))
            print('VPP COUPLED INITIALIZER',iteration,step,merit,float(max(abs(f1))),float(max(abs(f2))),flush=True)
            if merit<1e-6:break
            unscaled_merit=merit
            H=op.bill_hessian(np.eye(op.n),q)/op.dt;H=(H+H.T)/2
            price_scale=np.sqrt(np.maximum(1.,L*np.sum(abs(H),axis=1))) if scaled_merit else 1.
            merit=max(float(max(abs(f1)))/L,float(max(abs(f2)/price_scale)))
            factor=lu_factor(np.eye(op.n)+L*H)
            pre=lambda v:lu_solve(factor,v)
            matrix=LinearOperator((op.n,op.n),matvec=lambda v:pre(v)-H@jvp(worker,r,pre(v)),dtype=float)
            rhs=f2+H@f1
            # H*f1 can be much larger than the original coupled residual.
            # Force the linear residual relative to the original equations,
            # rather than accepting a fixed percentage of the transformed RHS.
            forcing=min(1e-3,max(1e-10,.005*unscaled_merit/max(float(np.linalg.norm(rhs)),1e-12)))
            y,info=gmres(matrix,rhs,rtol=forcing,atol=1e-11,restart=32,maxiter=4)
            dp=pre(y);dq=f1+jvp(worker,r,dp)
            error=float(max(abs(dp-H@dq-f2))/max(1e-12,unscaled_merit))
            if not np.all(np.isfinite(dp)) or error>.05:break
            before={k:v.copy() for k,v in op.previous.items()}
            inv,solve=op.cost_factor
            db=op.D@dq;dv=inv*(op.A.T@solve(db))
            alpha=min(1.,.02/max(float(max(abs(dq))),1e-20),10./max(float(max(abs(dp))),1e-20))
            moved=False
            for attempt in range(9):
                if alpha<1e-9:break
                trialq=q+alpha*dq;trialp=p+alpha*dp
                # The tangent predictor preserves the affine dispatch balances;
                # the ordinary operator solve still corrects its full KKT system.
                predictor=before['v']+alpha*dv
                interior=bool(np.all(predictor>0) and np.all(predictor[:op.nv]<1))
                op.previous=(dict(v=predictor,b=before['b']+alpha*db) if interior else
                             {k:v.copy() for k,v in before.items()})
                try:
                    trial=op.solve(trialq,baseline)
                    response=worker.response(trialp)
                    trial_merit=max(float(max(abs(response['q']-trialq)))/L,
                                    float(max(abs(trial['signal']-trialp)/price_scale)))
                except (RuntimeError,ValueError):
                    op.previous={k:v.copy() for k,v in before.items()};alpha*=.5;continue
                if trial_merit<merit*(1-1e-3*alpha) or trial_merit<1e-6:
                    q=trialq;p=trialp;r=response;moved=True
                    print('VPP COUPLED INITIALIZER STEP',iteration,step,alpha,trial_merit,error,flush=True)
                    break
                op.previous={k:v.copy() for k,v in before.items()};alpha*=.5
            if not moved:break
        if r is not None:
            actual=op.solve(r['q'],baseline)
            candidate_value=float(r['local']+actual['bill'])
            print('VPP COUPLED INITIALIZER OBJECTIVE',iteration,candidate_value,value,flush=True)
            if candidate_value<value-1e-11:
                retained=True
                return dict(**r,signal=p.copy(),repriced_objective=candidate_value)
            if scaled_merit:
                descent=r['local']-local+op.dt*initial['signal']@(r['q']-q0)
                if descent < -1e-10:
                    return dict(**r,signal=p.copy(),repriced_objective=candidate_value)
        return None
    finally:
        if not retained:op.previous=incumbent
