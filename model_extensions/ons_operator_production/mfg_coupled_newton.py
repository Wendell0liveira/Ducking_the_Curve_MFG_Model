"""Solve the same MFG equations jointly in aggregate demand and price.

Keeping both variables avoids amplifying the second-order household-response
error by the large dispatch Hessian near an operating constraint. Only the
original, repriced household response is eligible for final publication.
"""
from mfg_newton import *

def equilibrium_coupled(worker,op,folder,seed,maxiter=40,resume=True,verify_derivatives=True,
                        derivative_symmetry_tolerance=1e-7):
    folder.mkdir(exist_ok=True);p=np.asarray(seed).copy();q=None;history=[]
    owner,exchange=worker.config[2:]
    L=float(owner*(np.array([.3481,.3866,.2653])@np.array([2.9946,5.2089,11.9278])**2)/exchange)
    L=getattr(worker,'household_response_bound',L)
    checkpoint=folder/'coupled_checkpoint.npz'
    previous=checkpoint if checkpoint.exists() else folder/'newton_checkpoint.npz'
    if resume and previous.exists():
        cp=np.load(previous);p=cp['price'].copy()
        q=cp['q'].copy() if 'q' in cp.files else None
        op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
    old_retain=op.retain_sensitivity;op.retain_sensitivity=True
    def merit(f1,f2):return float(np.linalg.norm(np.r_[f1/L,f2]))
    accepted_response=None
    try:
        for iteration in range(1,maxiter+1):
            # The accepted trial already holds the exact Bellman policy
            # at this price and can supply the next directional derivatives.
            r=worker.response(p,hold=True) if accepted_response is None else accepted_response
            accepted_response=None
            if q is None:q=r['q'].copy()
            d=op.solve(q,worker.baseline);f1=r['q']-q;f2=d['price']-p
            norm=merit(f1,f2);residual=float(max(abs(f2)));mass=float(max(abs(f1)))
            row=dict(iteration=iteration,response_id=r['id'],price_residual=residual,
                demand_residual=mass,merit=norm,linear_residual=None,krylov_iterations=None)
            history.append(row);savecsv(folder/'coupled_history.csv',history)
            np.savez_compressed(checkpoint,price=p,q=q,dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            print('COUPLED MFG',folder.parent.name,iteration,residual,mass,flush=True)
            if residual<1e-6:
                # Reprice the actual household response, not the independent
                # demand iterate, before applying the production certificate.
                actual=op.solve(r['q'],worker.baseline)
                actual_residual=float(max(abs(actual['price']-p)))
                gap=None
                if actual_residual<1e-6:
                    fresh=worker.response(actual['price'])
                    gap=float(r['local']-fresh['local']+op.dt*actual['price']@(r['q']-fresh['q']))
                    assert gap>=-1e-8
                print('COUPLED ORIGINAL EQUATIONS',actual_residual,gap,flush=True)
                if actual_residual<1e-6 and gap<1e-8:
                    cert=dict(converged=True,iterations=iteration,signal_residual=actual_residual,
                        fresh_hjb_gap=max(0,gap),kind='convex potential equilibrium',global_optimality_claim=None,
                        algorithm='Newton-GMRES on coupled demand and price with Bellman-adjoint and full dispatch KKT derivatives',
                        dispatch_relative_newton_correction=actual['relative_newton_correction'],
                        local_cost=r['local'],bill=actual['bill'],objective=r['local']+actual['bill'],worker_response_id=r['id'])
                    np.savez_compressed(folder/'solution.npz',signal=p,price=actual['price'],q=r['q'],trajectory=r['trajectory'],
                        full=r['full'],baseline=worker.baseline,
                        **{key:actual[key] for key in ['hydro','thermal','wind','solar','flow','reservoir']})
                    (folder/'summary.json').write_text(json.dumps(cert,indent=2));return r,actual,cert
                if gap is not None:r=worker.response(p,hold=True)
                # A failed candidate check does not alter the coupled
                # equations. Restore their dispatch before forming derivatives.
                d=op.solve(q,worker.baseline)
            H=d['jacobian_action'](np.eye(op.n));d['jacobian_action']=None
            symmetry=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H)))
            if symmetry>=1e-7:
                old_centrality=getattr(op,'centrality_tolerance',np.inf)
                try:
                    op.centrality_tolerance=min(old_centrality,1e-6)
                    d=op.solve(q,worker.baseline)
                    H=d['jacobian_action'](np.eye(op.n));d['jacobian_action']=None
                    f2=d['price']-p
                    norm=merit(f1,f2)
                finally:
                    op.centrality_tolerance=old_centrality
                symmetry=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H)))
                print('COUPLED DISPATCH HESSIAN SYMMETRY',symmetry,flush=True)
                if symmetry>=derivative_symmetry_tolerance:
                    raise RuntimeError(f'Dispatch price derivative symmetry residual: {symmetry:.3g}')
            H=(H+H.T)/2
            if verify_derivatives and iteration==1 and not (folder/'coupled_dispatch_derivative_checks.json').exists():
                rng=np.random.default_rng(20261105);direction=rng.normal(size=op.n)
                predicted=H@direction;scale=max(1.,max(abs(predicted)))
                incumbent={key:value.copy() for key,value in op.previous.items()};errors=[]
                for magnitude in [1e-4,3e-5]:
                    eps=magnitude/scale
                    plus=op.solve(q+eps*direction,worker.baseline);plus['jacobian_action']=None
                    minus=op.solve(q-eps*direction,worker.baseline);minus['jacobian_action']=None
                    errors.append(float(np.linalg.norm((plus['price']-minus['price'])/(2*eps)-predicted)/max(1e-12,np.linalg.norm(predicted))))
                op.previous=incumbent
                report=dict(relative_errors=errors,maximum_jacobian_eigenvalue=float(np.linalg.eigvalsh(H)[-1]),
                    relative_newton_correction=d['relative_newton_correction'],passed=min(errors)<3e-3)
                (folder/'coupled_dispatch_derivative_checks.json').write_text(json.dumps(report,indent=2))
                print('COUPLED DISPATCH DERIVATIVES',report,flush=True)
                assert report['passed'],'Dispatch derivative failed finite differences at the growth demand'
            if verify_derivatives and iteration==1 and not (folder/'newton_derivative_checks.json').exists():
                rng=np.random.default_rng(20261104);v=rng.normal(size=op.n);w=rng.normal(size=op.n)
                av=jvp(worker,r,v);aw=jvp(worker,r,w)
                symmetric=abs(v@aw-w@av)/max(1.,abs(v@aw),abs(w@av));fd=[]
                for eps in [1e-6,1e-7]:
                    plus=worker.response(p+eps*v);minus=worker.response(p-eps*v)
                    fd.append(float(np.linalg.norm((plus['q']-minus['q'])/(2*eps)-av)/max(1e-10,np.linalg.norm(av))))
                report=dict(household_jvp_relative_errors=fd,household_symmetry_error=float(symmetric),
                    household_quadratic_form=float(v@av),dispatch_jacobian_symmetry_error=symmetry,
                    dispatch_minimum_eigenvalue=float(np.linalg.eigvalsh(H)[0]))
                assert min(fd)<2e-3 and symmetric<1e-7 and v@av<1e-8
                report['passed']=True;(folder/'newton_derivative_checks.json').write_text(json.dumps(report,indent=2))
                print('MFG DERIVATIVES',report,flush=True);r=worker.response(p,hold=True)
            matrix=LinearOperator((op.n,op.n),matvec=lambda v:v-H@jvp(worker,r,v),dtype=float)
            factor=lu_factor(np.eye(op.n)+L*H);pre=lambda v:lu_solve(factor,v)
            right=LinearOperator((op.n,op.n),matvec=lambda v:matrix@pre(v),dtype=float)
            rhs=f2+H@f1;calls=[]
            y,info=gmres(right,rhs,rtol=1e-3,atol=1e-12,restart=30,maxiter=3,
                callback=lambda value:calls.append(float(value)),callback_type='pr_norm')
            dp=pre(y);dq=f1+jvp(worker,r,dp)
            row['linear_residual']=float(np.linalg.norm(dp-H@dq-f2)/max(1e-12,np.linalg.norm(rhs)))
            row['krylov_iterations']=len(calls);savecsv(folder/'coupled_history.csv',history)
            print('COUPLED GMRES',iteration,info,len(calls),row['linear_residual'],flush=True)
            incumbent={key:value.copy() for key,value in op.previous.items()}
            for exponent in range(14):
                alpha=2.**(-exponent);tp=p+alpha*dp;tq=q+alpha*dq
                tr=worker.response(tp,hold=True)
                try:td=op.solve(tq,worker.baseline)
                except (RuntimeError,ValueError):
                    op.previous={key:value.copy() for key,value in incumbent.items()}
                    print('COUPLED RETRY',iteration,alpha,flush=True);continue
                newnorm=merit(tr['q']-tq,td['price']-tp);td['jacobian_action']=None
                if newnorm<(1-1e-4*alpha)*norm:
                    p,q=tp,tq
                    accepted_response=tr
                    print('COUPLED ACCEPT',iteration,alpha,newnorm,flush=True);break
            else:raise RuntimeError('Coupled MFG line search stalled')
        raise RuntimeError('Coupled MFG iteration limit without original-equation certificate')
    finally:op.retain_sensitivity=old_retain

def equilibrium_continuation(worker,op,folder,seed):
    """Barrier continuation initializes the unchanged final equilibrium."""
    folder.mkdir(exist_ok=True);target=op.barrier
    for old in [folder/'coupled_checkpoint.npz',folder/'newton_checkpoint.npz']:
        if old.exists():seed=np.load(old)['price'].copy();break
    stages=[]
    try:
        for beta in [1e-5,1e-6,1e-7]:
            stage=folder/'barrier_initialization'/f'{beta:.0e}';stage.mkdir(parents=True,exist_ok=True)
            op.barrier=beta
            if (stage/'solution.npz').exists() and (stage/'summary.json').exists():
                cert=json.loads((stage/'summary.json').read_text());assert cert['converged']
                seed=np.load(stage/'solution.npz')['price'].copy()
                print('REUSED BARRIER EQUILIBRIUM',folder.parent.name,beta,flush=True)
            else:
                print('BARRIER EQUILIBRIUM',folder.parent.name,beta,flush=True)
                r,d,cert=equilibrium_coupled(worker,op,stage,seed)
                seed=d['price'].copy()
            stages.append(dict(barrier=beta,signal_residual=cert['signal_residual'],fresh_hjb_gap=cert['fresh_hjb_gap']))
        op.barrier=target
        marker=folder/'barrier_initialization.json'
        resume=marker.exists()
        marker.write_text(json.dumps(dict(final_barrier=target,initialization_stages=stages),indent=2))
        print('FINAL BARRIER EQUILIBRIUM',folder.parent.name,target,flush=True)
        return equilibrium_coupled(worker,op,folder,seed,resume=resume)
    finally:op.barrier=target
