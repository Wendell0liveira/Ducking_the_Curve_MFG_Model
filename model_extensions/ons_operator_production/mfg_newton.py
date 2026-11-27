"""Safeguarded Newton MFG solve with checked Bellman and full-dispatch derivatives."""
from campaign import *
from scipy.sparse.linalg import LinearOperator,gmres
from scipy.linalg import lu_factor,lu_solve

def jvp(worker,r,v):
    np.savetxt(worker.folder/'jvp_direction.csv',v,delimiter=',')
    worker.proc.stdin.write(f'JVP {r["id"]}\n');worker.proc.stdin.flush();worker.wait(f'JVP {r["id"]}')
    return np.loadtxt(worker.folder/'jvp_response.csv',delimiter=',')

def equilibrium_newton(worker,op,folder,seed,maxiter=35,resume=True):
    folder.mkdir(exist_ok=True);p=np.asarray(seed).copy();history=[]
    owner,exchange=worker.config[2:]
    L=float(owner*(np.array([.3481,.3866,.2653])@np.array([2.9946,5.2089,11.9278])**2)/exchange)
    checkpoint=folder/'potential_checkpoint.npz'
    previous=checkpoint if checkpoint.exists() else max(
        [path for path in [folder/'newton_checkpoint.npz',folder/'coupled_checkpoint.npz'] if path.exists()],
        key=lambda path:path.stat().st_mtime,default=checkpoint)
    if resume and previous.exists():
        cp=np.load(previous);p=cp['price'].copy()
        op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
    old_retain=op.retain_sensitivity;op.retain_sensitivity=True
    try:
        for iteration in range(1,maxiter+1):
            r=worker.response(p,hold=True);d=op.solve(r['q'],worker.baseline);f=d['price']-p
            residual=float(max(abs(f)));norm=float(np.linalg.norm(f))
            row=dict(iteration=iteration,response_id=r['id'],residual=residual,potential=r['local']+d['objective'],
                bill=d['bill'],local=r['local'],balance=d['balance_error'],operator_stationarity=d['stationarity'])
            history.append(row);savecsv(folder/'potential_history.csv',history)
            np.savez_compressed(checkpoint,price=p,dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            print('NEWTON MFG',folder.parent.name,iteration,residual,flush=True)
            if residual<1e-6:
                fresh=worker.response(d['price']);gap=float(r['local']-fresh['local']+op.dt*d['price']@(r['q']-fresh['q']))
                assert gap>=-1e-8
                if gap<1e-8:
                    cert=dict(converged=True,iterations=iteration,signal_residual=residual,fresh_hjb_gap=max(0,gap),
                        kind='convex potential equilibrium',global_optimality_claim=None,
                        algorithm='Newton-GMRES with convex-potential descent, Bellman-adjoint and full dispatch KKT derivatives',
                        dispatch_relative_newton_correction=d['relative_newton_correction'],
                        local_cost=r['local'],bill=d['bill'],objective=r['local']+d['bill'],worker_response_id=r['id'])
                    np.savez_compressed(folder/'solution.npz',signal=p,price=d['price'],q=r['q'],trajectory=r['trajectory'],
                        full=r['full'],baseline=worker.baseline,
                        **{key:d[key] for key in ['hydro','thermal','wind','solar','flow','reservoir']})
                    (folder/'summary.json').write_text(json.dumps(cert,indent=2));return r,d,cert
                r=worker.response(p,hold=True)
            H=d['jacobian_action'](np.eye(op.n));d['jacobian_action']=None
            symmetry=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H)))
            assert symmetry<1e-7
            H=(H+H.T)/2
            if iteration==1 and not (folder/'coupled_dispatch_derivative_checks.json').exists():
                rng=np.random.default_rng(20261105);direction=rng.normal(size=op.n)
                predicted=H@direction;scale=max(1.,max(abs(predicted)))
                incumbent={key:value.copy() for key,value in op.previous.items()};errors=[]
                for magnitude in [1e-4,3e-5]:
                    eps=magnitude/scale
                    plus=op.solve(r['q']+eps*direction,worker.baseline);plus['jacobian_action']=None
                    minus=op.solve(r['q']-eps*direction,worker.baseline);minus['jacobian_action']=None
                    errors.append(float(np.linalg.norm((plus['price']-minus['price'])/(2*eps)-predicted)/max(1e-12,np.linalg.norm(predicted))))
                op.previous=incumbent
                report=dict(relative_errors=errors,maximum_jacobian_eigenvalue=float(np.linalg.eigvalsh(H)[-1]),
                    relative_newton_correction=d['relative_newton_correction'],passed=min(errors)<3e-3)
                (folder/'coupled_dispatch_derivative_checks.json').write_text(json.dumps(report,indent=2))
                print('DISPATCH DERIVATIVES',report,flush=True)
                assert report['passed'],'Dispatch derivative failed finite differences'
            if iteration==1 and not (folder/'newton_derivative_checks.json').exists():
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
                print('MFG DERIVATIVES',report,flush=True)
                r=worker.response(p,hold=True)
            matrix=LinearOperator((op.n,op.n),matvec=lambda v:v-H@jvp(worker,r,v),dtype=float)
            factor=lu_factor(np.eye(op.n)+L*H)
            # Right preconditioning measures convergence in the original
            # price equations. Left-preconditioned residuals can hide stiff
            # dispatch directions and produce unnecessarily short inner solves.
            pre=lambda v:lu_solve(factor,v)
            right=LinearOperator((op.n,op.n),matvec=lambda v:matrix@pre(v),dtype=float)
            calls=[]
            y,info=gmres(right,f,rtol=1e-3,atol=1e-10,restart=30,maxiter=3,
                callback=lambda value:calls.append(float(value)),callback_type='pr_norm')
            step=pre(y)
            linear_residual=float(np.linalg.norm(matrix@step-f)/max(1e-12,norm))
            row.update(linear_residual=linear_residual,krylov_iterations=len(calls))
            savecsv(folder/'potential_history.csv',history)
            print('MFG GMRES',iteration,info,len(calls),linear_residual,float(max(abs(step))),flush=True)
            assert np.isfinite(step).all()
            potential=r['local']+d['objective']
            # Envelope identity: d(local + Phi(Q(p)))/dp = dt * DQ(p)^T f.
            slope=float(op.dt*f@jvp(worker,r,step))
            assert slope<1e-12,'Newton direction is not a potential descent direction'
            incumbent_dispatch={key:value.copy() for key,value in op.previous.items()}
            for exponent in range(12):
                alpha=2.**(-exponent);trial=p+alpha*step
                tr=worker.response(trial)
                try:td=op.solve(tr['q'],worker.baseline)
                except (RuntimeError,ValueError):
                    op.previous={key:value.copy() for key,value in incumbent_dispatch.items()}
                    print('MFG NEWTON RETRY',iteration,alpha,flush=True);continue
                tf=td['price']-trial;newnorm=float(np.linalg.norm(tf));td['jacobian_action']=None
                newpotential=tr['local']+td['objective']
                accepted=(newpotential<=potential+1e-4*alpha*slope+1e-13)
                if residual<1e-4:accepted=newnorm<(1-1e-4*alpha)*norm
                if accepted:
                    p=trial
                    print('MFG POTENTIAL ACCEPT',iteration,alpha,float(max(abs(tf))),newpotential-potential,flush=True);break
            else:raise RuntimeError('MFG Newton residual line search stalled')
        raise RuntimeError('MFG Newton iteration limit without certificate')
    finally:op.retain_sensitivity=old_retain

def equilibrium_path(worker,op,folder,seed):
    """Follow interior equilibria to the unchanged production barrier."""
    target=op.barrier;stages=[]
    checkpoints=[p for p in [folder/'potential_checkpoint.npz',folder/'coupled_checkpoint.npz',folder/'newton_checkpoint.npz'] if p.exists()]
    if checkpoints:
        cp=np.load(max(checkpoints,key=lambda p:p.stat().st_mtime));seed=cp['price'].copy()
        op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
    try:
        for beta in [1e-3,1e-4,1e-5,1e-6,1e-7,1e-8]:
            stage=folder/'potential_initialization'/f'{beta:.0e}';stage.mkdir(parents=True,exist_ok=True)
            op.barrier=beta
            if (stage/'summary.json').exists() and (stage/'solution.npz').exists():
                cert=json.loads((stage/'summary.json').read_text());assert cert['converged']
                seed=np.load(stage/'solution.npz')['price'].copy()
                cp=np.load(stage/'potential_checkpoint.npz')
                op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
                print('REUSED POTENTIAL PATH',folder.parent.name,beta,flush=True)
            else:
                print('POTENTIAL PATH',folder.parent.name,beta,flush=True)
                r,d,cert=equilibrium_newton(worker,op,stage,seed,maxiter=50)
                seed=d['price'].copy()
            stages.append(dict(barrier=beta,signal_residual=cert['signal_residual'],fresh_hjb_gap=cert['fresh_hjb_gap']))
        op.barrier=target;marker=folder/'potential_barrier_path.json';resume=marker.exists()
        marker.write_text(json.dumps(dict(final_barrier=target,initialization_stages=stages),indent=2))
        print('FINAL POTENTIAL PATH',folder.parent.name,target,flush=True)
        return equilibrium_newton(worker,op,folder,seed,resume=resume)
    finally:op.barrier=target
