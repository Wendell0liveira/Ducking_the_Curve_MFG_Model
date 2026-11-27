"""An optional complete-policy initializer for the unchanged VPP objective.

The hull method still performs its unrestricted fresh oracle certificate.
Newton iterates only propose ordinary household policies; a proposal must
reduce the repriced objective before replacing an incumbent mixture.
"""
from mfg_newton import jvp,LinearOperator,gmres,lu_factor,lu_solve,np


def propose(worker,op,q,signal,baseline,local,iteration,allow_distant=False):
    # A held Bellman derivative cache is larger than an ordinary response.
    # Serialize these optional initializers across the two scenario workers;
    # the OS releases the byte lock even if a process is interrupted.
    import msvcrt,os
    path=op.cache_path.parent/'vpp_newton_initializer.lock'
    with path.open('a+b') as lock:
        if os.fstat(lock.fileno()).st_size==0:lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print('SKIPPED BUSY OPTIONAL NEWTON INITIALIZER',flush=True);return None
        try:return _propose(worker,op,q,signal,baseline,local,iteration,allow_distant)
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def _propose(worker,op,q,signal,baseline,local,iteration,allow_distant=False):
    if allow_distant:
        from vpp_coupled_initializer import propose as coupled_propose
        return coupled_propose(worker,op,q,signal,baseline,local,iteration)
    incumbent={k:v.copy() for k,v in op.previous.items()}
    d=op.solve(q,baseline);value=float(local+d['bill'])
    H=op.bill_hessian(np.eye(op.n),q)/op.dt
    H=(H+H.T)/2
    r=worker.response(signal,hold=True)
    f1=r['q']-q;f2=d['signal']-signal
    owner,exchange=worker.config[2:]
    L=float(owner*(np.array([.3481,.3866,.2653])@np.array([2.9946,5.2089,11.9278])**2)/exchange)
    factor=lu_factor(np.eye(op.n)+L*H)
    pre=lambda v:lu_solve(factor,v)
    # Right preconditioning applies to the entire original Jacobian.
    matrix=LinearOperator((op.n,op.n),matvec=lambda v:pre(v)-H@jvp(worker,r,pre(v)),dtype=float)
    rhs=f2+H@f1
    # This only proposes a column; an expensive high-precision linear solve
    # does not strengthen the subsequent, unchanged fresh-HJB certificate.
    y,info=gmres(matrix,rhs,rtol=1e-2,atol=1e-11,restart=12,maxiter=1)
    dp=pre(y);dq=f1+jvp(worker,r,dp)
    linear=float(np.linalg.norm(dp-H@dq-f2)/max(1e-12,np.linalg.norm(rhs)))
    print('VPP NEWTON COLUMN',iteration,info,linear,float(max(abs(dq))),flush=True)
    if not np.all(np.isfinite(dp)) or linear>.1:
        op.previous=incumbent;return None
    alpha=min(1.,.01/max(float(max(abs(dq))),1e-20),.15/max(float(max(abs(dp))),1e-20))
    for attempt in range(5):
        proposed=signal+alpha*dp
        response=worker.response(proposed)
        slope=float(response['local']-local+op.dt*d['signal']@(response['q']-q))
        change=float(max(abs(op.D@(response['q']-q))))
        if change>1e-3 and not allow_distant:
            # The policy is a valid household column even if dispatching the
            # entire population at it would require a distant operator solve.
            # Give it zero weight; the ordinary master reprices every actual
            # mixture step and the unchanged final oracle certifies the result.
            if slope < -1e-10:
                print('VPP NEWTON TRUST COLUMN',iteration,change,slope,flush=True)
                op.previous=incumbent
                return dict(**response,signal=proposed.copy(),repriced_objective=None)
            alpha*=.5;continue
        try:
            trial=op.solve(response['q'],baseline)
            new=float(response['local']+trial['bill'])
            print('VPP NEWTON PROPOSAL',iteration,alpha,new,value,flush=True)
            if new<value-1e-11:
                return dict(**response,signal=proposed.copy(),repriced_objective=new)
            # A policy with a descent direction can improve a mixture even
            # when switching the whole population to it would raise cost.
            if slope < -1e-10:
                return dict(**response,signal=proposed.copy(),repriced_objective=new)
        except (RuntimeError,ValueError) as error:
            print('VPP NEWTON PROPOSAL RETRY',str(error),flush=True)
        op.previous={k:v.copy() for k,v in incumbent.items()};alpha*=.5
    return None
