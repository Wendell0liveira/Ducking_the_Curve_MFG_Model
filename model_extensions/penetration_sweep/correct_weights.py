"""Feasible, objective-decreasing, multistart correction of VPP policy mixtures."""
import sys,json,os
# These are small dense policy-mixture matrices; nested BLAS pools otherwise
# contend with the simultaneous Julia HJB solves.
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from regularized_dispatch import RegularizedOperator,np
from scipy.optimize import minimize
sys.path.insert(0,str(ROOT/'model_extensions/mfg_smoothing_equilibria'))
from vpp_newton import bill_hessian

def active_newton(Q,F,w,op,fg,maxiter=70,tolerance=2e-10):
    """Feasible active-set Newton steps with an exact restricted bill Hessian."""
    w=w.copy();value,g=fg(w)
    for iteration in range(maxiter):
        gap=float(g@w-min(g))
        if gap<tolerance:return value,w,f'active Newton: {iteration} steps; gap {gap:.3e}'
        active=list(np.where(w>1e-12)[0]);enter=int(np.argmin(g))
        if enter not in active:active.append(enter)
        pivot=int(np.argmax(w));others=[j for j in active if j!=pivot]
        if not others:break
        fg(w);state=fg.state;H=bill_hessian(op,Q@w,state)
        for attempt in range(len(others)+1):
            D=Q[:,others]-Q[:,[pivot]];B=D.T@(op.dt[:,None]*(H@D));B=(B+B.T)/2
            linear=g[others]-g[pivot]
            eigen,U=np.linalg.eigh(B);floor=max(1e-12,1e-10*max(abs(eigen)))
            z=-U@((U.T@linear)/np.maximum(eigen,floor))
            invalid=[j for j,x in zip(others,z) if w[j]<=1e-12 and x<0]
            if not invalid:break
            others=[j for j in others if j not in invalid]
            if not others:break
        if not others:break
        direction=np.zeros(len(w));direction[others]=z;direction[pivot]=-sum(z)
        slope=float(g@direction)
        if slope>=0 or not np.isfinite(direction).all():break
        neg=direction<0;step=min(1.,float(min(-w[neg]/direction[neg])))
        accepted=False
        for exponent in range(24):
            s=step*2.**(-exponent);trial=np.maximum(w+s*direction,0);trial/=trial.sum();v,ng=fg(trial)
            newgap=float(ng@trial-min(ng))
            if v<=value+1e-4*s*slope or (v<=value+2e-13 and newgap<gap*.9):
                w,value,g=trial,v,ng;accepted=True;break
        if not accepted:break
    return value,w,f'active Newton stopped after {iteration+1} steps; gap {g@w-min(g):.3e}'

def main():
    folder=Path(sys.argv[1]);data_dir=Path(sys.argv[2]);op=RegularizedOperator(data_dir,warm_start=True)
    tolerance=float(sys.argv[3]) if len(sys.argv)>3 else 2e-10
    Q=np.loadtxt(folder/'columns_q.csv',delimiter=',',ndmin=2)
    F=np.loadtxt(folder/'columns_local.csv',delimiter=',',ndmin=1)
    w0=np.loadtxt(folder/'weights_initial.csv',delimiter=',',ndmin=1)
    cached_evaluation={}
    def fg(w):
        if 'w' in cached_evaluation and np.array_equal(cached_evaluation['w'],w):
            fg.state=cached_evaluation['state'];return cached_evaluation['value'],cached_evaluation['gradient']
        q=Q@w
        try:r=op.solve(q,q)
        except (ValueError,RuntimeError,FloatingPointError):
            lower=np.maximum(op.lp.fixed+1e-7-q,0);upper=np.maximum(q-op.lp.fixed-op.caps.sum(axis=1)+1e-7,0)
            return 1e6+1e9*np.sum(lower**2+upper**2),Q.T@(2e9*(upper-lower))
        # On the simplex, a common gradient offset is immaterial. Form the
        # tangent gradient from policy differences directly: narrow water-cost
        # transitions otherwise bury small policy gains under a huge baseline.
        gradient=(F-F[0])+(Q-Q[:,[0]]).T@(op.dt*r['signal'])
        value=float(F@w+r['bill']);fg.state=r
        cached_evaluation.update(w=w.copy(),state=r,value=value,gradient=gradient)
        return value,gradient
    constraint={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(len(w))}
    initial=fg(w0)[0]
    cached=folder/'weights.csv'
    if cached.exists():
        previous=np.loadtxt(cached,delimiter=',',ndmin=1)
        if len(previous)==len(w0) and np.isfinite(previous).all() and previous.sum()>0:
            previous=np.maximum(previous,0);previous/=previous.sum();value=fg(previous)[0]
            if value<initial:w0=previous;initial=value
    best=(initial,w0.copy());statuses=[]
    value,polished,status=active_newton(Q,F,w0,op,fg,tolerance=tolerance)
    statuses.append(status)
    if value<=initial+2e-13:
        w0=polished;initial=value;best=(value,w0.copy())
    starts=[w0]
    if len(w0)<=2:
        starts.extend(np.eye(len(w0))[[0,1,-1]])
    unique=[]
    for start in starts:
        if not any(np.array_equal(start,p) for p in unique):unique.append(start)
    for start in unique:
        if float(fg(start)[1]@start-min(fg(start)[1]))<tolerance:continue
        r=minimize(fg,start,jac=True,method='SLSQP',bounds=[(0,1)]*len(w0),constraints=constraint,
            options={'ftol':1e-13,'maxiter':50})
        w=np.maximum(r.x,0);w/=w.sum();value=fg(w)[0]
        statuses.append(str(r.message))
        gap=float(fg(w)[1]@w-min(fg(w)[1]));bestgap=float(fg(best[1])[1]@best[1]-min(fg(best[1])[1]))
        if value<best[0]-2e-13 or (value<=best[0]+2e-13 and gap<bestgap):best=value,w
    direction=np.eye(len(w0))[-1]-w0;slope=fg(w0)[1]@direction
    for step in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
        w=w0+step*direction;value=fg(w)[0]
        if value<best[0]-2e-13 and value<=initial+1e-4*step*slope:best=value,w;break
    value,w=best
    assert value<=initial+1e-11
    np.savetxt(folder/'weights.csv',w,delimiter=',')
    (folder/'weight_diagnostics.json').write_text(json.dumps(dict(objective=value,initial_objective=initial,
        simplex_gap=float(fg(w)[1]@w-np.min(fg(w)[1])),statuses=statuses),indent=2))
if __name__=='__main__':main()
