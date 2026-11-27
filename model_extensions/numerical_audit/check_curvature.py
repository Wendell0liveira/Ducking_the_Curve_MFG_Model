"""Full (including water coupling) aggregate-bill Hessian audit.

Positive household-plus-bill curvature is a conditional continuous-control
local sufficiency check, not a certificate for a particle-interpolated policy.
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from regularized_dispatch import RegularizedOperator

def bill_hessian(op,q):
    r=op.solve(q,q);n=op.n
    A=r['A'];b=r['b'];kappa=1/r['denom'];dt=op.dt
    H=np.diag(1/A)+kappa*np.outer(b,b*dt)
    x,y,comp,m=op._supply(r['price'],np.array([r['alpha'],*op.costs[1:]]))
    t=np.log(y/comp);den=op.mu+2*op.floor*np.cosh(t)
    slope=m*(1-2*y-2*op.floor*np.sinh(t)/den)/den
    da=kappa*b*dt
    dmH=slope[:,0,None]*(H-da[None,:])
    dA=slope.sum(axis=1)[:,None]*H-slope[:,0,None]*da[None,:]
    db=(dmH-b[:,None]*dA)/A[:,None]
    de=(dt*m[:,0])@(H-da[None,:])
    _,_,wc=op.water(r['energy'])
    z=expit((r['energy']-op.knot)/op.width)
    w3=(op.b-op.a)*z*(1-z)*(1-2*z)/op.width**2+2*op.reserve_weight/(op.storage-r['energy'])**3
    S=dt@(m[:,0]*(1-b))
    dS=dt@(dmH*(1-2*b[:,None])+b[:,None]**2*dA)
    dk=(w3*de-wc*wc*dS)/(1+wc*S)**2
    tq=dt@(b*q)
    dHQ=-q[:,None]*dA/A[:,None]**2+db*kappa*tq+np.outer(b,dk)*tq+np.outer(b,(dt*q)@db)*kappa
    return 2*H+dHQ,r

def main():
    out=ROOT/'results/checks/numerical_audit_20261006';out.mkdir(exist_ok=True)
    old=ROOT/'results/simulations/operator_regularized_final/pvowner25pct_alpha2p0'
    types=list(csv.DictReader((old/'mfg/types.csv').open()))
    L=sum(float(t['share'])/(float(t['beta'])/float(t['power_kw'])**2+float(t['gamma'])) for t in types if float(t['power_kw'])>0)
    op=RegularizedOperator();rows=[]
    cases=[(name,old/name/'trajectory.csv','net_kw_per_household') for name in ('mfg','vpp')]
    cases.extend((f'adjoint_{name}',out/'adjoint'/f'{name}_trajectory.csv','Q') for name in ('mfg','vpp')
        if (out/'adjoint'/f'{name}_trajectory.csv').exists())
    for name,path,column in cases:
        data=np.genfromtxt(path,delimiter=',',names=True)
        q=data[column];H,r=bill_hessian(op,q)
        W=np.sqrt(op.dt)[:,None]*H/np.sqrt(op.dt)[None,:]
        eig=eigh((W+W.T)/2,subset_by_index=[0,0],eigvals_only=True)[0]
        rng=np.random.default_rng(892);v=rng.normal(size=op.n);v/=np.max(abs(v));eps=1e-6
        fd=(op.solve(q+eps*v)['signal']-op.solve(q-eps*v)['signal'])/(2*eps)
        row=dict(case=name,bill_hessian_min_eigenvalue=float(eig),household_aggregate_curvature_lower_bound=1/L,
            combined_lower_bound=float(eig+1/L),weighted_symmetry_error=float(np.max(abs(W-W.T))),
            hessian_fd_relative_error=float(np.max(abs(fd-H@v))/max(1,np.max(abs(fd)))))
        rows.append(row)
    (out/'curvature.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
