"""Minimize actual aggregate objective over feasible policy-mixture weights.

Each column is a full HJB policy with its Bellman-consistent occupation law.
Mixtures are lotteries over complete policies (fixed at day start), not an
average of feedback arrays. This preserves the discrete dynamics exactly.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from regularized_dispatch import RegularizedOperator

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--mode',choices=['vpp','mfg'],default='vpp');a=p.parse_args()
    folder=a.folder;Q=np.loadtxt(folder/'columns_q.csv',delimiter=',',ndmin=2)
    F=np.loadtxt(folder/'columns_local.csv',delimiter=',',ndmin=1)
    w0=np.loadtxt(folder/'weights_initial.csv',delimiter=',',ndmin=1);op=RegularizedOperator()
    def fg(w):
        q=Q@w;r=op.solve(q,q)
        if a.mode=='vpp':return float(F@w+r['bill']),F+Q.T@(op.dt*r['signal'])
        return float(F@w+r['smooth_cost']),F+Q.T@(op.dt*r['price'])
    initial=fg(w0)[0]
    # A simplex parameterization keeps every iterate a feasible mixture.
    constraint={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(len(w))}
    result=minimize(fg,w0,jac=True,method='SLSQP',bounds=[(0,1)]*len(w0),constraints=constraint,
        options={'ftol':1e-13,'maxiter':150})
    w=np.maximum(result.x,0);w/=w.sum();value,gradient=fg(w)
    if value>initial+1e-12:w=w0;value,gradient=fg(w)
    # A fallback Armijo step guarantees descent when SLSQP stops prematurely.
    direction=np.zeros(len(w));direction[-1]=1;direction-=w0
    slope=fg(w0)[1]@direction
    for step in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625]:
        trial=w0+step*direction;candidate=fg(trial)[0]
        if candidate<value and candidate<=initial+1e-4*step*slope:w=trial;value=candidate;break
    value,gradient=fg(w)
    np.savetxt(folder/'weights.csv',w,delimiter=',')
    (folder/'weight_diagnostics.json').write_text(json.dumps(dict(success=bool(result.success),message=str(result.message),
        initial_objective=initial,objective=value,simplex_gap=float(gradient@w-np.min(gradient))),indent=2))
if __name__=='__main__':main()
