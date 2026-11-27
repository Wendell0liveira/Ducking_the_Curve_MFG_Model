"""Unsmoothed hydrothermal LP and algorithmic proximal price update.

All optimization variables use kW/kWh/BRL per household. Proximal quadratics
are used only to compute an iteration; dispatch() and certificate() always
use the original, piecewise-linear cost. No economic cost smoothing occurs.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
dependency_dir = os.environ.get('MFG_PYTHON_DEPS')
if dependency_dir:
    sys.path.insert(0, dependency_dir)
else:
    local_deps = Path(__file__).resolve().parents[1] / ".local/python/ons_bess_dependencies"
    if local_deps.is_dir():
        sys.path.insert(0, str(local_deps))
import argparse
import json
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


class Operator:
    def __init__(self, data_dir=ROOT/'data/processed/operator'):
        data_dir = Path(data_dir)
        self.cfg = json.loads((data_dir/'parameters.json').read_text(encoding='utf-8-sig'))
        data = np.genfromtxt(data_dir/'profiles.csv', delimiter=',', names=True)
        self.fixed = data['fixed_thermal_kw']
        self.wind = data['wind_profile_kw']
        self.solar = data['utility_solar_profile_kw']
        self.edges = np.r_[data['hour_start'], 24.0]
        self.dt = np.diff(self.edges)
        self.n = len(self.dt)
        cfg = self.cfg; n = self.n
        if cfg['direct_hydro_cost_brl_mwh'] != 0:
            raise ValueError('This calibrated model requires zero direct hydro generation cost')
        if not (0 <= cfg['initial_hydro_storage_mwh'] <= cfg['hydro_storage_capacity_mwh']):
            raise ValueError('Invalid reservoir capacities')
        if cfg['inflow_mw'] != 0:
            raise ValueError('This release-only reservoir model requires zero inflow')
        self.scale = cfg['price_multiplier']
        self.cost = np.zeros(6*n+1)
        for j, c in enumerate(cfg['thermal_costs_brl_mwh']):
            self.cost[(j+1)*n:(j+2)*n] = self.dt*c*self.scale/1000
        self.cost[-1] = self.scale
        self.balance = sparse.hstack([sparse.eye(n)]*6+[sparse.csr_matrix((n,1))], format='csc')
        energy = np.r_[self.dt, np.zeros(5*n+1)]
        a,b = np.array(cfg['water_slopes_brl_mwh'])/1000
        low = a*energy; low[-1] = -1
        high = b*energy; high[-1] = -1
        self.upper = sparse.csc_matrix(np.stack([energy,low,high]))
        self.rhs = np.array([cfg['initial_hydro_storage_mwh'],0,
                             (b-a)*cfg['water_knot_release_mwh']])
        caps = [np.full(n,cfg['hydro_power_mw'])]
        caps += [np.full(n,c) for c in cfg['thermal_capacities_mw']]
        caps += [self.wind,self.solar,np.array([np.inf])]
        self.caps = np.concatenate(caps)
        self.bounds = [(0,None if np.isinf(c) else c) for c in self.caps]

    def _lp(self, cost, q=None):
        args = dict(A_ub=self.upper,b_ub=self.rhs,bounds=self.bounds,method='highs',
                    options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if q is not None:
            args.update(A_eq=self.balance,b_eq=q-self.fixed)
        return linprog(cost,**args)

    def dispatch(self,q):
        q = self._vector(q)
        res = self._lp(self.cost,q)
        if not res.success:
            if res.status == 2:
                return None
            raise RuntimeError(res.message)
        x = res.x; n = self.n
        return dict(x=x,scaled_cost=float(res.fun),cost=float(res.fun/self.scale),
                    endpoint_price=res.eqlin.marginals/self.dt,
                    hydro=x[:n],thermal=x[n:4*n].reshape(3,n),wind=x[4*n:5*n],
                    solar=x[5*n:6*n],fixed=self.fixed,
                    reservoir=self.cfg['initial_hydro_storage_mwh']-np.cumsum(self.dt*x[:n]),
                    water_cost=float(x[-1]),
                    immediate_cost=float(res.fun/self.scale-x[-1]),
                    balance_error=float(np.max(np.abs(self.balance@x+self.fixed-q))))

    def certificate(self,q,price,dispatch=None):
        q=self._vector(q);price=self._vector(price)
        primal=self.dispatch(q) if dispatch is None else dispatch
        if primal is None:
            return dict(feasible=False,gap=np.inf,cost=np.inf,balance_error=np.inf)
        dual=self._lp(self.cost-self.balance.T@(self.dt*price))
        if not dual.success:
            raise RuntimeError(dual.message)
        lower=dual.fun+(self.dt*price)@(q-self.fixed)
        gap=float(primal['scaled_cost']-lower)
        if gap < -1e-8:
            raise RuntimeError(f'Invalid certificate: negative gap {gap}')
        return dict(feasible=True,gap=max(0.0,gap),cost=primal['cost'],
                    balance_error=primal['balance_error'])

    def prox_price(self,q,price,eta):
        """prox_(eta C*) (price + eta*q), using Moreau's identity.

        At a fixed point prox_load=q and price supports the ORIGINAL LP.
        This works at multi-valued LP price breakpoints without selecting an
        arbitrary endpoint dual. eta has units BRL/kWh per kW.
        """
        q=self._vector(q);price=self._vector(price)
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError('Proximal step must be positive and finite')
        target=q+price/eta
        # This model has just one intertemporal resource: total hydro release.
        # Given its shadow value alpha, all intervals are independent convex
        # merit-order problems. A scalar search enforces the future-cost kink
        # or reservoir limit. This avoids a large, degenerate generic QP.
        a,b=np.asarray(self.cfg['water_slopes_brl_mwh'])*self.scale/1000
        knot=self.cfg['water_knot_release_mwh']
        storage=self.cfg['initial_hydro_storage_mwh']
        def merit(alpha):
            caps=[self.wind+self.solar,np.full(self.n,self.cfg['hydro_power_mw'])]
            caps += [np.full(self.n,c) for c in self.cfg['thermal_capacities_mw']]
            costs=[0.0,alpha]+[c*self.scale/1000 for c in self.cfg['thermal_costs_brl_mwh']]
            generation=np.zeros((5,self.n));load=self.fixed.copy()
            for j in sorted(range(5),key=lambda j:(costs[j],j)):
                generation[j]=np.clip(target-costs[j]/eta-load,0,caps[j])
                load += generation[j]
            return load,float(self.dt@generation[1]),generation
        left=merit(a)
        if left[1] <= min(knot,storage):
            load,energy,generation=left
        else:
            right=merit(b)
            if storage >= knot and knot <= right[1] <= storage:
                load,energy,generation=right
            else:
                goal=storage if storage<knot or right[1]>storage else knot
                lo=a;hi=b
                while merit(hi)[1] > goal:
                    hi=max(2*hi,hi+1.0)
                left=merit(lo);right=merit(hi)
                for _ in range(80):
                    mid=(lo+hi)/2;trial=merit(mid)
                    if trial[1]>goal:
                        lo=mid;left=trial
                    else:
                        hi=mid;right=trial
                # At coincident thermal/water marginal costs hydro release
                # can jump. Convex combinations of tied optimal dispatches
                # attain the resource constraint; their load/price coincide.
                weight=(goal-right[1])/(left[1]-right[1]) if left[1]>right[1] else 0.0
                weight=np.clip(weight,0.0,1.0)
                generation=weight*left[2]+(1-weight)*right[2]
                load=self.fixed+generation.sum(axis=0)
                energy=float(self.dt@generation[1])
        if energy>storage+1e-9:
            raise RuntimeError('Proximal reservoir violation')
        proposal=eta*(target-load)
        return dict(price=proposal,load=load,
                    residual=float(np.max(np.abs(proposal-price))),
                    hydro_release=energy)

    def _vector(self,v):
        v=np.asarray(v,dtype=float)
        if v.shape != (self.n,) or not np.isfinite(v).all():
            raise ValueError(f'Expected {self.n} finite interval values')
        return v


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--data-dir',default=str(ROOT/'data/processed/operator'))
    parser.add_argument('--mode',choices=['initial','iterate','dispatch'],default='iterate')
    parser.add_argument('--eta',type=float,default=1.0)
    args=parser.parse_args();op=Operator(args.data_dir)
    request=np.loadtxt(args.input,delimiter=',',ndmin=2)
    q=request[:,0];price=request[:,1]
    dispatch=op.dispatch(q)
    certificate=op.certificate(q,price,dispatch) if dispatch else dict(feasible=False,gap=np.inf,cost=np.inf,balance_error=np.inf)
    if args.mode == 'initial':
        if dispatch is None:
            upper=op.fixed+op.wind+op.solar+op.cfg['hydro_power_mw']+sum(op.cfg['thermal_capacities_mw'])
            raise RuntimeError('No-battery baseline is outside the dispatch domain. '
                f'Minimum load-minus-fixed margin={np.min(q-op.fixed):.8g} kW; '
                f'minimum capacity-minus-load margin={np.min(upper-q):.8g} kW. '
                'Check adoption, population, calibration and reservoir energy before running; demand was not clipped.')
        proposal=dispatch['endpoint_price'];load=q;residual=np.max(np.abs(proposal-price))
    elif args.mode == 'iterate':
        prox=op.prox_price(q,price,args.eta)
        proposal=prox['price'];load=prox['load'];residual=prox['residual']
    else:
        proposal=price;load=q;residual=0.0
    n=op.n
    if dispatch:
        gen=np.column_stack([dispatch['hydro'],dispatch['thermal'].T,dispatch['fixed'],dispatch['wind'],dispatch['solar'],dispatch['reservoir'],dispatch['endpoint_price']])
    else:
        gen=np.full((n,9),np.nan)
    # Fixed numeric column protocol, also useful without Julia.
    water=dispatch['water_cost'] if dispatch else np.nan
    immediate=dispatch['immediate_cost'] if dispatch else np.nan
    matrix=np.column_stack([proposal,load,np.full(n,certificate['gap']),
        np.full(n,certificate['cost']),np.full(n,certificate['balance_error']),
        np.full(n,float(certificate['feasible'])),np.full(n,residual),gen,
        op.wind,op.solar,np.full(n,water),np.full(n,immediate)])
    np.savetxt(args.output,matrix,delimiter=',',fmt='%.17g')


if __name__ == '__main__':
    main()
