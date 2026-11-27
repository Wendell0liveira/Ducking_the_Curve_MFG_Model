"""Convex multi-period SIN dispatch with endogenous marginal prices.

Internal units: GW, GWh, million BRL. Hourly inputs are not upsampled.
Thermal engineering/commitment details are replaced by documented empirical
operating envelopes. Renewable inputs are observed production, not potential.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent


class GridOperator:
    def __init__(self, day='2024-09-05', data_dir=ROOT/'data', *, reserve_fraction=None,
                 ramps=True, minima=True, hydro_segments=None, water_multiplier=1.0,
                 schedule_penalty=None):
        self.cfg = json.loads((Path(data_dir)/'parameters.json').read_text())
        self.data = json.loads((Path(data_dir)/'days.json').read_text())[day]
        self.day, self.n, self.dt = day, 24, 1.0
        self.reserve_fraction = self.cfg['reserve_fraction'] if reserve_fraction is None else reserve_fraction
        if not 0 <= self.reserve_fraction < 1 or water_multiplier <= 0:
            raise ValueError('Invalid reserve fraction or water multiplier')
        self.ramps, self.minima = ramps, minima
        self.segments = self.cfg['hydro_segments'] if hydro_segments is None else int(hydro_segments)
        if self.segments < 1:
            raise ValueError('At least one hydro segment required')
        d, c = self.data, self.cfg
        self.hcap = np.array(d['hydro_capacity_mw'])/1000
        self.tcap = np.array(d['thermal_capacity_mw'])/1000
        self.m = len(self.tcap)
        self.schedule = np.array(d['prior_day_thermal_schedule_mw'])/1000
        self.schedule_penalty = c.get('thermal_schedule_penalty_brl_mwh',0.) if schedule_penalty is None else float(schedule_penalty)
        if not np.isfinite(self.schedule_penalty) or self.schedule_penalty<0:
            raise ValueError('Invalid schedule adjustment penalty')
        self.fixed = np.array(d['fixed_thermal_mw'])/1000
        self.wind = np.array(d['wind_mw'])/1000
        self.solar = np.array(d['solar_mw'])/1000
        self.reference_load = np.array(d['central_requirement_mw'])/1000
        self.initial = np.r_[d['initial_hydro_mw'], d['initial_thermal_mw']]/1000
        self.envelope = [c['hydro_envelope']] + c['plants']
        self.up = np.array([x['ramp_up_mw_h'] for x in self.envelope])/1000
        self.down = np.array([x['ramp_down_mw_h'] for x in self.envelope])/1000
        self.minimum = np.array([x['minimum_mw'] for x in self.envelope])/1000 if minima else np.zeros(self.m+1)
        self.group_caps = np.vstack([self.hcap, self.tcap])
        # A training minimum cannot force a previously offline/reduced unit to
        # restart at midnight. Carry only the initial operating floor, allow
        # outages to reduce it, and limit restoration by the upward ramp.
        self.lower_groups = np.zeros_like(self.group_caps)
        floor = np.minimum(self.minimum, self.initial)
        for t in range(self.n):
            prior_floor = self.lower_groups[:,t-1] if t else self.initial
            self.lower_groups[:,t] = np.minimum(np.minimum(floor,self.group_caps[:,t]),prior_floor+self.up)
        coef = c['coefficients']
        self.water_base = water_multiplier*(coef['intercept_brl_mwh'] + coef['reservoir_depletion_brl_mwh']*(1-d['initial_storage_fraction']))
        self.hydro_slope = water_multiplier*coef['hydro_utilization_brl_mwh']
        self._build()

    def _build(self):
        n, k, m = self.n, self.segments, self.m
        # hydro segments, individual thermal plants, wind, solar, spinning reserves
        generation_groups = k+m+2
        nv = (generation_groups+2*m+1)*n
        self.nv, self.ng = nv, generation_groups
        self.cost = np.zeros(nv)
        caps = np.vstack([np.tile(self.hcap/k, (k,1)), self.tcap, self.wind, self.solar])
        lower = np.zeros_like(caps)
        lower[k:k+m] = self.lower_groups[1:]
        for j in range(k):
            self.cost[j*n:(j+1)*n] = (self.water_base+self.hydro_slope*(j+.5)/k)/1000
        for j, cvu in enumerate(self.data['thermal_cost_brl_mwh']):
            self.cost[(k+j)*n:(k+j+1)*n] = cvu/1000
        self.cost[(generation_groups+m+1)*n:] = self.schedule_penalty/1000
        reserve_caps = np.repeat((self.up*self.cfg['reserve_response_hours'])[:,None],n,axis=1)
        self.bounds = list(zip(np.r_[lower.ravel(),np.zeros((2*m+1)*n)],
                               np.r_[caps.ravel(),reserve_caps.ravel(),np.maximum(self.tcap,self.schedule).ravel()]))
        self.balance = sparse.hstack([sparse.eye(n)]*generation_groups + [sparse.csr_matrix((n,(2*m+1)*n))],format='csr')
        ri, ci, vv, rhs, labels = [], [], [], [], []
        def add(items, bound, label):
            idx = len(rhs)
            for col, value in items:
                ri.append(idx); ci.append(col); vv.append(value)
            rhs.append(bound); labels.append(label)
        def group(g,t,sign=1):
            return [(j*n+t,sign) for j in range(k)] if g==0 else [((k+g-1)*n+t,sign)]
        self.reserve_rows = []
        for t in range(n):
            if self.minima:
                add(group(0,t,-1),-self.lower_groups[0,t],'hydro_minimum')
            for g in range(m+1):
                # Headroom AND 15-minute deliverability, not just nameplate spare.
                reserve_idx = (generation_groups+g)*n+t
                add(group(g,t)+[(reserve_idx,1)],self.group_caps[g,t],'reserve_headroom')
                if self.ramps:
                    prevcap = self.group_caps[g,t-1] if t else max(self.initial[g],self.group_caps[g,t])
                    down = max(self.down[g], prevcap-self.group_caps[g,t])
                    if t:
                        add(group(g,t)+group(g,t-1,-1),self.up[g],'ramp_up')
                        add(group(g,t,-1)+group(g,t-1),down,'ramp_down')
                    else:
                        add(group(g,t),self.initial[g]+self.up[g],'initial_ramp_up')
                        add(group(g,t,-1),down-self.initial[g],'initial_ramp_down')
            for j in range(m):
                adjustment=(generation_groups+m+1+j)*n+t
                generation=(k+j)*n+t
                add([(generation,1),(adjustment,-1)],self.schedule[j,t],'schedule_up')
                add([(generation,-1),(adjustment,-1)],-self.schedule[j,t],'schedule_down')
            self.reserve_rows.append(len(rhs))
            add([((generation_groups+g)*n+t,-1) for g in range(m+1)],0,'reserve_requirement')
        # Release-only daily equivalent energy accounting. Initial EAR is large;
        # the fitted opportunity cost, not an artificial daily energy target,
        # carries water scarcity. No observed same-day hydro budget is imposed.
        add([(j*n+t,1.) for j in range(k) for t in range(n)],
            self.data['initial_storage_mwh']/1000,'stored_energy')
        self.upper = sparse.coo_matrix((vv,(ri,ci)),shape=(len(rhs),nv)).tocsr()
        self.rhs = np.array(rhs)
        self.labels = np.array(labels)

    def solve(self, load_gw=None):
        q = self.reference_load.copy() if load_gw is None else np.asarray(load_gw,float)
        if q.shape != (self.n,) or not np.isfinite(q).all() or (q<0).any():
            raise ValueError('Expected 24 nonnegative finite hourly grid requirements in GW')
        rhs = self.rhs.copy()
        rhs[self.reserve_rows] = -self.reserve_fraction*q
        res = linprog(self.cost,A_ub=self.upper,b_ub=rhs,A_eq=self.balance,
            b_eq=q-self.fixed,bounds=self.bounds,method='highs',
            options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        if not res.success:
            raise ValueError(f'Infeasible/failed dispatch {self.day}: {res.message}; load was not clipped and no slack was hidden')
        x = res.x.reshape(-1,self.n)
        k,m = self.segments,self.m
        h = x[:k].sum(axis=0); thermal=x[k:k+m]
        reserve=x[self.ng:self.ng+m+1]
        # q also enters reserve RHS; ignoring that term gives a wrong price.
        price = (res.eqlin.marginals-self.reserve_fraction*res.ineqlin.marginals[self.reserve_rows])*1000
        lb,ub = np.asarray(self.bounds).T
        dual = (res.eqlin.marginals@(q-self.fixed)+res.ineqlin.marginals@rhs
                +res.lower.marginals@lb+res.upper.marginals@ub)
        return dict(load=q,hydro=h,thermal=thermal,fixed=self.fixed,wind=x[k+m],solar=x[k+m+1],
            reserve=reserve.sum(axis=0),price=price,reservoir=self.data['initial_storage_mwh']/1000-np.cumsum(h),
            objective_million_brl=float(res.fun),
            thermal_variable_cost_million_brl=float(np.sum(thermal*np.array(self.data['thermal_cost_brl_mwh'])[:,None])/1000),
            hydro_opportunity_cost_million_brl=float(self.cost[:k*self.n]@res.x[:k*self.n]),
            thermal_schedule_cost_million_brl=float(self.cost[(self.ng+m+1)*self.n:]@res.x[(self.ng+m+1)*self.n:]),
            balance_error_gw=float(np.max(abs(self.balance@res.x+self.fixed-q))),
            inequality_violation_gw=float(max(0,np.max(self.upper@res.x-rhs))),
            bound_violation_gw=float(max(0,np.max(lb-res.x),np.max(res.x-ub))),
            primal_dual_gap_million_brl=float(abs(res.fun-dual)),
            reserve_binding_hours=int(np.sum(abs(res.ineqlin.residual[self.reserve_rows])<1e-7)),
            reserve_priced_hours=int(np.sum(abs(res.ineqlin.marginals[self.reserve_rows])>1e-7)),
            ramp_binding_constraints=int(np.sum((np.char.find(self.labels,'ramp')>=0)&(abs(res.ineqlin.marginals)>1e-7))),
            x=res.x)

    def solve_household_exchange(self, exchange_kw, baseline_kw):
        """Embed the CHANGE in residential net load in the fixed reference grid.

        Background = observed central requirement - reference household exchange.
        It contains nonresidential demand, losses/exchange reconciliation and
        mismatch between the typical household day and the selected ONS day.
        It is not an independently measured nonresidential series.
        """
        q,b = np.asarray(exchange_kw,float),np.asarray(baseline_kw,float)
        if q.shape != (24,) or b.shape != (24,) or not np.isfinite(np.r_[q,b]).all():
            raise ValueError('Supply 24 finite interval-average household kW values')
        return self.solve(self.reference_load+(q-b)*self.cfg['households']/1e6)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--day',default='2024-09-05')
    p.add_argument('--input',type=Path,help='CSV: exchange_kw_per_household,baseline_kw_per_household (24 hourly averages)')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); op=GridOperator(a.day)
    if a.input:
        data=np.genfromtxt(a.input,delimiter=',',names=True)
        r=op.solve_household_exchange(data['exchange_kw_per_household'],data['baseline_kw_per_household'])
    else:
        r=op.solve()
    columns=['hour','grid_requirement_gw','hydro_gw','thermal_gw','wind_gw','utility_solar_gw','reserve_gw','wholesale_brl_kwh']
    np.savetxt(a.output,np.column_stack([np.arange(24),r['load'],r['hydro'],r['thermal'].sum(axis=0)+r['fixed'],r['wind'],r['solar'],r['reserve'],r['price']/1000]),delimiter=',',header=','.join(columns),comments='')


if __name__=='__main__':
    main()
