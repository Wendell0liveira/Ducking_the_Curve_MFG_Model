"""Smooth capacity-constrained hydrothermal value and exact price sensitivities.

Physical costs and capacity data come from the archived LP. Regularization
parameters have separate units and roles; they are never fitted by a solver.
"""
import argparse,csv,json,sys
from pathlib import Path
from operator_dispatch import Operator,np
from scipy.special import expit,xlogy

ROOT=Path(__file__).resolve().parents[1]

class RegularizedOperator:
    def __init__(self,data_dir=ROOT/'data/processed/operator',*,family='entropy',
                 generation_width=None,renewable_width=None,
                 water_width=None,reservoir_weight=None,barrier_floor=None,warm_start=False):
        self.lp=Operator(data_dir);self.dt=self.lp.dt;self.n=self.lp.n
        parameters=Path(data_dir)/'regularization.csv'
        configured=next(csv.DictReader(parameters.open())) if parameters.exists() else {}
        def setting(value,column):
            if value is not None:return float(value)
            if column not in configured:raise ValueError(f'Missing explicit regularization setting: {column}')
            return float(configured[column])
        generation_width=setting(generation_width,'generation_width_brl_kwh')
        renewable_width=setting(renewable_width,'renewable_width_brl_kwh')
        water_width=setting(water_width,'water_width_kwh')
        reservoir_weight=setting(reservoir_weight,'reservoir_weight_brl')
        barrier_floor=setting(barrier_floor,'barrier_floor_brl_kwh')
        self.family=family
        if family not in ('entropy','log_barrier'):raise ValueError('Unknown regularization family')
        values=np.array([generation_width,renewable_width,water_width,reservoir_weight,barrier_floor],float)
        if not np.all(np.isfinite(values)) or np.any(values<=0):raise ValueError('Positive finite regularization parameters required')
        self.mu=np.array([generation_width]*4+[renewable_width]*2)
        self.width=water_width;self.reserve_weight=reservoir_weight
        self.floor=barrier_floor
        self.warm_start=bool(warm_start);self._warm_price=None;self._warm_alpha=None
        self._warm_logit=None;self._warm_difference=None
        c=self.lp.cfg;self.scale=self.lp.scale
        self.caps=np.column_stack([np.full(self.n,c['hydro_power_mw']),
            *[np.full(self.n,x) for x in c['thermal_capacities_mw']],self.lp.wind,self.lp.solar])
        self.costs=np.array([0,*c['thermal_costs_brl_mwh'],0,0])*self.scale/1000
        self.a,self.b=np.array(c['water_slopes_brl_mwh'])*self.scale/1000
        self.knot=c['water_knot_release_mwh'];self.storage=c['initial_hydro_storage_mwh']

    def water(self,e):
        if e>=self.storage:return np.inf,np.inf,np.inf
        z=(e-self.knot)/self.width
        value=self.a*e+(self.b-self.a)*self.width*(np.logaddexp(0,z)-np.logaddexp(0,-self.knot/self.width))
        value-=self.reserve_weight*np.log1p(-e/self.storage)
        slope=self.a+(self.b-self.a)*expit(z)+self.reserve_weight/(self.storage-e)
        curvature=(self.b-self.a)*expit(z)*expit(-z)/self.width+self.reserve_weight/(self.storage-e)**2
        return value,slope,curvature

    def _supply(self,price,costs):
        t=(price[:,None]-costs)/self.mu
        if self.family=='entropy':
            # Solve mu*t + 2*nu*sinh(t) = price-cost. The tiny logarithmic
            # floor prevents unresolved, exponentially narrow price transitions.
            difference=price[:,None]-costs
            magnitude=np.abs(difference)
            z=np.minimum(magnitude/self.mu,np.arcsinh(magnitude/(2*self.floor)))
            if self.warm_start and self._warm_logit is not None and self._warm_logit.shape==z.shape:
                # Since f'(z)>=mu, this remains an upper bound on the new root.
                upper=self._warm_logit+np.maximum(magnitude-self._warm_difference,0)/self.mu
                z=np.minimum(z,upper)
            for _ in range(20):
                residual=self.mu*z+2*self.floor*np.sinh(z)-magnitude
                step=residual/(self.mu+2*self.floor*np.cosh(z))
                z-=step
                if np.max(abs(step))<1e-13:break
            if self.warm_start:
                self._warm_logit=z.copy();self._warm_difference=magnitude.copy()
            t=np.sign(difference)*z
            y=expit(t);complement=expit(-t)
            mobility=self.caps*y*complement/(self.mu+2*self.floor*np.cosh(t))
        else:
            y=.5+t/(2*(2+np.hypot(t,2)));complement=1-y
            mobility=self.caps/self.mu*(y*complement)**2/(y*y+complement*complement)
        return self.caps*y,y,complement,mobility

    def _at_shadow(self,q,alpha,prox_signal=None,eta=None):
        costs=self.costs.copy();costs[0]=alpha;load=q-self.lp.fixed
        low=np.full(self.n,-1.);high=np.full(self.n,max(4.,alpha+1))
        for _ in range(60):
            bad=self._supply(low,costs)[0].sum(axis=1)>load
            if not bad.any():break
            low[bad]=2*low[bad]-1
        for _ in range(60):
            bad=self._supply(high,costs)[0].sum(axis=1)<load
            if not bad.any():break
            high[bad]=2*high[bad]+1
        if prox_signal is not None:
            low=prox_signal+eta*(load-self.caps.sum(axis=1));high=prox_signal+eta*load
        price=(low+high)/2
        if self.warm_start and self._warm_price is not None:
            price=np.clip(self._warm_price,low,high)
        for iteration in range(110):
            x,y,complement,mobility=self._supply(price,costs)
            residual=x.sum(axis=1)-load;derivative=mobility.sum(axis=1)
            if prox_signal is not None:
                residual=residual+(price-prox_signal)/eta;derivative=derivative+1/eta
            # Small smoothing can make supply almost flat between merit blocks:
            # a fixed 2e-14 load tolerance then permits visible price noise.
            # Resolve balance to load arithmetic precision as well as the
            # unavoidable price-spacing error in steep supply intervals.
            balance_tolerance=np.maximum(np.maximum(2e-16,8*np.spacing(abs(load))),
                                         4*np.spacing(abs(price))*derivative)
            done=abs(residual)<=balance_tolerance
            if done.all():break
            low=np.where(residual<0,price,low);high=np.where(residual>=0,price,high)
            with np.errstate(divide='ignore',invalid='ignore'):
                proposal=price-residual/derivative
            proposal=np.where(np.isfinite(proposal)&(proposal>low)&(proposal<high),proposal,(low+high)/2)
            if iteration>=25:proposal=(low+high)/2
            price=np.where(done,price,proposal)
        else:raise RuntimeError(f'Price balance Newton solve did not converge: {np.max(abs(residual)):.3e}')
        return price,x,y,complement,mobility,float(self.dt@x[:,0])

    def _dispatch(self,q,prox_signal=None,eta=None):
        lo=self.a;hi=self.b+1
        for _ in range(60):
            e=self._at_shadow(q,hi,prox_signal,eta)[-1]
            if e<self.storage and hi>=self.water(e)[1]:break
            hi=2*hi+1
        else:raise ValueError('No strictly feasible reservoir solution')
        alpha=(lo+min(hi,self.b))/2
        if self.warm_start and self._warm_alpha is not None and lo<self._warm_alpha<hi:
            alpha=self._warm_alpha
        for iteration in range(90):
            state=self._at_shadow(q,alpha,prox_signal,eta);mobility=state[-2];e=state[-1]
            if e>=self.storage:
                lo=alpha;alpha=(lo+hi)/2;continue
            _,slope,curvature=self.water(e);residual=alpha-slope
            # Near a binding reservoir, subtracting e from storage limits the
            # attainable water-gradient accuracy. Accept only within the same
            # explicit 1e-8 KKT threshold used by the outer solver, retaining
            # the evaluated alpha/state pair (not an unevaluated next step).
            if abs(residual)<1e-9 or (iteration==89 and abs(residual)<1e-8):break
            if residual<0:lo=alpha
            else:hi=alpha
            A=mobility.sum(axis=1);H=mobility[:,0]
            denominator=A if prox_signal is None else A+1/eta
            K=H*(1-H/denominator)
            proposal=alpha-residual/(1+curvature*(self.dt@K))
            alpha=proposal if np.isfinite(proposal) and lo<proposal<hi else (lo+hi)/2
        else:raise RuntimeError(f'Water shadow Newton solve did not converge: {residual:.3e}')
        if self.warm_start:
            self._warm_alpha=alpha;self._warm_price=state[0].copy()
        return alpha,state

    def proximal_price(self,q,signal,eta):
        q=self.lp._vector(q);signal=self.lp._vector(signal)
        if not np.isfinite(eta) or eta<=0:raise ValueError('Invalid proximal step')
        alpha,state=self._dispatch(q,signal,eta)
        price,x=state[:2];load=self.lp.fixed+x.sum(axis=1)
        return dict(price=price,load=load,water_shadow=alpha,
                    residual=float(np.max(abs(price-signal+eta*(load-q)))))

    def solve(self,q,bill_demand=None):
        q=self.lp._vector(q);load=q-self.lp.fixed
        if np.any(load<=0) or np.any(load>=self.caps.sum(axis=1)):
            raise ValueError('Load is outside the strictly feasible power domain')
        alpha,state=self._dispatch(q);price,x,y,complement,mobility,e=state
        wvalue,wslope,wcurv=self.water(e)
        A=mobility.sum(axis=1);H=mobility[:,0]
        if np.any(A<=0):raise FloatingPointError('Unresolved capacity transition; increase arithmetic precision or smoothing')
        coupling=H/A;K=H*(1-coupling);denom=1/wcurv+self.dt@K
        if self.family=='entropy':
            penalty=self.mu*(np.log(2)+xlogy(y,y)+xlogy(complement,complement))-self.floor*np.log(4*y*complement)
        else:penalty=-self.mu*np.log(4*y*complement)
        generation_penalty=float(self.dt@np.sum(self.caps*penalty,axis=1))
        water_lp=max(self.a*e,self.b*e-(self.b-self.a)*self.knot)
        immediate=float(self.dt@(x@self.costs));physical=immediate+water_lp
        result=dict(price=price,x=x,energy=e,alpha=alpha,A=A,b=coupling,denom=denom,
            smooth_cost=immediate+wvalue+generation_penalty,physical_cost=physical,
            immediate_cost=immediate,physical_water_cost=water_lp,smooth_water_cost=wvalue,
            generation_penalty=generation_penalty,balance_error=float(np.max(abs(x.sum(axis=1)-load))),
            water_stationarity_error=abs(alpha-wslope),reservoir_margin=self.storage-e,
            min_power_margin=float(min(load.min(),(self.caps.sum(axis=1)-load).min())))
        billed=q if bill_demand is None else self.lp._vector(bill_demand)
        result['impact']=self.hvp(result,billed);result['signal']=price+result['impact']
        # Diagonal local bill-curvature estimate, used only for iteration
        # preconditioning. Exact price derivatives above retain water coupling.
        t=np.log(y/complement)
        denominator=self.mu+2*self.floor*np.cosh(t)
        dm=mobility*(1-2*y-2*self.floor*np.sinh(t)/denominator)/denominator
        result['bill_curvature_diagonal']=2/A-billed*dm.sum(axis=1)/A**3
        result['bill']=float(self.dt@(price*billed))
        return result

    def hvp(self,result,v):
        v=self.lp._vector(v)
        return v/result['A']+result['b']*(self.dt@(result['b']*v))/result['denom']

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/processed/operator')
    p.add_argument('--family',default='entropy')
    p.add_argument('--generation-width',type=float);p.add_argument('--renewable-width',type=float)
    p.add_argument('--water-width',type=float);p.add_argument('--reservoir-weight',type=float)
    p.add_argument('--barrier-floor',type=float)
    p.add_argument('--proximal-step',type=float,default=0.)
    a=p.parse_args();op=RegularizedOperator(a.data_dir,family=a.family,generation_width=a.generation_width,
        renewable_width=a.renewable_width,water_width=a.water_width,reservoir_weight=a.reservoir_weight,barrier_floor=a.barrier_floor)
    inputs=np.loadtxt(a.input,delimiter=',',ndmin=2)
    q=inputs[:,0];billed=inputs[:,1] if inputs.shape[1]>1 else q;r=op.solve(q,billed)
    prox=op.proximal_price(q,inputs[:,2],a.proximal_step) if a.proximal_step>0 else dict(price=r['price'],load=q,residual=0.)
    matrix=np.column_stack([q,r['price'],r['signal'],r['x'],
        *[np.full(op.n,r[k]) for k in ['smooth_cost','physical_cost','bill','balance_error','water_stationarity_error','min_power_margin']],
        *[np.full(op.n,r[k]) for k in ['immediate_cost','physical_water_cost','smooth_water_cost','generation_penalty']],
        prox['price'],prox['load'],np.full(op.n,prox['residual']),
        op.lp.fixed,op.lp.wind,op.lp.solar,op.storage-np.cumsum(op.dt*r['x'][:,0]),np.full(op.n,op.scale),r['bill_curvature_diagonal']])
    np.savetxt(a.output,matrix,delimiter=',',fmt='%.17g')
if __name__=='__main__':main()
