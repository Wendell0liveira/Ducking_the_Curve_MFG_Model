"""Fine-time, one/four-subsystem LP with exact adaptive PWL epigraph cuts.

No price smoothing. Fine power profiles are energy-preserving reconstructions
of hourly observations, not new observations. Prices include dt and reserve RHS.
"""
from pathlib import Path
import sys, os, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent

def average_saved(values,starts,edges):
    ends=np.r_[starts[1:],24.]
    overlap=np.maximum(0,np.minimum(edges[1:,None],ends)-np.maximum(edges[:-1,None],starts))
    result=(overlap@values)/np.diff(edges)
    assert abs(result@np.diff(edges)-values@(ends-starts))<1e-10
    return result

def resample(hourly,edges,mode='reconstructed'):
    a=np.atleast_2d(hourly)
    if mode=='held':
        return np.array([average_saved(row,np.arange(24),edges) for row in a])
    # Interpolate cumulative energy, then integrate over target intervals.
    # Monotone cumulative PCHIP guarantees nonnegative power and exact hourly
    # energy at the original knots. No price curve is interpolated or filtered.
    cum=np.c_[np.zeros(len(a)),np.cumsum(a,axis=1)]
    f=PchipInterpolator(np.arange(25),cum,axis=1)
    out=np.diff(f(edges),axis=1)/np.diff(edges)
    assert np.min(out)>-1e-9
    assert np.max(abs(out@np.diff(edges)-a.sum(axis=1)))<1e-8
    return np.maximum(out,0)

class Operator:
    def __init__(self,n=288,blocks=800,regional=False,day='2024-09-05',mode='reconstructed',water_blocks=64,
                 ramp_mode='per_step'):
        self.n=n;self.dt=24/n;self.edges=np.linspace(0,24,n+1);self.centers=(self.edges[1:]+self.edges[:-1])/2
        self.blocks=blocks;self.regional=regional;self.day=day;self.mode=mode;self.water_blocks=water_blocks
        if ramp_mode not in ['per_step','hourly_average']:raise ValueError('Unknown ramp interpretation')
        self.ramp_mode=ramp_mode
        b=ROOT/'model_extensions/grid_operator_calibration/data'
        self.cfg=json.loads((b/'parameters.json').read_text());m=len(self.cfg['plants']);self.m=m
        if regional:
            c=json.loads((HERE/'data/regional.json').read_text());d=c['days'][day]
            self.nr=4;self.weights=np.array(c['household_region_weights']);self.names=c['subsystems']
            self.plant_regions=np.array(c['plant_regions']);self.incidence=np.array(c['incidence'])
            self.flow_caps=np.array(c['line_capacity_mw'])/1000
            self.henv=c['hydro_envelopes']
        else:
            d=json.loads((b/'days.json').read_text())[day];self.nr=1;self.weights=np.ones(1);self.names=['SIN']
            d=dict(d)
            for key in ['hydro_mw','hydro_capacity_mw','fixed_thermal_mw','wind_mw','solar_mw','central_requirement_mw']:
                d[key]=[d[key]]
            for key in ['initial_hydro_mw','initial_storage_mwh','storage_capacity_mwh']:d[key]=[d[key]]
            self.plant_regions=np.zeros(m,int);self.incidence=np.zeros((1,0));self.flow_caps=np.zeros(0)
            self.henv=[self.cfg['hydro_envelope']]
        self.data=d;nr=self.nr;self.ne=len(self.flow_caps)
        hour=np.minimum(self.centers.astype(int),23)
        self.hcap=np.array(d['hydro_capacity_mw'])[:,hour]/1000
        self.tcap=np.array(d['thermal_capacity_mw'])[:,hour]/1000
        self.reference=resample(np.array(d['central_requirement_mw'])/1000,self.edges,mode)
        self.fixed=resample(np.array(d['fixed_thermal_mw'])/1000,self.edges,mode)
        self.wind=resample(np.array(d['wind_mw'])/1000,self.edges,mode)
        self.solar=resample(np.array(d['solar_mw'])/1000,self.edges,mode)
        self.initial=np.r_[d['initial_hydro_mw'],d['initial_thermal_mw']]/1000
        self.S0=np.array(d['initial_storage_mwh'])/1000;self.Smax=np.array(d['storage_capacity_mwh'])/1000
        self.env=self.henv+self.cfg['plants'];self.up=np.array([e['ramp_up_mw_h'] for e in self.env])/1000
        self.down=np.array([e['ramp_down_mw_h'] for e in self.env])/1000
        self.minimum=np.array([e['minimum_mw'] for e in self.env])/1000
        self.caps=np.vstack([self.hcap,self.tcap]);self.rho=self.cfg['reserve_fraction']
        co=self.cfg['coefficients'];self.kappa=co['hydro_utilization_brl_mwh'];self.beta=co['reservoir_depletion_brl_mwh']
        self.a=co['intercept_brl_mwh']+self.beta*(1-self.S0/self.Smax)
        self.lower=np.zeros_like(self.caps);floor=np.minimum(self.minimum,self.initial)
        self.elapsed=np.full(n,self.dt);self.elapsed[0]=.5+self.dt/2
        for t in range(n):
            prior=self.initial if t==0 else self.lower[:,t-1]
            self.lower[:,t]=np.minimum(np.minimum(floor,self.caps[:,t]),prior+self.up*self.elapsed[t])
        if self.ramp_mode=='hourly_average':self.lower=np.minimum(floor[:,None],self.caps)
        self._build()

    def _build(self):
        n,nr,m=self.n,self.nr,self.m
        cursor=0
        def allocate(shape):
            nonlocal cursor
            count=int(np.prod(shape));v=np.arange(cursor,cursor+count).reshape(shape);cursor+=count;return v
        self.h=allocate((nr,n));self.g=allocate((m,n));self.w=allocate((nr,n));self.s=allocate((nr,n))
        self.reserve=allocate((nr+m,n));self.flow=allocate((self.ne,n));self.y=allocate((nr,n))
        self.z=allocate((nr,self.water_blocks));self.nv=cursor
        self.cost=np.zeros(cursor);self.lb=np.zeros(cursor);self.ub=np.full(cursor,np.inf)
        self.cost[self.h]=self.a[:,None]*self.dt/1000
        self.cost[self.g]=np.array(self.data['thermal_cost_brl_mwh'])[:,None]*self.dt/1000
        self.cost[self.y]=self.dt/1000
        self.lb[self.h]=self.lower[:nr];self.ub[self.h]=self.hcap
        self.lb[self.g]=self.lower[nr:];self.ub[self.g]=self.tcap
        self.ub[self.w]=self.wind;self.ub[self.s]=self.solar
        self.ub[self.reserve]=self.up[:,None]*self.cfg['reserve_response_hours']
        self.lb[self.flow]=-self.flow_caps[:,None];self.ub[self.flow]=self.flow_caps[:,None]
        self.Ecap=np.minimum(self.S0,self.hcap.sum(axis=1)*self.dt)
        self.zwidth=self.Ecap/self.water_blocks
        self.ub[self.z]=self.zwidth[:,None]
        self.zcost=self.beta/self.Smax
        self.cost[self.z]=(self.zcost[:,None]*(np.arange(self.water_blocks)+.5)*self.zwidth[:,None])/1000
        self.er=[];self.ec=[];self.ev=[];self.ur=[];self.uc=[];self.uv=[];self.rhs=[];self.labels=[]
        def eq(row,columns,values):
            self.er.extend([row]*len(columns));self.ec.extend(columns);self.ev.extend(values)
        def ub(columns,values,rhs,label):
            row=len(self.rhs);self.ur.extend([row]*len(columns));self.uc.extend(columns);self.uv.extend(values)
            self.rhs.append(rhs);self.labels.append(label)
        for r in range(nr):
            plants=np.flatnonzero(self.plant_regions==r)
            for t in range(n):
                eq(r*n+t,[self.h[r,t],self.w[r,t],self.s[r,t],*self.g[plants,t],*self.flow[:,t]],
                    [1,1,1,*np.ones(len(plants)),*self.incidence[r]])
            eq(nr*n+r,[*self.h[r],*self.z[r]],[*np.full(n,self.dt),*np.full(self.water_blocks,-1.)])
        self.eq=sparse.coo_matrix((self.ev,(self.er,self.ec)),shape=(nr*n+nr,self.nv)).tocsr()
        resources=np.vstack([self.h,self.g]);previous_caps=np.c_[np.maximum(self.initial,self.caps[:,0]),self.caps[:,:-1]]
        self.allowed_down=np.maximum(self.down[:,None]*self.elapsed,previous_caps-self.caps)
        for g in range(nr+m):
            for t in range(n):
                idx=resources[g,t]
                ub([idx,self.reserve[g,t]],[1,1],self.caps[g,t],'headroom')
                if self.ramp_mode=='hourly_average':continue
                if t:
                    ub([idx,resources[g,t-1]],[1,-1],self.up[g]*self.dt,'up')
                    ub([idx,resources[g,t-1]],[-1,1],self.allowed_down[g,t],'down')
                else:
                    ub([idx],[1],self.initial[g]+self.up[g]*self.elapsed[t],'up')
                    ub([idx],[-1],self.allowed_down[g,t]-self.initial[g],'down')
        if self.ramp_mode=='hourly_average':
            # The source envelopes were estimated from hourly average output.
            # Preserve exactly that measurement scale; do not infer engineering
            # minute ramp ratings by dividing an observed hourly change by 60.
            A=np.maximum(0,np.minimum(np.arange(1,25)[:,None],self.edges[1:])-np.maximum(np.arange(24)[:,None],self.edges[:-1]))
            self.hour_average=A
            hc=self.caps@A.T
            for g in range(nr+m):
                for hour in range(24):
                    co=A[hour]-(A[hour-1] if hour else 0)
                    idx=np.flatnonzero(abs(co)>1e-12)
                    ub(list(resources[g,idx]),list(co[idx]),self.up[g]+(self.initial[g] if hour==0 else 0),'hourly_up')
                    prev=hc[g,hour-1] if hour else max(self.initial[g],hc[g,0])
                    down=max(self.down[g],prev-hc[g,hour])
                    ub(list(resources[g,idx]),list(-co[idx]),down-(self.initial[g] if hour==0 else 0),'hourly_down')
        self.reserve_rows=[]
        for t in range(n):
            self.reserve_rows.append(len(self.rhs));ub(list(self.reserve[:,t]),[-1.]*(nr+m),0,'reserve')
        self.rhs=np.array(self.rhs);self.labels=np.array(self.labels)
        self.upper=sparse.coo_matrix((self.uv,(self.ur,self.uc)),shape=(len(self.rhs),self.nv)).tocsr()
        self.bounds=list(zip(self.lb,self.ub))

    def solve(self,q=None):
        tic=time.perf_counter();q=self.reference.copy() if q is None else np.asarray(q)
        assert q.shape==(self.nr,self.n) and np.min(q)>=0
        rhs=self.rhs.copy();rhs[self.reserve_rows]=-self.rho*q.sum(axis=0)
        eqrhs=np.r_[(q-self.fixed).ravel(),np.zeros(self.nr)]
        # Omitted hydro epigraph cuts are separated exactly against a fixed
        # K-segment LP. This is constraint generation, not economic smoothing.
        cuts=set(getattr(self,'_cut_cache',set()))
        if not cuts:
            for r in range(self.nr):
                for t in range(self.n):
                    for j in [0,self.blocks//4,self.blocks//2,3*self.blocks//4,self.blocks-1]:cuts.add((r,t,j))
        max_missing=0.
        for iteration in range(50):
            cr=[];cc=[];cv=[];bounds=[]
            for i,(r,t,j) in enumerate(sorted(cuts)):
                cr.extend([i,i]);cc.extend([self.h[r,t],self.y[r,t]])
                cv.extend([self.kappa*(j+.5)/self.blocks,-1.])
                bounds.append(self.kappa*self.hcap[r,t]*j*(j+1)/(2*self.blocks**2))
            extra=sparse.coo_matrix((cv,(cr,cc)),shape=(len(cuts),self.nv)).tocsr()
            mat=sparse.vstack([self.upper,extra],format='csr');rr=np.r_[rhs,bounds]
            res=linprog(self.cost,A_ub=mat,b_ub=rr,A_eq=self.eq,b_eq=eqrhs,bounds=self.bounds,
                method='highs',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
            if not res.success:raise ValueError(res.message)
            H=res.x[self.h];j=np.minimum(self.blocks-1,np.maximum(0,np.floor(H/self.hcap*self.blocks).astype(int)))
            exact=self.kappa*(j+.5)/self.blocks*H-self.kappa*self.hcap*j*(j+1)/(2*self.blocks**2)
            missing=exact-res.x[self.y];max_missing=float(max(0,missing.max()))
            bad=np.argwhere(missing>2e-6)
            if len(bad)==0:break
            before=len(cuts)
            for r,t in bad:
                for jj in [j[r,t]-1,j[r,t],j[r,t]+1]:
                    if 0<=jj<self.blocks:cuts.add((int(r),int(t),int(jj)))
            assert len(cuts)>before
        else:raise RuntimeError('Epigraph separation did not converge')
        self._cut_cache=cuts
        p=(res.eqlin.marginals[:self.nr*self.n].reshape(self.nr,self.n)
           -self.rho*res.ineqlin.marginals[self.reserve_rows][None,:])*1000/self.dt
        energy=H.sum(axis=1)*self.dt
        finite=np.isfinite(self.ub)
        dual=res.eqlin.marginals@eqrhs+res.ineqlin.marginals@rr+res.lower.marginals@self.lb+res.upper.marginals[finite]@self.ub[finite]
        out=dict(hour=self.centers,load=q,hydro=H,thermal=res.x[self.g],fixed=self.fixed,
            wind=res.x[self.w],solar=res.x[self.s],flow=res.x[self.flow],reserve=res.x[self.reserve],
            reservoir=self.S0[:,None]-np.cumsum(H,axis=1)*self.dt,price_regions=p,price=self.weights@p,
            objective=float(res.fun),release=energy,cut_iterations=iteration+1,cuts=len(cuts),
            omitted_cut_max_violation=max_missing,objective_upper_gap_bound=float(np.maximum(missing,0).sum()*self.dt/1000),
            balance_error=float(max(abs(self.eq@res.x-eqrhs))),inequality_violation=float(max(0,max(mat@res.x-rr))),
            dual_gap=float(abs(res.fun-dual)),solve_seconds=time.perf_counter()-tic,
            binding_line_intervals=int(np.sum(abs(abs(res.x[self.flow])-self.flow_caps[:,None])<1e-7)),
            x=res.x)
        return out

    def seed(self,result):
        """Cache valid LP cuts near an earlier solution, without restricting it.

        Every solve still separates all omitted cuts, so this only saves work.
        """
        H=np.asarray(result['hydro'])
        if H.shape[0]!=self.nr:return
        timegrid=np.asarray(result['hour'])
        H=np.array([np.interp(self.centers,timegrid,row) for row in H])
        indices=np.clip(np.floor(H/self.hcap*self.blocks).astype(int),0,self.blocks-1)
        cuts=set(getattr(self,'_cut_cache',set()))
        for r in range(self.nr):
            for t in range(self.n):
                for j in range(max(0,indices[r,t]-2),min(self.blocks,indices[r,t]+3)):
                    cuts.add((r,t,j))
        self._cut_cache=cuts

    def household_load(self,q,q0):
        delta=self.cfg['households']/1e6*(np.asarray(q)-np.asarray(q0))
        return self.reference+self.weights[:,None]*delta

    def check(self,r):
        supply=r['hydro']+r['fixed']+r['wind']+r['solar']+self.incidence@r['flow']
        for region in range(self.nr):supply[region]+=r['thermal'][self.plant_regions==region].sum(axis=0)
        assert np.max(abs(supply-r['load']))<1e-6
        g=np.vstack([r['hydro'],r['thermal']]);d=np.diff(np.c_[self.initial,g],axis=1)
        if self.ramp_mode=='per_step':
            assert np.max(d-self.up[:,None]*self.elapsed)<1e-6
            assert np.max(-d-self.allowed_down)<1e-6
        else:
            gh=g@self.hour_average.T;ch=self.caps@self.hour_average.T
            dh=np.diff(np.c_[self.initial,gh],axis=1)
            prev=np.c_[np.maximum(self.initial,ch[:,0]),ch[:,:-1]]
            assert np.max(dh-self.up[:,None])<1e-6
            assert np.max(-dh-np.maximum(self.down[:,None],prev-ch))<1e-6
        assert np.min(g-self.lower)>-1e-6 and np.max(g-self.caps)<1e-6
        assert np.max(g+r['reserve']-self.caps)<1e-6
        assert np.max(r['reserve']-self.up[:,None]*self.cfg['reserve_response_hours'])<1e-6
        assert np.min(r['reserve'].sum(axis=0)-self.rho*r['load'].sum(axis=0))>-1e-6
        assert np.min(r['reservoir'])>=-1e-7
        assert r['dual_gap']<1e-5 and r['objective_upper_gap_bound']<1e-6
        # Independently reconstruct the full PWL economic objective from the
        # physical dispatch, including dt and the daily water accounting.
        H=r['hydro'];j=np.clip(np.floor(H/self.hcap*self.blocks).astype(int),0,self.blocks-1)
        flexibility=self.kappa*(j+.5)/self.blocks*H-self.kappa*self.hcap*j*(j+1)/(2*self.blocks**2)
        physical=(np.sum(r['thermal']*np.array(self.data['thermal_cost_brl_mwh'])[:,None])
                  +np.sum(self.a[:,None]*H+flexibility))*self.dt/1000
        E=H.sum(axis=1)*self.dt
        filled=np.clip(E[:,None]-self.zwidth[:,None]*np.arange(self.water_blocks),0,self.zwidth[:,None])
        water_extra=np.sum(filled*(self.beta/self.Smax)[:,None]
                           *(np.arange(self.water_blocks)+.5)*self.zwidth[:,None])/1000
        assert abs(physical+water_extra-r['objective'])<2e-6
