"""Smooth regional dispatch, full sparse KKT sensitivity and VPP bill signal.

The fine LP's underlying hydro/water quadratic curves are evaluated directly;
generation entropy and explicit barriers control proximity to the exact LP.
No scalar-reservoir derivative formula is used.
"""
from pathlib import Path
import sys,importlib.util,time,json
import hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
spec=importlib.util.spec_from_file_location('ons_fine_core',ROOT/'model_extensions/ons_fine_dispatch/dispatch.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
np=core.np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.linalg import splu
from settings import ENTROPY,BARRIER

class SmoothOperator:
    def __init__(self,n=288,entropy=ENTROPY,barrier=BARRIER,day='2024-09-05',full_reserve=True):
        self.op=op=core.Operator(n=n,blocks=800,regional=True,day=day,ramp_mode='hourly_average')
        self.n=n;self.dt=op.dt;self.edges=op.edges;self.entropy=entropy;self.barrier=barrier
        self.S=op.cfg['households']/1e6;self.scale=2.9606004068267104
        nr,m=op.nr,op.m
        self.full_reserve=full_reserve
        keep=np.r_[op.h.ravel(),op.g.ravel(),op.w.ravel(),op.s.ravel(),
                   op.reserve.ravel() if full_reserve else np.zeros(0,dtype=int),op.flow.ravel()]
        lb=op.lb[keep];ub=op.ub[keep].copy()
        if full_reserve:
            reserve_start=(nr+m+2*nr)*n
            ub[reserve_start:reserve_start+(nr+m)*n]=np.minimum(ub[reserve_start:reserve_start+(nr+m)*n],(op.caps-op.lower).ravel())
        # Reserve is forced to zero where fixed output exhausts availability.
        self.keep=keep;self.original_lb=lb;self.original_ub=ub
        self.free=np.flatnonzero(ub-lb>1e-12)
        self.lo=np.r_[lb[self.free],np.zeros(nr)]
        self.width=np.r_[(ub-lb)[self.free],op.Ecap]
        nv=len(self.free)+nr;self.nv=nv
        self.recover=sparse.coo_matrix((np.ones(len(self.free)),(self.free,np.arange(len(self.free)))),shape=(len(keep),nv)).tocsr()
        oldB=op.eq[:nr*n,keep]
        B=sparse.hstack([oldB[:,self.free],sparse.csr_matrix((nr*n,nr))],format='csr')
        water=sparse.lil_matrix((nr,nv))
        local={int(v):i for i,v in enumerate(keep)}
        free_index={int(v):i for i,v in enumerate(self.free)}
        for r in range(nr):
            for v in op.h[r]:
                k=local[int(v)]
                if k in free_index:water[r,free_index[k]]=-op.dt
            water[r,len(self.free)+r]=1
        B=sparse.vstack([B,water.tocsr()],format='csr')
        self.Bfixed=np.r_[oldB@lb,-np.array([lb[[local[int(v)] for v in op.h[r]]].sum()*op.dt for r in range(nr)])]
        U0=op.upper[:,keep]
        U=sparse.hstack([U0[:,self.free],sparse.csr_matrix((len(op.rhs),nr))],format='csr')
        norms=np.asarray(abs(U)@self.width).ravel()
        # Reserve allocation has no economic cost. Eliminate its auxiliary
        # variables and inactive feasibility inequalities, then certify strict
        # reserve feasibility of every optimum below. If the test fails this
        # reduced solve cannot be accepted or differentiated.
        eligible=np.ones(len(op.labels),dtype=bool) if full_reserve else ~np.isin(op.labels,['headroom','reserve'])
        self.urows=np.flatnonzero((norms>1e-12)&eligible)
        self.Ufixed=U0@lb;self.U=U[self.urows]
        self.bscale=np.maximum(np.asarray(abs(B)@self.width).ravel(),.001)
        self.uscale=np.maximum(norms[self.urows],.001)
        BW=B@sparse.diags(self.width);UW=self.U@sparse.diags(self.width)
        self.B=sparse.diags(1/self.bscale)@BW
        self.Un=sparse.diags(1/self.uscale)@UW
        self.ne=len(self.bscale);self.ns=len(self.uscale)
        self.A=sparse.vstack([sparse.hstack([self.B,sparse.csr_matrix((self.ne,self.ns))]),
                              sparse.hstack([self.Un,sparse.eye(self.ns)])],format='csr')
        self.D=sparse.lil_matrix((self.ne+self.ns,n))
        for r in range(nr):
            ids=r*n+np.arange(n)
            self.D[ids,np.arange(n)]=self.S*op.weights[r]/self.bscale[ids]
        rowmap={int(row):i for i,row in enumerate(self.urows)}
        for t,row in enumerate(op.reserve_rows):
            if row in rowmap:
                i=rowmap[row];self.D[self.ne+i,t]=-op.rho*self.S/self.uscale[i]
        self.D=self.D.tocsr()
        self.linear=np.r_[op.cost[keep][self.free],np.zeros(nr)]*self.scale/self.S
        self.quad=np.zeros(nv)
        self.entcap=np.zeros(nv);self.entweight=np.zeros(nv)
        gen=set(np.r_[op.h.ravel(),op.g.ravel(),op.w.ravel(),op.s.ravel()].tolist())
        hmap={int(v):(r,t) for r in range(nr) for t,v in enumerate(op.h[r])}
        for j,k in enumerate(self.free):
            orig=int(keep[k])
            if orig in hmap:
                r,t=hmap[orig];self.quad[j]=op.kappa/op.hcap[r,t]*op.dt*self.scale/(1000*self.S)
            if orig in gen:
                self.entcap[j]=op.ub[orig];self.entweight[j]=op.dt/self.S
        self.quad[-nr:]=op.beta/op.Smax*self.scale/(1000*self.S)
        self.bound_weight=self.width/self.S*op.dt
        self.bound_weight[-nr:]=self.width[-nr:]/self.S
        self.slack_weight=self.uscale/self.S*op.dt
        hourly=np.char.find(op.labels[self.urows].astype(str),'hourly')>=0
        self.slack_weight[hourly]=self.uscale[hourly]/self.S
        self.active_entropy=self.entcap>0
        self.previous=None
        self.cache_path=ROOT/f'results/diagnostics/ons_smooth_adoption_20261102/warm_{n}_{int(full_reserve)}.npz'
        self.fingerprint=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+str((n,entropy,barrier,day,full_reserve))
        if self.cache_path.exists():
            cached=np.load(self.cache_path)
            # A warm point is only an initialization, never a reused solution.
            # Matching dimensions and strict coordinate positivity are enough;
            # every new solve rechecks all equations and KKT conditions.
            cv=cached['v']
            if len(cv)==self.nv+self.ns and np.min(cv)>0 and np.max(cv[:self.nv])<1:
                self.previous=dict(v=cached['v'].copy(),b=cached['b'].copy())
        # Independent campaign processes must never overwrite one another's
        # warm points. A historical point is only an initialization.
        import os
        key=hashlib.sha256(str((n,entropy,barrier,day,full_reserve)).encode()).hexdigest()[:12]
        self.cache_path=ROOT/f'results/diagnostics/regional_dispatch_cache/warm_{key}_{os.getpid()}.npz'

    def rhs(self,q,baseline):
        load=self.op.household_load(q,baseline)
        b=np.r_[(load-self.op.fixed).ravel(),np.zeros(self.op.nr)]
        rhs=self.op.rhs.copy();rhs[self.op.reserve_rows]=-self.op.rho*load.sum(axis=0)
        return np.r_[(b-self.Bfixed)/self.bscale,(rhs-self.Ufixed)[self.urows]/self.uscale]

    def objective(self,v,barrier):
        z=v[:self.nv];s=v[self.nv:]
        if min(z.min(),(1-z).min(),s.min())<=0:return np.inf,None,None
        x=self.lo+self.width*z
        f=float(self.linear@x+.5*self.quad@(x*x))
        g=self.width*(self.linear+self.quad*x);h=self.width*self.width*self.quad
        ids=self.active_entropy;y=x[ids]/self.entcap[ids]
        e=self.entropy*self.entweight[ids]
        f+=float(np.sum(e*self.entcap[ids]*(y*np.log(y)+(1-y)*np.log1p(-y))))
        g[ids]+=e*self.width[ids]*np.log(y/(1-y))
        h[ids]+=e*self.width[ids]**2*(1/x[ids]+1/(self.entcap[ids]-x[ids]))
        bw=barrier*self.bound_weight;sw=barrier*self.slack_weight
        f-=float(bw@(np.log(z)+np.log1p(-z))+sw@np.log(s))
        g+=bw*(-1/z+1/(1-z));h+=bw*(1/z**2+1/(1-z)**2)
        return f,np.r_[g,-sw/s],np.r_[h,sw/s**2]

    def ipopt_initialization(self,v,b):
        """Native primal-dual solve; final precision is checked by our own KKT."""
        import casadi as ca
        if not hasattr(self,'nlp_solver'):
            V=ca.MX.sym('dispatch',len(v));P=ca.MX.sym('load_rhs',len(b))
            z=V[:self.nv];sl=V[self.nv:]
            x=ca.DM(self.lo)+ca.times(ca.DM(self.width),z)
            f=ca.dot(ca.DM(self.linear),x)+.5*ca.dot(ca.DM(self.quad),x*x)
            ids=np.flatnonzero(self.active_entropy).tolist()
            y=x[ids]/ca.DM(self.entcap[ids])
            coeff=ca.DM(self.entropy*self.entweight[ids]*self.entcap[ids])
            f+=ca.dot(coeff,y*ca.log(y)+(1-y)*ca.log(1-y))
            f-=self.barrier*ca.dot(ca.DM(self.bound_weight),ca.log(z)+ca.log(1-z))
            f-=self.barrier*ca.dot(ca.DM(self.slack_weight),ca.log(sl))
            a=self.A.tocsc();sp=ca.Sparsity(a.shape[0],a.shape[1],a.indptr.tolist(),a.indices.tolist())
            mat=ca.DM(sp,a.data.tolist())
            options={'print_time':False,'ipopt.print_level':getattr(self,'nlp_verbose',0),'ipopt.sb':'yes',
                'ipopt.max_iter':getattr(self,'native_iteration_limit',300),'ipopt.tol':1e-9,'ipopt.acceptable_tol':1e-8,
                'ipopt.constr_viol_tol':1e-10,'ipopt.bound_relax_factor':0.,
                'ipopt.mu_strategy':'adaptive','ipopt.mu_min':1e-24,
                'ipopt.bound_push':1e-15,'ipopt.bound_frac':1e-15,
                'ipopt.warm_start_init_point':'yes','ipopt.warm_start_bound_push':1e-15,
                'ipopt.warm_start_bound_frac':1e-15,'ipopt.warm_start_mult_bound_push':1e-15}
            self.nlp_solver=ca.nlpsol('regional_dispatch','ipopt',dict(x=V,p=P,f=f,g=mat@V-P),options)
        kwargs=dict(x0=v,p=b,lbg=0.,ubg=0.,lbx=np.zeros(len(v)),
            ubx=np.r_[np.ones(self.nv),np.full(self.ns,np.inf)])
        if hasattr(self,'nlp_previous'):
            kwargs.update(lam_g0=self.nlp_previous['lam_g'],lam_x0=self.nlp_previous['lam_x'])
        print('NATIVE REGIONAL SOLVE',self.n,flush=True)
        result=self.nlp_solver(**kwargs);self.nlp_previous=result
        point=np.array(result['x']).ravel()
        if min(point.min(),(1-point[:self.nv]).min())<=0:raise RuntimeError('Native regional solve left the barrier domain')
        print('NATIVE REGIONAL STATUS',self.nlp_solver.stats()['return_status'],flush=True)
        # IPOPT's factor buffers are only needed for this initialization.
        # Retain its small primal/dual result for a future warm start.
        del self.nlp_solver
        return point

    def factor(self,h):
        inv=1/h
        M=(self.A@sparse.diags(inv)@self.A.T).tocsc()
        scale=1/np.sqrt(M.diagonal())
        K=(sparse.diags(scale)@M@sparse.diags(scale)).tocsc()
        fac=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        def solve(r):
            weights=scale[:,None] if np.ndim(r)>1 else scale
            rhs=weights*r
            sol=fac.solve(rhs)
            for _ in range(2):sol+=fac.solve(rhs-K@sol)
            return weights*sol
        def newton(g,primal):
            lam=solve(self.A@(inv*g)-primal)
            step=inv*(self.A.T@lam-g)
            for _ in range(5):
                rd=g+h*step-self.A.T@lam
                rp=self.A@step+primal
                dl=solve(self.A@(inv*rd)-rp)
                step+=inv*(self.A.T@dl-rd);lam+=dl
            return step,lam
        return inv,solve,newton

    def load_warm_point(self,b):
        if self.previous is None or max(abs(self.previous['b']-b))>1e-3:
            # A nearby validated warm point avoids an unnecessary large native
            # initialization after a restart. It is always solved and checked
            # again at the requested load and current coefficients.
            best=np.inf if self.previous is None else float(max(abs(self.previous['b']-b)))
            prefix='_'.join(self.cache_path.stem.split('_')[:2])
            dated=[]
            for path in self.cache_path.parent.glob(prefix+'_*.npz'):
                if len(path.stem.split('_'))!=3:continue
                try:dated.append((path.stat().st_mtime,path))
                except OSError:continue
            for _,path in sorted(dated,reverse=True)[:30]:
                try:
                    with np.load(path) as data:
                        cb=data['b'];cv=data['v']
                        if len(cb)!=len(b) or len(cv)!=self.nv+self.ns:continue
                        distance=float(max(abs(cb-b)))
                        if distance<best and cv.min()>0 and cv[:self.nv].max()<1:
                            self.previous=dict(v=cv.copy(),b=cb.copy());best=distance
                except (OSError,ValueError):continue

    def solve(self,q,baseline,sensitivity=True):
        start=time.perf_counter();q=np.asarray(q);b=self.rhs(q,baseline)
        self.load_warm_point(b)
        A=self.A
        if self.previous is None:
            # Find a strict feasible point for explicit bound/slack barriers.
            E=sparse.hstack([self.B,sparse.csr_matrix((self.ne,1))],format='csr')
            U=sparse.vstack([sparse.hstack([self.Un,np.ones((self.ns,1))]),
                sparse.hstack([-sparse.eye(self.nv),np.ones((self.nv,1))]),
                sparse.hstack([sparse.eye(self.nv),np.ones((self.nv,1))])],format='csr')
            print('STRICT FEASIBILITY',self.n,flush=True)
            res=linprog(np.r_[np.zeros(self.nv),-1.],A_eq=E,b_eq=b[:self.ne],A_ub=U,
                b_ub=np.r_[b[self.ne:],np.zeros(self.nv),np.ones(self.nv)],bounds=[(0,1)]*self.nv+[(0,.2)],method='highs-ipm')
            if not res.success or res.x[-1]<1e-10:raise ValueError('No strict feasible regional dispatch: '+res.message)
            z=res.x[:-1];v=np.r_[z,b[self.ne:]-self.Un@z];stages=[.01,.0001,.000001,self.barrier]
        else:
            v=self.previous['v'].copy()
            change=float(max(abs(self.previous['b']-b)))
            # Recenter before a substantial RHS change. A tiny target barrier
            # at the previous load can otherwise trap primal-only Newton steps
            # close to obsolete active bounds. The final objective is unchanged.
            stages=([1e-5,self.barrier] if change>1e-3 else
                    [1e-7,self.barrier] if change>1e-5 else [self.barrier])
        iterations=0
        if self.previous is not None and max(abs(self.previous['b']-b))>1e-3:
            v=self.ipopt_initialization(v,b);stages=[self.barrier]
        elif self.previous is not None:stages=[self.barrier]
        for beta in stages:
            for it in range(getattr(self,'newton_iteration_limit',100)):
                if it%20==0:print('REGIONAL SOLVE',self.n,beta,it,flush=True)
                f,g,h=self.objective(v,beta);inv,solve,newton=self.factor(h)
                primal=A@v-b;dv,lam=newton(g,primal)
                # The Newton step is now explicit. Drop its sparse factors
                # before the next iteration allocates another factorization.
                inv=solve=newton=None
                decrement=float(-g@dv)
                if it%20==0:print('REGIONAL KKT',float(max(abs(primal))),float(max(abs(g-A.T@lam))),float(max(abs(dv))),decrement,flush=True)
                # A small absolute gradient can coexist with a large relative
                # Newton correction in weakly penalized auxiliary variables.
                # Sensitivity-critical callers can require centrality too.
                distance=np.r_[np.minimum(v[:self.nv],1-v[:self.nv]),v[self.nv:]]
                relative_step=float(max(abs(dv)/np.maximum(distance,1e-30)))
                if (max(abs(primal))<getattr(self,'balance_tolerance',1e-12)
                    and max(abs(g-A.T@lam))<1e-8
                    and relative_step<getattr(self,'centrality_tolerance',np.inf)):break
                alpha=1.
                neg=dv<0
                if neg.any():alpha=min(alpha,.995*float(np.min(-v[neg]/dv[neg])))
                pos=dv[:self.nv]>0
                if pos.any():alpha=min(alpha,.995*float(np.min((1-v[:self.nv][pos])/dv[:self.nv][pos])))
                penalty=max(1.,2*max(abs(lam)))
                merit=f+penalty*np.sum(abs(primal))
                slope=g@dv-penalty*np.sum(abs(primal))
                while alpha>1e-14:
                    new=self.objective(v+alpha*dv,beta)[0]
                    newmerit=new+penalty*np.sum(abs(A@(v+alpha*dv)-b))
                    if np.isfinite(new) and newmerit<=merit+1e-4*alpha*slope+1e-13:break
                    alpha*=.5
                if alpha<=1e-14:raise RuntimeError('Smooth regional Newton line search failed')
                v+=alpha*dv;iterations+=1
            else:raise RuntimeError(f'Smooth regional Newton did not converge at barrier {beta}')
        f,g,h=self.objective(v,self.barrier);inv,solve,newton=self.factor(h);_,lam=newton(g,A@v-b)
        residual=float(max(abs(g-A.T@lam)));balance=float(max(abs(A@v-b)))
        p=np.asarray(self.D.T@lam).ravel()/self.dt
        self.previous=dict(v=v.copy(),b=b.copy())
        self.cache_path.parent.mkdir(parents=True,exist_ok=True)
        import os
        temporary=self.cache_path.with_name(self.cache_path.stem+f'_{os.getpid()}.npz')
        # This file only supplies optional initial points to later solves.
        # On Windows another process may briefly have the previous point open
        # while searching for a nearby load. Such a sharing violation must not
        # discard a dispatch whose equations and KKT conditions just passed.
        try:
            np.savez_compressed(temporary,v=v,b=b,fingerprint=self.fingerprint)
            for attempt in range(4):
                try:
                    os.replace(temporary,self.cache_path)
                    break
                except PermissionError:
                    if attempt==3:
                        print('SKIPPED LOCKED OPTIONAL DISPATCH CACHE',flush=True)
                    else:time.sleep(.025)
        except OSError as error:
            print('SKIPPED OPTIONAL DISPATCH CACHE',str(error),flush=True)
        adj=solve(self.D@q)
        signal=p+np.asarray(self.D.T@adj).ravel()/self.dt
        x=self.lo+self.width*v[:self.nv];physical=self.original_lb.copy();physical[self.free]=x[:len(self.free)]
        full=np.zeros(self.op.nv);full[self.keep]=physical
        resources=np.vstack([full[self.op.h],full[self.op.g]])
        deliverable=np.minimum(self.op.caps-resources,self.op.up[:,None]*self.op.cfg['reserve_response_hours'])
        load=self.op.household_load(q,baseline)
        reserve_margin=float(np.min(deliverable.sum(axis=0)-self.op.rho*load.sum(axis=0)))
        if not self.full_reserve and reserve_margin<=1e-5:raise RuntimeError('Eliminated reserve constraint is not strictly feasible; full constrained solve required')
        H=full[self.op.h];thermal_cost=float(np.sum(full[self.op.g]*np.array(self.op.data['thermal_cost_brl_mwh'])[:,None])*self.dt/1000)
        water_cost=float(np.sum(self.op.a*H.sum(axis=1)*self.dt+.5*self.op.beta/self.op.Smax*(H.sum(axis=1)*self.dt)**2)/1000)
        hydro_flexibility=float(np.sum(.5*self.op.kappa*H*H/self.op.hcap)*self.dt/1000)
        return dict(price=p,signal=signal,objective=f,bill=float(self.dt*p@q),
            reserve_margin_gw=reserve_margin,
            physical_cost=(thermal_cost+water_cost+hydro_flexibility)/self.S,
            thermal_cost=thermal_cost/self.S,water_cost=water_cost/self.S,hydro_flexibility=hydro_flexibility/self.S,
            balance_error=balance,stationarity=residual,relative_newton_correction=relative_step,
            iterations=iterations,elapsed=time.perf_counter()-start,
            hydro=full[self.op.h],thermal=full[self.op.g],wind=full[self.op.w],solar=full[self.op.s],
            flow=full[self.op.flow],reservoir=self.op.S0[:,None]-np.cumsum(full[self.op.h],axis=1)*self.dt,
            jacobian_action=(lambda direction:np.asarray(self.D.T@solve(self.D@direction))/self.dt)
                if getattr(self,'retain_sensitivity',True) else None)

if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 48
    op=SmoothOperator(n=n)
    saved=ROOT/'results/simulations/operator_penetration_smoothing200_20261101/pvowner25pct'
    b=np.genfromtxt(saved/'baseline/trajectory.csv',delimiter=',',names=True)
    q=np.genfromtxt(saved/'tou/trajectory.csv',delimiter=',',names=True)
    baseline=core.average_saved(b['Q'],b['hour'],op.edges);demand=core.average_saved(q['Q'],q['hour'],op.edges)
    r=op.solve(demand,baseline)
    print({k:v for k,v in r.items() if np.isscalar(v)},flush=True)
    print('PRICE',min(r['price']),max(r['price']),flush=True)
