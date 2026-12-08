"""BESS-only revision: minimize reported physical dispatch cost plus wear.

The operator, its smoothing and every non-BESS result are immutable inputs.
Outer SQP uses exact implicit physical-cost gradients through that operator;
its physical-cost Hessian is shifted to a positive local quadratic model,
without changing the objective. A separate storage LP checks stationarity.
"""
from campaign import *
from reporting import average, terms
import hashlib, zipfile, gc
sys.path.insert(0,str(ROOT/'.local/python/bmp_solver_dependencies'))
import clarabel
from scipy.optimize import linprog

REV=ROOT/'results/simulations/bess_common_cost_20261104'
PCTS=[10,25,50,75,100]

class CostOperator(SmoothOperator):
    def factor(self,h):
        result=super().factor(h)
        self.cost_factor=result[:2]
        return result

    def evaluate(self,q,baseline,hessian=True):
        d=self.solve(q,baseline)
        inv,solve=self.cost_factor
        v=self.previous['v'];x=self.lo+self.width*v[:self.nv]
        physical_gradient=np.r_[self.width*(self.linear+self.quad*x)/self.scale,np.zeros(self.ns)]
        adjoint=solve(self.A@(inv*physical_gradient))
        g=np.asarray(self.D.T@adjoint).ravel()
        H=None
        if hessian:
            # Differentiate the physical-cost adjoint itself. Using the smooth
            # value Hessian here can converge slowly near operating transitions.
            dx=inv[:,None]*(self.A.T@solve(self.D.toarray()))
            tangent_adjoint=inv*(physical_gradient-self.A.T@adjoint)
            third=np.zeros(len(v));ids=self.active_entropy
            e=self.entropy*self.entweight[ids]
            third[:self.nv][ids]=e*self.width[ids]**3*(-1/x[ids]**2+1/(self.entcap[ids]-x[ids])**2)
            z=v[:self.nv];sl=v[self.nv:]
            third[:self.nv]+=self.barrier*self.bound_weight*(-2/z**3+2/(1-z)**3)
            third[self.nv:]=-2*self.barrier*self.slack_weight/sl**3
            curvature=np.r_[self.width**2*self.quad/self.scale,np.zeros(self.ns)]-third*tangent_adjoint
            H=dx.T@(curvature[:,None]*dx)
            del dx
            H=(H+H.T)/2
            eig,basis=np.linalg.eigh(H)
            print('BESS PHYSICAL CURVATURE',float(eig[0]),float(eig[-1]),flush=True)
            model_curvature=abs(eig) if getattr(self,'absolute_curvature',False) else eig
            H=(basis*np.maximum(model_curvature,1e-10))@basis.T
        d.pop('jacobian_action',None)
        return d,g,H

class Storage:
    def __init__(self,E,P,baseline):
        self.E=E;self.P=P;self.n=1000;self.dt=.024
        n=self.n;I=sparse.eye(n,format='csc');Z=sparse.csc_matrix((n,n))
        edges=np.linspace(0,24,289);starts=np.arange(n)*self.dt
        overlap=np.maximum(0,np.minimum(edges[1:,None],starts[None,:]+self.dt)-np.maximum(edges[:-1,None],starts[None,:]))
        self.M=sparse.csc_matrix(overlap/(1/12));self.A=baseline
        D=sparse.diags([np.ones(n),-np.ones(n-1)],[0,-1],format='csc')
        Z5=sparse.csc_matrix((n,288));Zr=sparse.csc_matrix((288,n))
        mat=sparse.vstack([
            sparse.hstack([D,-self.dt*P/E*I,Z,Z5]),
            sparse.hstack([Zr,-self.M,Zr,sparse.eye(288)]),
            sparse.hstack([I,Z,Z,Z5]),sparse.hstack([Z,I,Z,Z5]),
            sparse.hstack([Z,-I,I,Z5]),sparse.hstack([Z,I,I,Z5])],format='csc')
        lo=np.r_[np.zeros(n+288),np.zeros(n),-np.ones(n),np.zeros(2*n)]
        hi=np.r_[np.zeros(n+288),np.ones(2*n),np.full(2*n,np.inf)]
        eq=lo==hi;up=np.isfinite(hi)&~eq;low=np.isfinite(lo)&~eq
        self.C=sparse.vstack([mat[eq],mat[up],-mat[low]],format='csc')
        self.b=np.r_[hi[eq],hi[up],-lo[low]]
        self.neq=int(eq.sum());self.size=3*n+288
        self.cones=[clarabel.ZeroConeT(self.neq),clarabel.NonnegativeConeT(len(self.b)-self.neq)]
        self.settings=clarabel.DefaultSettings();self.settings.verbose=False
        self.settings.tol_gap_abs=1e-11;self.settings.tol_gap_rel=1e-11;self.settings.tol_feas=1e-11
        self.settings.max_iter=200;self.settings.static_regularization_constant=1e-11

    def oracle(self,g,H=None,current=None,step_limit=None):
        n=self.n;linear=np.r_[np.zeros(n),self.P*np.asarray(self.M.T@g).ravel(),np.full(n,.003*self.dt*self.P),np.zeros(288)]
        if H is None:
            sol=linprog(linear,A_eq=self.C[:self.neq],b_eq=self.b[:self.neq],A_ub=self.C[self.neq:],b_ub=self.b[self.neq:],bounds=[(None,None)]*self.size,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            assert sol.success,sol.message
            return sol.x[n:2*n],sol.fun
        H=self.P**2*H
        linear[-288:]=-H@(self.M@current)
        Q=sparse.block_diag([sparse.csc_matrix((3*n,3*n)),sparse.csc_matrix(H)],format='csc')
        # Currency changes near the optimum are far below one centavo.
        # Scale only the QP objective so its absolute gap tolerance does not
        # dominate the requested physical first-order certificate.
        objective_scale=1e4
        constraints,rhs,cones=self.C,self.b,self.cones
        if step_limit is not None:
            # A correction-step trust box, absent from the independent LP
            # certificate. It avoids expensive distant trial dispatches.
            select=sparse.hstack([sparse.csc_matrix((288,3*n)),sparse.eye(288)],format='csc')
            center=self.M@current
            constraints=sparse.vstack([constraints,select,-select],format='csc')
            rhs=np.r_[rhs,center+step_limit/self.P,-center+step_limit/self.P]
            cones=cones+[clarabel.NonnegativeConeT(576)]
        solver=clarabel.DefaultSolver(sparse.triu(Q*objective_scale).tocsc(),linear*objective_scale,constraints,rhs,cones,self.settings)
        r=solver.solve()
        assert str(r.status) in ('Solved','AlmostSolved'),str(r.status)
        assert max(r.r_prim,r.r_dual)<1e-8
        return np.array(r.x)[n:2*n],float(r.obj_val)

    def cost(self,u,d):return d['physical_cost']+.003*self.dt*self.P*np.sum(abs(u))

def snapshot():
    REV.mkdir(parents=True,exist_ok=True)
    manifest=REV/'before_hashes.json'
    if manifest.exists():return
    files=list((ROOT/'paper').rglob('*.tex'))+list((ROOT/'paper/figures').rglob('*.pdf'))
    for pct in PCTS:
        for method in ['baseline','tou','mfg','vpp','bmp']:
            files+=list((OUT/f'pvowner{pct}pct'/method).glob('*'))
    files=[p for p in files if p.is_file()]
    manifest.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    with zipfile.ZipFile(REV/'before_paper.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT/'paper').rglob('*'):
            if p.is_file() and p.suffix in ['.tex','.pdf','.bib']:z.write(p,p.relative_to(ROOT))
        z.write(ROOT/'exports/overleaf/main.tex','exports/overleaf/main.tex')
    print('PRESERVED pre-revision manuscript and non-BESS hashes',flush=True)

def solve_case(pct,maxiter=65,solar=None,case_dir=None,lp_comparison=True,report_price=None,*,
               entropy=None,warm=None):
    if solar is None:
        source=OUT/f'pvowner{pct}pct';folder=REV/f'pvowner{pct}pct';operator_class=CostOperator
    else:
        from pv_growth import GROWTH,GrowthOperator
        class GrowthCostOperator(CostOperator,GrowthOperator):pass
        source=Path(case_dir) if case_dir else GROWTH/f'pv{solar:g}pct'/f'pvowner{pct}pct';folder=source/'bess';operator_class=GrowthCostOperator
    folder.mkdir(exist_ok=True)
    if (folder/'certificate.json').exists() and (folder/'summary.csv').exists():
        assert json.loads((folder/'certificate.json').read_text())['passed'];return
    old={m:next(csv.DictReader((source/m/'summary.csv').open())) for m in ['mfg','vpp']}
    E=float(old['mfg']['capacity_kwh']);P=float(old['mfg']['power_kw'])
    baseline_full=np.genfromtxt(source/'baseline/trajectory.csv',delimiter=',',names=True)['Q']
    storage=Storage(E,P,baseline_full);baseline=average(baseline_full,np.arange(1000)*.024)
    settings={} if entropy is None else dict(entropy=entropy)
    op=operator_class(n=288,**settings);op.centrality_tolerance=1e-4;op.retain_sensitivity=False
    if warm is not None:op.previous=warm
    if entropy is not None:op.cache_path=folder/'dispatch_warm_cache.npz'
    op.absolute_curvature=solar is not None
    if solar is not None:op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
    if solar is not None:
        reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
    seeds={m:np.genfromtxt(source/m/'trajectory.csv',delimiter=',',names=True) for m in ['mfg','vpp']}
    seed_method=min(seeds,key=lambda m:float(old[m]['physical_cost'])+.003*.024*sum(abs(seeds[m]['power'])))
    saved=seeds[seed_method]
    print('BESS INITIAL FEASIBLE POLICY',seed_method,flush=True)
    u=saved['power']/P
    if (folder/'checkpoint.npz').exists():u=np.load(folder/'checkpoint.npz')['u']
    if (folder/'joint_lp_initializer.npz').exists():
        alternate=np.load(folder/'joint_lp_initializer.npz')['u']
        old_dispatch=op.evaluate(baseline+P*(storage.M@u),baseline,hessian=False)[0]
        alternate_dispatch=op.evaluate(baseline+P*(storage.M@alternate),baseline,hessian=False)[0]
        if storage.cost(alternate,alternate_dispatch)<storage.cost(u,old_dispatch):
            u=alternate
            print('ACCEPTED JOINT LP INITIALIZER AT SMOOTHED COST',storage.cost(u,alternate_dispatch),flush=True)
        else:print('KEPT LOWER SMOOTHED-COST CHECKPOINT',flush=True)
    history=[];trust_radius=.0005 if solar is not None else None
    for it in range(maxiter):
        q=baseline+P*(storage.M@u)
        d,g,H=op.evaluate(q,baseline)
        f=storage.cost(u,d)
        lin_u,lin_f=storage.oracle(g)
        gap=float(P*g@(storage.M@u)+.003*storage.dt*P*np.sum(abs(u))-lin_f)
        row=dict(iteration=it+1,common_cost=f,linear_oracle_gap=max(0,gap),balance=d['balance_error'],stationarity=d['stationarity'])
        history.append(row);savecsv(folder/'history.csv',history)
        np.savez_compressed(folder/'checkpoint.npz',u=u)
        print('BESS COST',pct,it+1,'cost',f,'gap',gap,flush=True)
        assert gap>=-1e-8
        if gap<1e-8:break
        candidate,_=storage.oracle(g,H,u,step_limit=trust_radius);direction=candidate-u
        slope=float(P*g@(storage.M@direction)+.003*storage.dt*P*(np.sum(abs(candidate))-np.sum(abs(u))))
        if slope>=0:direction=lin_u-u;slope=-gap
        alpha=1.
        while alpha>1e-8:
            trial=u+alpha*direction
            td,_,_=op.evaluate(baseline+P*(storage.M@trial),baseline,hessian=False)
            tf=storage.cost(trial,td)
            if tf<=f+1e-4*alpha*slope+1e-10:break
            alpha*=.5
        if alpha<=1e-8:raise RuntimeError('BESS cost line search failed')
        if trust_radius is not None:
            dq=P*(storage.M@direction)
            predicted=-(slope+.5*dq@H@dq)
            ratio=(f-tf)/max(alpha*predicted,1e-20)
            if alpha<.5 or ratio<.25:trust_radius=max(1e-7,trust_radius*.5)
            elif alpha==1. and ratio>.75 and max(abs(dq))>.8*trust_radius:
                trust_radius=min(.02,trust_radius*1.5)
            print('BESS NUMERICAL TRUST RADIUS',trust_radius,'actual/model',ratio,flush=True)
        u=trial;gc.collect()
    else:raise RuntimeError('BESS cost stationarity not reached')
    # Independent directional check of the implicit physical-cost derivative.
    direction=.02*np.cos(np.arange(288)*.13)+.01*np.sin(np.arange(288)*.37)
    analytic=float(g@direction);derivative_checks=[]
    for eps in [.005,.0025,.00125,.000625,.0003125,.00015625,.000078125,
                .0000390625,.00001953125,.000009765625,.0000048828125,.00000244140625]:
        plus=op.evaluate(q+eps*direction,baseline,hessian=False)[0]['physical_cost']
        minus=op.evaluate(q-eps*direction,baseline,hessian=False)[0]['physical_cost']
        fd=(plus-minus)/(2*eps)
        derivative_checks.append(dict(epsilon=eps,finite_difference=fd,analytic=analytic,error=abs(fd-analytic)))
        if len(derivative_checks)>=3 and derivative_checks[-1]['error']<max(2e-7,1e-3*abs(analytic)):break
    derivative_error=derivative_checks[-1]['error']
    assert derivative_error<max(2e-7,1e-3*abs(analytic)),(derivative_checks,derivative_error)
    d,g,_=op.evaluate(q,baseline,hessian=False)
    _,lin_f=storage.oracle(g)
    gap=float(P*g@(storage.M@u)+.003*storage.dt*P*np.sum(abs(u))-lin_f)
    assert -1e-8<gap<1e-8,('Final fresh storage gap',gap)
    power=P*u;B=np.cumsum(power)*storage.dt
    error=max(0,-B.min(),B.max()-E,max(abs(power))-P,abs(B[0]-storage.dt*power[0]),max(abs(np.diff(B)-storage.dt*power[1:])))
    assert error<1e-8
    f=storage.cost(u,d)
    assert f<=min(float(old[m]['common_cost']) for m in ['mfg','vpp'])+1e-8
    # Copy schema of the legacy summary, changing only BESS fields.
    report=np.genfromtxt(source/'baseline/trajectory.csv',delimiter=',',names=True)
    price=d['price'] if report_price is None else report_price(d['price'])
    market=core.average_saved(price,op.edges[:-1],np.linspace(0,24,1001))
    savecsv(folder/'trajectory.csv',[dict(hour=i*.024,Q=baseline_full[i]+power[i],B_start=0. if i==0 else B[i-1],B_end=B[i],power=power[i],absolute_power=abs(power[i]),market_price=market[i]) for i in range(1000)])
    savecsv(folder/'dispatch.csv',[dict(hour=op.edges[i],price=price[i],hydro_gw=d['hydro'][:,i].sum(),thermal_gw=d['thermal'][:,i].sum()+op.op.fixed[:,i].sum(),wind_gw=d['wind'][:,i].sum(),solar_gw=d['solar'][:,i].sum()) for i in range(288)])
    np.savez_compressed(folder/'solution.npz',q=q,u=u,B=B,gradient=g,price=price,hydro=d['hydro'],thermal=d['thermal'],wind=d['wind'],solar=d['solar'],flow=d['flow'],reservoir=d['reservoir'])
    summary=dict(penetration_percent=pct,method='bess',common_cost=f,physical_cost=d['physical_cost'],throughput_cost=.003*.024*np.sum(abs(power)),throughput_kwh=.024*np.sum(abs(power)),capacity_kwh=E,power_kw=P,peak_soc=float(max(B)),terminal_soc=float(B[-1]),linear_oracle_gap=max(0,gap),balance_error=d['balance_error'],operator_stationarity=d['stationarity'],reserve_margin_gw=d['reserve_margin_gw'],**terms(q,baseline))
    savecsv(folder/'summary.csv',[summary])
    if lp_comparison:
        lp=op.op.solve(op.op.household_load(q,baseline));op.op.check(lp)
        lpprice=lp['price']*op.scale/1000
        if report_price is not None:lpprice=report_price(lpprice)
        lpcheck=dict(penetration=pct,method='bess',price_mae=float(np.mean(abs(price-lpprice))),price_max_error=float(max(abs(price-lpprice))),smooth_physical_cost=d['physical_cost'],lp_cost=float(lp['objective']/op.S),signed_cost_difference_pct=float(100*(d['physical_cost']/(lp['objective']/op.S)-1)))
        (folder/'same_demand_lp.json').write_text(json.dumps(lpcheck,indent=2))
    cert=dict(passed=True,objective='same smooth-dispatch physical cost plus 0.003 R$/kWh throughput',global_optimality_claim=False,linear_oracle_gap=max(0,gap),derivative_fd=fd,derivative_analytic=analytic,derivative_absolute_error=derivative_error,derivative_checks=derivative_checks,storage_error=float(error),operator_balance=d['balance_error'],operator_stationarity=d['stationarity'],reserve_margin_gw=d['reserve_margin_gw'],initial_storage=0.,terminal_constraint='free in [0,E], zero terminal value',control_steps=1000,operator_steps=288,reporting_minutes=5,entropy=op.entropy,barrier=op.barrier,dominates_saved_mfg_vpp=True)
    if report_price is not None:cert['report_price_transformed']=True
    (folder/'certificate.json').write_text(json.dumps(cert,indent=2))
    print('BESS CERTIFIED',pct,json.dumps(summary),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pct',type=int)
    parser.add_argument('--solar',type=float,choices=[5,7.5,10])
    parser.add_argument('--case-dir',type=Path);args=parser.parse_args()
    if args.solar is None:snapshot()
    for pct in [args.pct] if args.pct else PCTS:solve_case(pct,solar=args.solar,case_dir=args.case_dir)

if __name__=='__main__':main()
