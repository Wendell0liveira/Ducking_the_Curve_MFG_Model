"""Independent derivative, proximal identity, feasibility and LP-distortion checks."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from regularized_dispatch import RegularizedOperator,ROOT,np
from scipy.optimize import minimize
from scipy.special import xlogy

out=ROOT/'results/checks/regularized_operator';out.mkdir(parents=True,exist_ok=True)
q=np.genfromtxt(ROOT/'results/simulations/operator_grid1000_refined/pvowner25pct_alpha2p0/mfg/dispatch.csv',delimiter=',',names=True)['net_kw_per_household']
rng=np.random.default_rng(431);v=rng.uniform(-1,1,len(q));w=rng.normal(size=len(q));rows=[]
for width in [.1,.125,.15]:
    op=RegularizedOperator(generation_width=width);r=op.solve(q);h=3e-9
    plus=op.solve(q+h*v);minus=op.solve(q-h*v)
    hv=op.hvp(r,v);fd=(plus['price']-minus['price'])/(2*h)
    lp=op.lp.dispatch(q)
    row=dict(generation_width=width,
        price_derivative_relative_error=float(np.linalg.norm(fd-hv)/np.linalg.norm(fd)),
        cost_gradient_error=abs((plus['smooth_cost']-minus['smooth_cost'])/(2*h)-op.dt@(r['price']*v)),
        bill_gradient_error=abs((plus['bill']-minus['bill'])/(2*h)-op.dt@(r['signal']*v)),
        weighted_adjoint_error=abs(op.dt@(w*hv)-op.dt@(v*op.hvp(r,w))),
        balance_error=r['balance_error'],water_kkt=r['water_stationarity_error'],
        physical_cost_increase_percent=100*(r['physical_cost']/lp['scaled_cost']-1),
        extra_curtailment_kwh=float(op.dt@(lp['wind']+lp['solar']-r['x'][:,4]-r['x'][:,5])))
    row['bill_gradient_reference']=float(op.dt@(r['signal']*v))
    row['bill_gradient_relative_error']=row['bill_gradient_error']/max(1.,abs(row['bill_gradient_reference']))
    print(json.dumps(row),flush=True)
    assert row['price_derivative_relative_error']<2e-4
    assert row['cost_gradient_error']<1e-5 and row['bill_gradient_relative_error']<2e-4
    assert row['weighted_adjoint_error']<1e-8 and row['balance_error']<1e-10
    assert row['physical_cost_increase_percent']>=-1e-7
    p=op.proximal_price(q,np.ones(op.n),80.)
    priced=op.solve(p['load'])
    row['proximal_identity_error']=p['residual']
    row['proximal_price_consistency']=float(max(abs(priced['price']-p['price'])))
    assert row['proximal_price_consistency']<1e-5
    rows.append(row);print(json.dumps(row),flush=True)

op=RegularizedOperator(generation_width=.01,renewable_width=.003,barrier_floor=.001)
ix=np.arange(0,1000,125);op.n=len(ix);op.caps=op.caps[ix];op.dt=np.full(op.n,24/op.n)
op.lp.n=op.n;op.lp.fixed=op.lp.fixed[ix];qq=q[ix];r=op.solve(qq)
cap=op.caps;target=qq-op.lp.fixed;A=np.zeros((op.n,op.n*6))
for i in range(op.n):A[i,6*i:6*i+6]=1
def objective(z):
    x=z.reshape(op.n,6);y=x/cap;e=op.dt@x[:,0];water,shadow,_=op.water(e)
    reg=op.mu*(np.log(2)+xlogy(y,y)+xlogy(1-y,1-y))-op.floor*np.log(4*y*(1-y))
    value=op.dt@(x@op.costs+np.sum(cap*reg,axis=1))+water
    gradient=op.costs+op.mu*np.log(y/(1-y))+op.floor*(-1/y+1/(1-y));gradient[:,0]+=shadow
    return value,(op.dt[:,None]*gradient).ravel()
initial=cap*(target/cap.sum(axis=1))[:,None]
opt=minimize(objective,initial.ravel(),jac=True,method='SLSQP',
    bounds=list(zip((cap*1e-9).ravel(),(cap*(1-1e-9)).ravel())),
    constraints=[dict(type='eq',fun=lambda z:A@z-target,jac=lambda z:A)],
    options=dict(ftol=1e-12,maxiter=1000))
independent=dict(success=bool(opt.success),message=opt.message,
    objective_error=abs(opt.fun-r['smooth_cost']),dispatch_max_error=float(max(abs(opt.x-r['x'].ravel()))),
    explicit_objective_at_dispatch=float(objective(r['x'].ravel())[0]),smooth_cost=r['smooth_cost'],
    optimizer_cost=float(opt.fun),optimizer_balance=float(max(abs(A@opt.x-target))))
print(json.dumps(independent),flush=True)
# SLSQP stops with sub-micro-kW dispatch error; the steep barrier makes its
# objective less accurate than the scalar KKT solver near tiny capacities.
assert opt.success and independent['objective_error']<1e-5 and independent['dispatch_max_error']<1e-6
print(json.dumps(independent),flush=True)

edges=[]
for name in ['unequal_intervals','zero_solar','tight_reservoir']:
    op=RegularizedOperator(generation_width=.005)
    if name=='unequal_intervals':op.dt*=np.tile([.5,1.5],500)
    if name=='zero_solar':op.caps[:300,5]=0.
    if name=='tight_reservoir':op.storage=2.35
    r=op.solve(q);hv=op.hvp(r,v);rp=op.solve(q+1e-8*v);rm=op.solve(q-1e-8*v)
    fd=(rp['price']-rm['price'])/2e-8
    row=dict(case=name,derivative_relative_error=float(np.linalg.norm(hv-fd)/np.linalg.norm(fd)),
        adjoint_error=abs(op.dt@(w*hv)-op.dt@(v*op.hvp(r,w))),reservoir_margin=r['reservoir_margin'])
    assert row['derivative_relative_error']<2e-4 and row['adjoint_error']<1e-8 and row['reservoir_margin']>0
    if name=='zero_solar':assert np.max(abs(r['x'][:300,5]))==0
    edges.append(row)
(out/'verification.json').write_text(json.dumps(dict(passed=True,derivatives=rows,independent_optimizer=independent,edge_cases=edges),indent=2)+'\n')
