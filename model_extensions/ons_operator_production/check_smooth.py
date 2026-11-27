"""Check full price sensitivity and aggregate-bill gradient against re-solves."""
from smooth_dispatch import *
OUT=ROOT/'results/diagnostics/ons_smooth_adoption_20261102'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    n=int(sys.argv[1]) if len(sys.argv)>1 else 48
    op=SmoothOperator(n=n);folder=ROOT/'results/simulations/operator_penetration_smoothing200_20261101/pvowner25pct'
    a=np.genfromtxt(folder/'tou/trajectory.csv',delimiter=',',names=True)
    b=np.genfromtxt(folder/'baseline/trajectory.csv',delimiter=',',names=True)
    q=core.average_saved(a['Q'],a['hour'],op.edges);q0=core.average_saved(b['Q'],b['hour'],op.edges)
    r=op.solve(q,q0);print('BASE',r['elapsed'],r['balance_error'],r['stationarity'],flush=True)
    lp=op.op.solve(op.op.household_load(q,q0));exact=lp['price']*op.scale/1000
    tests=[];rng=np.random.default_rng(643)
    for index in range(3):
        direction=rng.normal(size=n);direction/=max(abs(direction));eps=2e-5
        analytic=r['jacobian_action'](direction)
        up=op.solve(q+eps*direction,q0);dn=op.solve(q-eps*direction,q0)
        numerical=(up['price']-dn['price'])/(2*eps)
        derivative=(up['bill']-dn['bill'])/(2*eps)
        signal=op.dt*r['signal']@direction
        error=float(max(abs(numerical-analytic)));bill_error=float(abs(derivative-signal))
        print('DERIVATIVE',index,error,bill_error,'warm seconds',up['elapsed'],dn['elapsed'],flush=True)
        assert error<.003 and bill_error<2e-5
        tests.append(dict(price_jacobian_max_error=error,bill_signal_error=bill_error))
    report=dict(passed=True,intervals=n,entropy=op.entropy,barrier=op.barrier,
        price_mae_vs_exact_lp=float(np.mean(abs(r['price']-exact))),price_max_error_vs_exact_lp=float(max(abs(r['price']-exact))),
        balance_error=r['balance_error'],stationarity=r['stationarity'],tests=tests)
    (OUT/f'checks_{n}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
