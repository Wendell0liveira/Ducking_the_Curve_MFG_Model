"""Independent price/bill derivative re-solves at the final 75% VPP demand."""
from campaign import *
import hashlib

def main():
    checkpoint='--checkpoint' in sys.argv
    if checkpoint:
        saved=np.load(OUT/'pvowner75pct/vpp/hull_checkpoint.npz');q=saved['Q']@saved['weights']
        baseline=np.loadtxt(OUT/'pvowner75pct/households_production/baseline.csv',delimiter=',')
    else:
        saved=np.load(OUT/'pvowner75pct/vpp/solution.npz');q=saved['q'];baseline=saved['baseline']
    op=SmoothOperator(n=288)
    state=op.solve(q,baseline);rng=np.random.default_rng(20261103);checks=[]
    directions=[];actions=[];gradients=[]
    for _ in range(3):
        direction=rng.normal(size=op.n);direction/=max(abs(direction))
        directions.append(direction);actions.append(state['jacobian_action'](direction))
        gradients.append(op.dt*state['signal']@direction)
    state['jacobian_action']=None;op.retain_sensitivity=False
    for index in range(3):
        direction=directions[index];jac=actions[index];gradient=gradients[index]
        trials=[]
        for eps in [2e-6,2e-7,2e-8]:
            up=op.solve(q+eps*direction,baseline);down=op.solve(q-eps*direction,baseline)
            price=(up['price']-down['price'])/(2*eps);bill=(up['bill']-down['bill'])/(2*eps)
            row=dict(step=eps,price_error=float(max(abs(price-jac))),
                price_relative_error=float(np.linalg.norm(price-jac)/max(1.,np.linalg.norm(jac))),
                bill_error=float(abs(bill-gradient)))
            trials.append(row);print('FINAL VPP DERIVATIVE',index,row,flush=True)
            if row['price_relative_error']<.003 and row['bill_error']<2e-5:break
        passed=any(r['price_relative_error']<.003 and r['bill_error']<2e-5 for r in trials)
        checks.append(dict(direction=index,passed=passed,trials=trials))
    report=dict(passed=all(r['passed'] for r in checks),case='75% VPP checkpoint' if checkpoint else '75% VPP final demand',
        full_reserves=True,balance_tolerance=1e-12,checks=checks)
    if not checkpoint:report['solution_sha256']=hashlib.sha256((OUT/'pvowner75pct/vpp/solution.npz').read_bytes()).hexdigest()
    (OUT/('checkpoint_derivative_checks.json' if checkpoint else 'final_derivative_checks.json')).write_text(json.dumps(report,indent=2))
    assert report['passed'],'Final regional VPP sensitivity check failed'

if __name__=='__main__':main()
