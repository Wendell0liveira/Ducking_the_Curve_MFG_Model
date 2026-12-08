"""Independent repricing check of every new VPP aggregate-bill gradient."""
from pv_growth import *
import hashlib,gc

def check_gradient(op,q,baseline,signal,*,epsilons=None):
    direction=.01*np.cos(np.arange(288)*.19)+.015*np.sin(np.arange(288)*.073)
    analytic=float(op.dt*signal@direction);checks=[]
    tolerance=max(5e-6,1e-3*abs(analytic))
    if epsilons is None:
        epsilons=[.02,.01,.005,.0025,.00125,.000625,.0003125,.00015625,
                  .000078125,.0000390625,.00001953125,.000009765625]
    for eps in epsilons:
        plus=op.solve(q+eps*direction,baseline)['bill']
        minus=op.solve(q-eps*direction,baseline)['bill']
        finite=(plus-minus)/(2*eps)
        checks.append(dict(epsilon=eps,finite_difference=finite,analytic=analytic,absolute_error=abs(finite-analytic)))
        if len(checks)>=3 and min(c['absolute_error'] for c in checks[-2:])<tolerance:break
    error=min(c['absolute_error'] for c in checks[-2:])
    passed=error<tolerance
    result=dict(passed=bool(passed),checks=checks,minimum_absolute_error=error)
    assert passed,result
    return result

def main():
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    for solar in [5,10]:
        for pct in PENETRATIONS:
            folder=GROWTH/f'pv{solar}pct'/f'pvowner{pct}pct'
            target=folder/'vpp';report=target/'bill_derivative_check.json'
            fingerprint=hashlib.sha256((target/'solution.npz').read_bytes()).hexdigest()
            if report.exists():
                cached=json.loads(report.read_text())
                if cached['passed'] and cached['solution_sha256']==fingerprint:continue
            op=GrowthOperator(n=288);op.retain_sensitivity=False;op.centrality_tolerance=1e-5
            baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
            op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
            solution=np.load(target/'solution.npz');q=solution['q']
            d=op.solve(q,baseline)
            result=check_gradient(op,q,baseline,d['signal'])
            result.update(pv_share=solar/100,battery_ownership=pct,solution_sha256=fingerprint)
            report.write_text(json.dumps(result,indent=2))
            print('CHECKED ADOPTION VPP GRADIENT',solar,pct,result['minimum_absolute_error'],flush=True)
            op=None;gc.collect()

if __name__=='__main__':main()
