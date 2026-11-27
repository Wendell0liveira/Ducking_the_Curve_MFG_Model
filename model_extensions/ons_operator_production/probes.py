"""Independent fresh-HJB perturbation checks for the regional VPP objective."""
from campaign import *
import hashlib

def main():
    rows=[]
    for pct in [10,25,50,75,100]:
        folder=OUT/f'pvowner{pct}pct';target=folder/'vpp'
        assert (folder/'complete.json').exists()
        report=target/'perturbation_checks.json'
        fingerprint=hashlib.sha256((target/'solution.npz').read_bytes()).hexdigest()
        if report.exists():
            cached=json.loads(report.read_text())
            if cached.get('passed') and cached.get('solution_sha256')==fingerprint:
                rows.extend(cached['checks']);continue
        op=SmoothOperator(n=288);op.retain_sensitivity=False
        solution=np.load(target/'solution.npz');baseline=solution['baseline']
        state=op.solve(solution['q'],baseline)
        summary=next(csv.DictReader((target/'summary.csv').open()))
        reference=float(summary['local_penalty'])+state['bill']
        assert abs(reference-float(summary['collective_bill_objective']))<1e-8
        worker=None;checks=[]
        try:
            worker=Worker(folder/'vpp_probe_households',pct/100,op.edges)
            oracle=worker.response(state['signal'])
            gap=float(summary['local_penalty'])-oracle['local']+op.dt*state['signal']@(solution['q']-oracle['q'])
            (target/'fresh_precision_check.json').write_text(json.dumps(dict(gap=gap,passed=bool(-1e-8<=gap<=1e-8),
                balance_error=state['balance_error'],stationarity=state['stationarity']),indent=2))
            assert -1e-8<=gap<=1e-8,'VPP requires a correction under the final dispatch precision'
            direction=np.sin(2*np.pi*(op.edges[:-1]+op.dt/2)/24)
            for sign in [-1,1]:
                signal=state['signal']+sign*.01*direction
                response=worker.response(signal)
                dispatch=op.solve(response['q'],baseline)
                value=response['local']+dispatch['bill'];change=value-reference
                row=dict(penetration=pct,amplitude=sign*.01,reference=reference,
                    objective=value,change=change,passed=bool(change>=-1e-7))
                checks.append(row);print('VPP PERTURBATION',row,flush=True)
            report.write_text(json.dumps(dict(passed=all(r['passed'] for r in checks),checks=checks,solution_sha256=fingerprint),indent=2))
            assert all(r['passed'] for r in checks),'Improving VPP perturbation found; refine before publication'
            rows.extend(checks)
        finally:
            if worker:worker.close()
    savecsv(OUT/'vpp_perturbation_checks.csv',rows)
    assert all(r['passed'] for r in rows)

if __name__=='__main__':main()
