"""Independent finite differences for aggregate-bill Hessian and warm starts."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model_extensions/mfg_smoothing_equilibria'))
from vpp_newton import bill_hessian,base,np
out=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
rows=[];rng=np.random.default_rng(20261102)
for pct in [10,25,50,75,100]:
    op=base.RegularizedOperator(out/'inputs');warm=base.RegularizedOperator(out/'inputs',warm_start=True)
    q=np.genfromtxt(out/f'pvowner{pct}pct/mfg/trajectory.csv',delimiter=',',names=True)['Q']
    r=op.solve(q);H=bill_hessian(op,q,r);v=rng.normal(size=op.n)
    errors=[]
    for h in [1e-8,1e-9,1e-10,1e-11,1e-12]:
        fd=(op.solve(q+h*v)['signal']-op.solve(q-h*v)['signal'])/(2*h)
        errors.append(float(np.linalg.norm(fd-H@v)/max(1.,np.linalg.norm(H@v))))
    symmetry=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H)))
    print('Hessian finite differences',pct,errors,'symmetry',symmetry,flush=True)
    assert min(errors)<1e-3 and symmetry<1e-6
    warm.solve(q);rp=op.solve(q+1e-7*v);wp=warm.solve(q+1e-7*v)
    price=float(max(abs(rp['price']-wp['price'])));signal=float(max(abs(rp['signal']-wp['signal']))/max(1.,max(abs(rp['signal']))))
    assert price<1e-6 and signal<1e-5
    rows.append(dict(penetration=pct,bill_hessian_fd_errors=errors,symmetry=symmetry,warm_price_error=price,warm_signal_relative_error=signal))
    print(rows[-1],flush=True)
(out/'vpp_operator_derivative_checks.json').write_text(json.dumps(dict(passed=True,checks=rows),indent=2))
