"""Independent finite-difference checks at the two newly requested strengths."""
import json
import run as base
np=base.np
OUT=base.ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101'
base.OUT=OUT
rows=[];rng=np.random.default_rng(20261101);direction=rng.uniform(-1,1,1000)
for denominator in [100,200]:
    op=base.smooth(1/denominator)
    for pct in [10,25,50,75,100]:
        q=np.genfromtxt(base.SAVED/f'pvowner{pct}pct/mfg/trajectory.csv',delimiter=',',names=True)['Q']
        r=op.solve(q);h=1e-9;plus=op.solve(q+h*direction);minus=op.solve(q-h*direction)
        hv=op.hvp(r,direction);fd=(plus['price']-minus['price'])/(2*h)
        grad=float(op.dt@(r['price']*direction));billgrad=float(op.dt@(r['signal']*direction))
        # Scalar objective differences need a larger step to avoid cancellation;
        # retain the small step for the much more sensitive price/bill derivatives.
        hc=1e-7;cp=op.solve(q+hc*direction);cm=op.solve(q-hc*direction)
        row=dict(denominator=denominator,penetration=pct,
            price_derivative_relative_error=float(np.linalg.norm(fd-hv)/max(1.,np.linalg.norm(hv))),
            cost_gradient_error=abs((cp['smooth_cost']-cm['smooth_cost'])/(2*hc)-grad),
            bill_gradient_relative_error=abs((plus['bill']-minus['bill'])/(2*h)-billgrad)/max(1.,abs(billgrad)),
            balance_error=r['balance_error'],water_kkt=r['water_stationarity_error'])
        assert row['price_derivative_relative_error']<2e-4,row
        assert row['cost_gradient_error']<2e-6,row
        assert row['bill_gradient_relative_error']<2e-4,row
        assert row['balance_error']<1e-8 and row['water_kkt']<1e-8,row
        rows.append(row);print(row,flush=True)
(OUT/'operator_derivative_checks.json').write_text(json.dumps(dict(passed=True,checks=rows),indent=2))
