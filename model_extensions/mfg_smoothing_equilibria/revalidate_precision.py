"""Recheck all completed MFG dispatches after tightening arithmetic tolerances."""
import csv,json
import run as base
np=base.np
OUT=base.ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101';base.OUT=OUT
rows=[]
for pct in [10,25,50,75,100]:
    for case,denom in [('current',1),('one_fifth',5),('one_fiftieth',50),('one_hundredth',100),('one_twohundredth',200)]:
        folder=OUT/f'pvowner{pct}pct/{case}';a=np.load(folder/'equilibrium.npz');op=base.smooth(1/denom);d=op.solve(a['aggregate'][:,0])
        policy=next(csv.DictReader((folder/'policies.csv').open()));assert float(policy['weight'])==1.
        signal=np.loadtxt(OUT/f'pvowner{pct}pct/households/request_{policy["response_id"]}.csv',delimiter=',')
        row=dict(penetration=pct,case=case,new_price_residual=float(max(abs(d['price']-signal))),
            max_price_change_from_original_tolerance=float(max(abs(d['price']-a['price']))),balance_error=d['balance_error'],water_kkt=d['water_stationarity_error'])
        assert row['new_price_residual']<1e-6,row
        assert row['max_price_change_from_original_tolerance']<1e-6,row
        rows.append(row)
(OUT/'precision_revalidation.json').write_text(json.dumps({'passed':True,'checks':rows,
    'new_operator_source_sha256':base.sha(base.ROOT/'src/regularized_dispatch.py')},indent=2))
print('PASS: all 25 smooth MFG cases retain their original convergence tolerance; maximum price change',max(r['max_price_change_from_original_tolerance'] for r in rows))
