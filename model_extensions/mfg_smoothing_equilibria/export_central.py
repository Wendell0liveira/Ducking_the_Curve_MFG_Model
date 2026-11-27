"""Export freshly certified central roots without rerunning their continuation."""
import csv,json
import run as base
np=base.np
from regularized_dispatch import RegularizedOperator
OUT=base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
op=RegularizedOperator(OUT/'inputs');dt=op.dt
for pct in [10,25,50,75,100]:
    folder=OUT/f'pvowner{pct}pct';source=folder/'central_scale_200';s=json.loads((source/'summary.json').read_text())
    assert s.get('algorithm','').startswith('Newton'),f'Await final precision verification: {pct}'
    a=np.load(source/'equilibrium.npz');agg=a['aggregate'];p=a['signal'];d=op.solve(agg[:,0]);gen=d['x']
    assert max(abs(d['price']-p))<1e-6
    matches=[]
    for req in (folder/'central_households_precise').glob('request_*.csv'):
        if np.array_equal(np.loadtxt(req,delimiter=','),p):
            path=req.parent/('response_'+req.stem.split('_')[1])/'summary.csv'
            if path.exists():matches.append(np.loadtxt(path,delimiter=',').reshape(-1))
    assert matches;checks=matches[-1];assert max(checks[1:4])<1e-8
    target=folder/'bess';target.mkdir(exist_ok=True)
    matrix=np.column_stack([op.lp.edges[:-1],agg[:,0],agg[:,1:4],agg[:,5],d['price'],p,agg[:,4],gen[:,0],
        op.lp.fixed+gen[:,1:4].sum(axis=1),gen[:,4],gen[:,5],op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5]])
    keys='hour,Q,B_start,B_end,power,absolute_power,market_price,signal,local_penalty,hydro,thermal,wind,solar,curtailment'
    np.savetxt(target/'trajectory.csv',matrix,delimiter=',',header=keys,comments='',fmt='%.17g')
    row=next(csv.DictReader((base.SAVED/f'pvowner{pct}pct/bess/summary.csv').open()))
    physical=d['physical_cost']/op.scale;throughput=float(dt@agg[:,5]);local=float(dt@agg[:,4])
    row.update(converged='true',signal_residual=max(abs(d['price']-p)),physical_cost=physical,thermal_cost=d['immediate_cost']/op.scale,
        water_cost=d['physical_water_cost']/op.scale,throughput_cost=.003*throughput,common_cost=physical+.003*throughput,
        throughput_kwh=throughput,local_penalty=local,collective_bill_objective=local+d['bill'],potential=local+d['smooth_cost'],
        peak_soc=float(max(agg[:,2])),terminal_soc=float(agg[-1,2]),soc_error=float(max(abs(agg[:,2]-agg[:,1]-dt*agg[:,3]))),
        balance_error=d['balance_error'],water_kkt=d['water_stationarity_error'],hydro_kwh=float(dt@gen[:,0]),
        thermal_kwh=float(dt@(op.lp.fixed+gen[:,1:4].sum(axis=1))),renewable_kwh=float(dt@(gen[:,4]+gen[:,5])),
        curtailment_kwh=float(dt@(op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5])),bellman_error=checks[1],mass_error=checks[2])
    base.savecsv(target/'summary.csv',[row])
    history=list(csv.DictReader((source/'history_anderson.csv').open()))+list(csv.DictReader((source/'history.csv').open()))
    base.savecsv(folder/'bess_history.csv',[dict(iteration=i+1,unrelaxed_price_residual_brl_kwh=r['unrelaxed_price_residual_brl_kwh']) for i,r in enumerate(history)])
    print('EXPORTED CENTRAL',pct,'residual',row['signal_residual'])
