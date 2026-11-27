"""Retain a physically checked, explicitly uncertified supporting VPP attempt."""
from paper_weight70 import *
from vpp_bill_master import BillOperator
from run_all import export


def main():
    folder=case_dir(.1,10);target=folder/'vpp'
    cp=np.load(target/'hull_checkpoint.npz')
    weights=cp['weights'].copy();signals=cp['signals'].copy()
    assert min(weights)>=0 and abs(sum(weights)-1)<1e-12
    candidates=[]
    for name in ['households_production','vpp_hull_households','vpp_polish_households','vpp_probe_households']:
        source=folder/name
        for path in source.glob('response_*.csv*'):
            if path.suffix=='.gz' and path.with_suffix('').exists():continue
            i=int(path.name.split('_')[-1].split('.')[0])
            def existing(stem):
                p=source/f'{stem}_{i}.csv';return p if p.exists() else p.with_suffix('.csv.gz')
            try:
                signal=np.loadtxt(existing('request'),delimiter=',')
                a=np.loadtxt(path,delimiter=',');full=np.loadtxt(existing('full_response'),delimiter=',')
                c=np.loadtxt(existing('checks'),delimiter=',')
                if signal.shape!=(288,) or a.shape[0]!=288 or full.shape!=(1000,6) or c.size<4:continue
                candidates.append(dict(signal=signal,q=a[:,0],trajectory=a,full=full,
                    local=float(c[0]),bellman=float(c[1]),mass=float(c[2]),soc=float(c[3])))
            except (OSError,ValueError,IndexError):continue
    columns=[]
    for j,signal in enumerate(signals.T):
        matches=[r for r in candidates if max(abs(r['signal']-signal))<1e-14]
        assert matches,'Missing completed checkpoint policy'
        r=min(matches,key=lambda r:max(abs(r['q']-cp['Q'][:,j])))
        assert max(abs(r['q']-cp['Q'][:,j]))<1e-12 and abs(r['local']-cp['F'][j])<1e-11
        columns.append(r)
    q=cp['Q']@weights;local=float(cp['F']@weights)
    full=sum(w*r['full'] for w,r in zip(weights,columns))
    trajectory=sum(w*r['trajectory'] for w,r in zip(weights,columns))
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    op=BillOperator(n=288);op.retain_sensitivity=False
    op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
    op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
    op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
    d=op.solve(q,baseline)
    worker=Worker(folder/'vpp_probe_households',.1,op.edges,pv_share=.1,
        initial_distribution=folder.parent/'initial_distributions.csv',exchange_scale=gamma_config(.1,10))
    try:
        oracle=worker.response(d['signal'])
        gap=float(local-oracle['local']+op.dt*d['signal']@(q-oracle['q']))
    finally:worker.close()
    assert gap>1e-8,'Target reached: use normal VPP certification instead'
    assert d['balance_error']<1e-8 and d['stationarity']<1e-8 and d['reserve_margin_gw']>0
    r=dict(q=q,full=full,trajectory=trajectory,local=local,
        bellman=max(c['bellman'] for c in columns),mass=max(c['mass'] for c in columns),soc=max(c['soc'] for c in columns))
    history=list(csv.DictReader((target/'hull_history.csv').open()))
    cert=dict(converged=False,fresh_hjb_gap=gap,signal_residual=float('nan'),
        target=1e-8,weight_factor=FACTOR,local_cost=local,bill=d['bill'],objective=local+d['bill'],
        iterations=len(history),kind='Feasible supporting diagnostic; stationarity not certified',
        excluded_from_published_comparisons=True,global_optimality_claim=False)
    np.savez_compressed(target/'solution.npz',signal=d['signal'],price=d['price'],q=q,full=full,
        trajectory=trajectory,baseline=baseline,weights=weights,policy_signals=signals,
        **{k:d[k] for k in ['hydro','thermal','wind','solar','flow','reservoir']})
    (target/'summary.json').write_text(json.dumps(cert,indent=2))
    row=export(folder,'vpp',r,d,op,d['signal'],worker.config[0],worker.config[1],cert)
    row['converged']=False;savecsv(target/'summary.csv',[row])
    (target/'optimization_status.json').write_text(json.dumps(dict(**cert,
        status='stationarity_target_not_reached',physical_dispatch_checked=True,
        resume_command='python model_extensions/ons_operator_production/vpp_hull.py --solar 10 --pct 10 --case-dir "'+str(folder)+'"'),indent=2))
    (folder/'weight70_complete.json').write_text(json.dumps(dict(completed=True,passed=False,
        pv_share=.1,battery_ownership=10,exchange_scale=gamma_config(.1,10),weight_factor=FACTOR,
        status='supporting_optimizer_qualified',excluded_from_published_comparisons=True),indent=2))
    print(json.dumps(cert,indent=2),flush=True)


if __name__=='__main__':main()
