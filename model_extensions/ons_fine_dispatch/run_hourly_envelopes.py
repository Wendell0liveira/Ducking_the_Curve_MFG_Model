"""Retain hourly empirical ramps at their measurement scale; fine LP dispatch."""
from run import *

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[];cases={};failures=[];checks=[]
    for n,blocks in [(24,80),(48,80),(288,80),(288,800),(1000,800),(288,1600)]:
        label=f'hramp_{n}_{blocks}'
        op=Operator(n=n,blocks=blocks,regional=True,ramp_mode='hourly_average')
        for pct,method in [(25,'tou'),(100,'mfg')]:
            cases[label,pct,method]=solve_case(op,pct,method,label,records)
        if n==288 and blocks==800:
            for pct in PCTS:
                for method in METHODS:
                    if (label,pct,method) not in cases:
                        cases[label,pct,method]=solve_case(op,pct,method,label,records)
        if n==1000:
            cases[label,100,'vpp']=solve_case(op,100,'vpp',label,records)
        if n in [48,1000]:checks.extend(marginal_checks(op,cases[label,25,'tou'],label))
        csvwrite('hourly_envelope_metrics.csv',records)
    validation=[]
    region=json.loads((HERE/'data/regional.json').read_text())
    for day in ['2024-09-05','2024-09-21','2024-09-28']:
        op=Operator(n=48,blocks=800,regional=True,day=day,ramp_mode='hourly_average')
        try:
            r=op.solve();op.check(r);measured=op.weights@np.array(region['days'][day]['cmo_brl_mwh'])
            validation.append(dict(day=day,feasible=True,rmse_brl_mwh=float(np.mean((r['price']-measured)**2)**.5),
                mae_brl_mwh=float(np.mean(abs(r['price']-measured))),observed_peak=float(max(measured)),model_peak=float(max(r['price']))))
            np.savez_compressed(OUT/f'validation_hourly_{day}.npz',hour=op.centers,model=r['price'],observed=measured,
                model_regions=r['price_regions'],observed_regions=np.array(region['days'][day]['cmo_brl_mwh']))
        except ValueError as e:
            failures.append(dict(day=day,error=str(e)))
            validation.append(dict(day=day,feasible=False,rmse_brl_mwh=None,mae_brl_mwh=None,observed_peak=None,model_peak=None))
    csvwrite('hourly_envelope_validation.csv',validation);csvwrite('hourly_envelope_price_checks.csv',checks)
    comparisons=[]
    for pct,method in [(25,'tou'),(100,'mfg')]:
        for a,b in [('hramp_288_800','hramp_1000_800'),('hramp_288_800','hramp_288_1600')]:
            ra,rb=cases[a,pct,method],cases[b,pct,method]
            pa=average_saved(ra['price'],np.linspace(0,24,len(ra['price'])+1)[:-1],np.arange(25))
            pb=average_saved(rb['price'],np.linspace(0,24,len(rb['price'])+1)[:-1],np.arange(25))
            comparisons.append(dict(ownership=pct,method=method,a=a,b=b,price_hourly_mae_brl_mwh=float(np.mean(abs(pa-pb))),
                objective_relative_change_pct=float(100*(rb['objective']/ra['objective']-1))))
    csvwrite('hourly_envelope_refinement.csv',comparisons)
    protected=json.loads((PREVIOUS/'summary.json').read_text())['protected_sha256']
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    summary=dict(successful_solves=len(records),regional_5min_cases=30,failures=failures,price_checks=len(checks),
        max_price_check_violation=max(r['violation'] for r in checks),max_balance_error=max(r['balance_error'] for r in records),
        max_dual_gap=max(r['dual_gap'] for r in records),comparisons=comparisons,validation=validation,
        protected_files_unchanged=True,protected_sha256=protected,
        interpretation='Empirical output ramp envelopes enforced on hourly averages. Intrahour engineering ramp rates are not identified. Fine power profiles are reconstructions; exact PWL LP prices.')
    (OUT/'hourly_envelope_summary.json').write_text(json.dumps(summary,indent=2))
    print('HOURLY ENVELOPES COMPLETE',json.dumps({k:v for k,v in summary.items() if k!='protected_sha256'},indent=2),flush=True)

if __name__=='__main__':main()
