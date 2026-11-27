"""Run fixed-demand temporal/structural comparisons, never household solves."""
from pathlib import Path
import json,csv,hashlib,sys
from dispatch import Operator,average_saved,ROOT,HERE,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'results/diagnostics/ons_fine_dispatch_20261102'
CURRENT=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
PREVIOUS=ROOT/'results/diagnostics/richer_dispatch_replay_20261102'
METHODS=['baseline','tou','mfg','vpp','bess','bmp'];PCTS=[10,25,50,75,100]
SCALE=json.loads((CURRENT/'inputs/parameters.json').read_text(encoding='utf-8-sig'))['price_multiplier']

def read(pct,method):return np.genfromtxt(CURRENT/f'pvowner{pct}pct/{method}/trajectory.csv',delimiter=',',names=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvwrite(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def scalar(r):return {k:v for k,v in r.items() if not isinstance(v,np.ndarray)}

def solve_case(op,pct,method,label,records):
    d=read(pct,method);b=read(pct,'baseline')
    q=average_saved(d['Q'],d['hour'],op.edges);q0=average_saved(b['Q'],b['hour'],op.edges)
    load=op.household_load(q,q0)
    path=OUT/f'{label}_{method}_{pct}.npz'
    if path.exists():
        saved=np.load(path)
        r={k:(saved[k].item() if saved[k].ndim==0 else saved[k]) for k in saved.files if k not in ['edges','household']}
        assert np.max(abs(r['load']-load))<1e-9
        op.check(r);op.seed(r)
        record=dict(label=label,ownership=pct,method=method,n=op.n,hydro_blocks=op.blocks,regions=op.nr,
                    price_min_brl_kwh=float(r['price'].min()*SCALE/1000),price_max_brl_kwh=float(r['price'].max()*SCALE/1000),**scalar(r))
        records.append(record)
        print('REUSED',label,method,pct,flush=True)
        return r
    for candidate in [label.replace('_1000_','_288_'),label.replace('_1600','_800')]:
        source=OUT/f'{candidate}_{method}_{pct}.npz'
        if source.exists():op.seed(np.load(source));break
    r=op.solve(load);op.check(r)
    record=dict(label=label,ownership=pct,method=method,n=op.n,hydro_blocks=op.blocks,regions=op.nr,
                price_min_brl_kwh=float(r['price'].min()*SCALE/1000),price_max_brl_kwh=float(r['price'].max()*SCALE/1000),
                **scalar(r))
    records.append(record)
    np.savez_compressed(OUT/f'{label}_{method}_{pct}.npz',**{k:v for k,v in r.items() if k!='x'},
                        household=q,edges=op.edges)
    print('SOLVED',label,method,pct,'range',np.round([record['price_min_brl_kwh'],record['price_max_brl_kwh']],4),
          'seconds',round(r['solve_seconds'],2),flush=True)
    return r

def marginal_checks(op,r,label):
    checks=[];eps=.002
    op.seed(r)
    check_hours=[6,18] if op.n>=288 else [0,6,12,18,23]
    for t in np.unique(np.clip((np.array(check_hours)/24*op.n).astype(int),0,op.n-1)):
        direction=np.zeros_like(r['load']);direction[:,t]=eps*op.weights
        up=op.solve(r['load']+direction);dn=op.solve(r['load']-direction)
        right=(up['objective']-r['objective'])*1000/(eps*op.dt)
        left=(r['objective']-dn['objective'])*1000/(eps*op.dt)
        err=max(0,left-r['price'][t],r['price'][t]-right)
        assert err<.15,(label,t,left,r['price'][t],right,err)
        checks.append(dict(label=label,hour=op.centers[t],left=left,price=r['price'][t],right=right,violation=err))
    return checks

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected=json.loads((PREVIOUS/'summary.json').read_text())['protected_sha256']
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    records=[];tests=[];failures=[];cases={}
    designs=[('single_24_80',24,80,False,'held'),('single_48_80',48,80,False,'reconstructed'),
             ('single_288_80',288,80,False,'reconstructed'),('single_288_800',288,800,False,'reconstructed'),
             ('single_1000_800',1000,800,False,'reconstructed'),('regional_48_800',48,800,True,'reconstructed'),
             ('regional_288_800',288,800,True,'reconstructed'),('regional_1000_800',1000,800,True,'reconstructed')]
    for label,n,blocks,regional,mode in designs:
        op=Operator(n=n,blocks=blocks,regional=regional,mode=mode)
        for pct,method in [(25,'tou'),(100,'mfg')]:
            try:cases[label,pct,method]=solve_case(op,pct,method,label,records)
            except ValueError as e:
                failures.append(dict(label=label,ownership=pct,method=method,error=str(e)));print('FAILED',failures[-1],flush=True)
        if label=='regional_288_800':
            for pct in PCTS:
                for method in METHODS:
                    if (label,pct,method) in cases:continue
                    try:cases[label,pct,method]=solve_case(op,pct,method,label,records)
                    except ValueError as e:
                        failures.append(dict(label=label,ownership=pct,method=method,error=str(e)));print('FAILED',failures[-1],flush=True)
        if label in ['single_48_80','regional_48_800']:
            tests.extend(marginal_checks(op,cases[label,25,'tou'],label))
        csvwrite('run_metrics.csv',records)
        (OUT/'failures.json').write_text(json.dumps(failures,indent=2))
    fine=Operator(n=1000,blocks=800,regional=True)
    cases['regional_1000_800',100,'vpp']=solve_case(fine,100,'vpp','regional_1000_800',records)
    tests.extend(marginal_checks(fine,cases['regional_1000_800',25,'tou'],'regional_1000_800'))
    # Check supply-block refinement independently of time resolution.
    refined=Operator(n=288,blocks=1600,regional=True)
    for pct,method in [(25,'tou'),(100,'mfg')]:
        cases['regional_288_1600',pct,method]=solve_case(refined,pct,method,'regional_288_1600',records)
    # Conditional baseline checks against actual half-hourly ONS CMO, including
    # dates outside the original fit. No parameter tuning using these errors.
    validation=[]
    region=json.loads((HERE/'data/regional.json').read_text())
    for day in ['2024-09-05','2024-09-21','2024-09-28']:
        for regional in [False,True]:
            op=Operator(n=48,blocks=800,regional=regional,day=day)
            try:
                r=op.solve();op.check(r)
                actual=np.array(region['days'][day]['cmo_brl_mwh'])
                weights=np.array(region['household_region_weights'])
                measured=weights@actual
                validation.append(dict(day=day,model='regional' if regional else 'single',
                    in_original_training=day<='2024-09-20',rmse_brl_mwh=float(np.mean((r['price']-measured)**2)**.5),
                    mae_brl_mwh=float(np.mean(abs(r['price']-measured))),observed_peak=float(max(measured)),
                    model_peak=float(max(r['price'])),feasible=True))
                np.savez_compressed(OUT/f'validation_{day}_{op.nr}.npz',hour=op.centers,model=r['price'],observed=measured,
                    model_regions=r['price_regions'],observed_regions=actual)
            except ValueError as e:
                validation.append(dict(day=day,model='regional' if regional else 'single',in_original_training=day<='2024-09-20',
                    rmse_brl_mwh=None,mae_brl_mwh=None,observed_peak=None,model_peak=None,feasible=False))
                failures.append(dict(label='validation',day=day,regional=regional,error=str(e)))
    csvwrite('validation.csv',validation);csvwrite('run_metrics.csv',records);csvwrite('price_checks.csv',tests)
    comparisons=[]
    for pct,method in [(25,'tou'),(100,'mfg')]:
        for a,b in [('regional_288_800','regional_1000_800'),('regional_288_800','regional_288_1600'),
                    ('single_1000_800','regional_1000_800')]:
            ra=cases[a,pct,method];rb=cases[b,pct,method]
            # Price averages are compared on their common hourly reporting grid.
            pa=average_saved(ra['price'],np.linspace(0,24,len(ra['price'])+1)[:-1],np.arange(25))
            pb=average_saved(rb['price'],np.linspace(0,24,len(rb['price'])+1)[:-1],np.arange(25))
            comparisons.append(dict(ownership=pct,method=method,a=a,b=b,price_hourly_mae_brl_mwh=float(np.mean(abs(pa-pb))),
                objective_relative_change_pct=float(100*(rb['objective']/ra['objective']-1))))
    csvwrite('refinement_comparisons.csv',comparisons)
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    summary=dict(successful_solves=len(records),regional_5min_cases=sum(r['label']=='regional_288_800' for r in records),
        failures=failures,price_checks=len(tests),max_price_check_violation=max(r['violation'] for r in tests),
        max_balance_error=max(r['balance_error'] for r in records),max_dual_gap=max(r['dual_gap'] for r in records),
        comparisons=comparisons,validation=validation,protected_files_unchanged=True,protected_sha256=protected,
        data_limitation='Native generation and availability hourly; CMO half-hourly. Finer power profiles reconstruct cumulative energy. Verified-load API returned an empty array for the 2024 reference date.',
        precision='Fixed PWL LP solved by exact constraint generation, not price or objective smoothing')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'failures.json').write_text(json.dumps(failures,indent=2))
    print('DONE',json.dumps({k:v for k,v in summary.items() if k not in ['protected_sha256','validation']},indent=2),flush=True)

if __name__=='__main__':main()
