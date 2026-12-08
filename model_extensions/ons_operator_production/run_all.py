"""Full-resolution six-mechanism campaign; completed cases can be resumed."""
from campaign import *

def full_price(values,edges):
    return core.average_saved(values,edges[:-1],np.linspace(0,24,1001))

def export(folder,method,r,d,op,signal,E,P,certificate=None,*,baseline=None):
    dest=folder/method;dest.mkdir(exist_ok=True)
    a=r['full'];n=len(a);dt=24/n;market=full_price(d['price'],op.edges);sig=full_price(signal,op.edges)
    # Generation is also supplied explicitly in national GW in dispatch.csv.
    h=full_price(d['hydro'].sum(axis=0)/op.S,op.edges)
    thermal=full_price((d['thermal'].sum(axis=0)+op.op.fixed.sum(axis=0))/op.S,op.edges)
    wind=full_price(d['wind'].sum(axis=0)/op.S,op.edges);solar=full_price(d['solar'].sum(axis=0)/op.S,op.edges)
    curtail=full_price((op.op.wind+op.op.solar-d['wind']-d['solar']).sum(axis=0)/op.S,op.edges)
    savecsv(dest/'trajectory.csv',[dict(hour=t*dt,Q=a[t,0],B_start=a[t,1],B_end=a[t,2],power=a[t,3],
        absolute_power=a[t,4],market_price=market[t],signal=sig[t],local_penalty=a[t,5],hydro=h[t],thermal=thermal[t],
        wind=wind[t],solar=solar[t],curtailment=curtail[t]) for t in range(n)])
    base=worker_baseline(folder) if baseline is None else baseline
    load=op.op.household_load(r['q'],base).sum(axis=0)
    savecsv(dest/'dispatch.csv',[dict(hour=op.edges[t],national_grid_requirement_gw=load[t],
        price=d['price'][t],hydro_gw=d['hydro'][:,t].sum(),thermal_gw=d['thermal'][:,t].sum()+op.op.fixed[:,t].sum(),
        wind_gw=d['wind'][:,t].sum(),solar_gw=d['solar'][:,t].sum()) for t in range(op.n)])
    bill=float(dt*market@a[:,0]);assert abs(bill-d['bill'])<1e-9
    wear=.003*dt*a[:,4].sum()
    row=dict(method=method,converged=True,first_order_gap=certificate.get('fresh_hjb_gap',float('nan')) if certificate else float('nan'),
        signal_residual=certificate.get('signal_residual',float('nan')) if certificate else float('nan'),capacity_kwh=E,power_kw=P,
        physical_cost=d['physical_cost'],thermal_cost=d['thermal_cost'],water_cost=d['water_cost'],hydro_flexibility_cost=d['hydro_flexibility'],
        throughput_cost=wear,common_cost=d['physical_cost']+wear,throughput_kwh=dt*a[:,4].sum(),local_penalty=r['local'],
        collective_bill_objective=r['local']+bill,potential=r['local']+d['objective'],peak_soc=float(max(a[:,2])),terminal_soc=float(a[-1,2]),
        soc_error=float(max(abs(a[:,2]-a[:,1]-dt*a[:,3]))),balance_error=d['balance_error'],operator_stationarity=d['stationarity'],
        reserve_margin_gw=d['reserve_margin_gw'],bellman_error=r.get('bellman',0.),mass_error=r.get('mass',0.))
    row.update(entropy=op.entropy,barrier=op.barrier,operator_steps=op.n,household_steps=n,Nb=NB,Nd=ND,reporting_steps=REPORT_STEPS)
    savecsv(dest/'summary.csv',[row]);return row

def worker_baseline(folder):return np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')

def main():
    import hashlib
    parser=argparse.ArgumentParser();parser.add_argument('--pct',type=int);args=parser.parse_args()
    pcts=[args.pct] if args.pct else [10,25,50,75,100]
    OUT.mkdir(parents=True,exist_ok=True)
    if all((OUT/f'pvowner{p}pct/complete.json').exists() for p in pcts):
        cached=[]
        for p in pcts:
            assert json.loads((OUT/f'pvowner{p}pct/complete.json').read_text())['configuration_signature']==signature()
            cached.extend(list(csv.DictReader((OUT/f'pvowner{p}pct/comparison.csv').open())))
        savecsv(OUT/(f'sweep_summary_{args.pct}.csv' if args.pct else 'sweep_summary.csv'),cached)
        (OUT/(f'completed_{args.pct}.json' if args.pct else 'completed.json')).write_text(json.dumps(dict(completed=True,cases=len(cached))))
        print('ALL REQUESTED CASES ALREADY CERTIFIED',len(cached),flush=True);return
    (OUT/'inputs').mkdir(exist_ok=True)
    for p in (OLD/'inputs').glob('*'):
        if p.is_file():shutil.copyfile(p,OUT/'inputs'/p.name)
    op=SmoothOperator(n=288);op.retain_sensitivity=False
    # Price the unchanged no-battery law before allocating a household HJB.
    # The worker independently reproduces and verifies this law below.
    reference_baseline=np.loadtxt(ROOT/'results/simulations/ons_regional_operator_20261102/pvowner10pct/households_production/baseline.csv',delimiter=',')
    op.initial_dispatch=op.solve(reference_baseline,reference_baseline)
    design=configuration();design.update(operator='smooth_regional_ons',
        configuration_signature=signature(),price_multiplier=op.scale,day=op.op.day,
        note='Uses full regional KKT sensitivities with all reserve constraints; VPP stationarity, not global optimality')
    (OUT/'design.json').write_text(json.dumps(design,indent=2));allrows=[]
    for pct in pcts:
        folder=OUT/f'pvowner{pct}pct';folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            assert json.loads((folder/'complete.json').read_text())['configuration_signature']==signature()
            cached=list(csv.DictReader((folder/'comparison.csv').open()))
            allrows.extend(cached);print('REUSED COMPLETE PENETRATION',pct,flush=True);continue
        worker=None
        try:
            worker=Worker(folder/'households_production',pct/100,op.edges)
            E,P,owner,exchange=worker.config;baseline=worker.baseline
            assert max(abs(baseline-reference_baseline))<1e-10
            print('PRODUCTION START',pct,'capacity',E,P,flush=True)
            # New solve at this worker's independently propagated baseline.
            zero=np.zeros((1000,6));zero[:,0]=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
            r=dict(q=baseline,full=zero,local=0.,bellman=0.,mass=0.)
            d=getattr(op,'initial_dispatch',None)
            if d is None:d=op.solve(baseline,baseline);op.initial_dispatch=d
            rows=[export(folder,'baseline',r,d,op,d['price'],0.,0.)]
            saved=np.genfromtxt(OLD/f'pvowner{pct}pct/tou/trajectory.csv',delimiter=',',names=True)
            if (folder/'tou/summary.csv').exists():rows.append(next(csv.DictReader((folder/'tou/summary.csv').open())))
            else:
                tariff=core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45]),np.array([0.,5+40/60,7.,17.,18.,21.,22.]),op.edges)
                r=worker.response(tariff);d=op.solve(r['q'],baseline)
                rows.append(export(folder,'tou',r,d,op,tariff,E,P))
            for method in ['mfg','vpp','bess']:
                target=folder/method
                if (target/'summary.csv').exists():rows.append(next(csv.DictReader((target/'summary.csv').open())));continue
                if method=='vpp':
                    worker.close();worker=None
                    reference_dispatch=op.initial_dispatch
                    op=None;d=None;r=None
                    import gc;gc.collect()
                    subprocess.run([sys.executable,str(HERE/'vpp_hull.py'),'--pct',str(pct)],check=True)
                    rows.append(next(csv.DictReader((target/'summary.csv').open())))
                    op=SmoothOperator(n=OPERATOR_STEPS);op.retain_sensitivity=False;op.initial_dispatch=reference_dispatch
                    worker=Worker(folder/'households_production',pct/100,op.edges)
                    continue
                try:
                    seed=None
                    if method=='vpp' and (folder/'mfg/solution.npz').exists():
                        seed=op.solve(np.load(folder/'mfg/solution.npz')['q'],baseline)['signal']
                    r,d,cert=equilibrium(worker,op,method,target,maxiter=12 if method=='vpp' else 100,initial_signal=seed)
                except RuntimeError as error:
                    if method!='vpp' or 'Fresh-response convergence certificate' not in str(error):raise
                    worker.close();worker=None
                    subprocess.run(['C:/Python312/python.exe',str(HERE/'vpp_hull.py'),'--pct',str(pct)],check=True)
                    rows.append(next(csv.DictReader((target/'summary.csv').open())))
                    reference_dispatch=op.initial_dispatch
                    op=SmoothOperator(n=288);op.retain_sensitivity=False;op.initial_dispatch=reference_dispatch
                    worker=Worker(folder/'households_production',pct/100,op.edges)
                    continue
                signal=d['signal'] if method=='vpp' else d['price']
                rows.append(export(folder,method,r,d,op,signal,E,P,cert))
            # BMP is independent of operator prices. Resolve the unchanged QP.
            baseline_full=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
            np.savetxt(folder/'baseline_input.csv',np.c_[np.linspace(0,24,1001)[:-1],baseline_full],delimiter=',')
            if not (folder/'bmp_qp.csv').exists():
                subprocess.run([sys.executable,str(HERE/'solve_bmp_fixed_grid.py'),str(folder),str(E),str(P)],check=True)
            a=np.genfromtxt(folder/'bmp_qp.csv',delimiter=',',names=True)
            q=np.asarray([list(row) for row in a])
            power=q[:,4];lr=.08*(power/P)**2+.003*abs(power)
            full=np.c_[q[:,1],q[:,2],q[:,3],power,abs(power),lr]
            r=dict(q=core.average_saved(q[:,1],q[:,0],op.edges),full=full,local=float(.024*lr.sum()),bellman=0.,mass=0.)
            d=op.solve(r['q'],baseline);rows.append(export(folder,'bmp',r,d,op,np.zeros(op.n),E,P))
            for row in rows:row['penetration_pct']=pct
            savecsv(folder/'comparison.csv',rows);allrows.extend(rows)
            savecsv(OUT/(f'sweep_summary_{args.pct}.csv' if args.pct else 'sweep_summary.csv'),allrows)
            (folder/'complete.json').write_text(json.dumps(dict(all_converged=True,ownership=pct,configuration_signature=signature()),indent=2))
            print('PRODUCTION COMPLETE',pct,flush=True)
        finally:
            if worker:worker.close()
    (OUT/(f'completed_{args.pct}.json' if args.pct else 'completed.json')).write_text(json.dumps(dict(completed=True,cases=len(allrows)),indent=2))
if __name__=='__main__':main()
