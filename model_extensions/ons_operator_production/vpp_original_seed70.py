"""Independent 0.70 VPP start using original-weight coordinating signals."""
from paper_weight70 import *
from vpp_bill_master import BillOperator


def main():
    active=case_dir(.1,10)
    folder=STUDY/'multistart/pv10pct/pvowner10pct'
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'original_seed.json'
    if not marker.exists():
        shutil.copy2(active.parent/'initial_distributions.csv',folder.parent/'initial_distributions.csv')
        for name in ['households_production','mfg','baseline']:
            shutil.copytree(active/name,folder/name,dirs_exist_ok=True)
        config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
        assert abs(config[3]-gamma_config(.1,10))<1e-12
        source=original_location(.1,10,'vpp')
        original=np.load(source/'solution.npz')['signal']
        old_config=np.loadtxt(source.parent/'households_production/household_config.csv',delimiter=',')
        ratio=float(config[3]/old_config[3]);assert abs(ratio-.7)<1e-12
        baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
        reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        op=BillOperator(n=288);op.retain_sensitivity=False
        op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
        op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
        with np.load(folder/'mfg/dispatch_warm.npz') as point:
            op.previous=dict(v=point['v'].copy(),b=point['b'].copy())
        worker=Worker(folder/'vpp_hull_households',.1,op.edges,pv_share=.1,
            initial_distribution=folder.parent/'initial_distributions.csv',exchange_scale=config[3])
        columns=[];values=[]
        try:
            for factor in [1.,ratio]:
                signal=factor*original
                r=worker.response(signal);d=op.solve(r['q'],baseline)
                columns.append(dict(**r,signal=signal.copy()));values.append(float(r['local']+d['bill']))
                print('ORIGINAL-SIGNAL NEW-WEIGHT SEED',factor,values[-1],flush=True)
            best=int(np.argmin(values));r=columns[best]
            d=op.solve(r['q'],baseline)
            oracle=worker.response(d['signal'])
            gap=float(r['local']-oracle['local']+op.dt*d['signal']@(r['q']-oracle['q']))
            columns.append(dict(**oracle,signal=d['signal'].copy()))
            weights=np.zeros(len(columns));weights[best]=1.
            target=folder/'vpp';target.mkdir(exist_ok=True)
            np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,
                signals=np.column_stack([c['signal'] for c in columns]),
                Q=np.column_stack([c['q'] for c in columns]),F=np.array([c['local'] for c in columns]),
                dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            savecsv(target/'hull_history.csv',[dict(iteration=0,objective=values[best],gap=max(0,gap),
                active_policies=1,restricted_gap=max(0,gap),converged=False)])
            marker.write_text(json.dumps(dict(weight_factor=FACTOR,source=str(source),
                signal_factors=[1.,ratio],repriced_values=values,selected=best,
                complete_new_weight_household_responses=True),indent=2))
        finally:worker.close()
    subprocess.run([sys.executable,'-u',str(HERE/'vpp_hull.py'),'--solar','10','--pct','10',
                    '--case-dir',str(folder)],cwd=ROOT,check=True)


if __name__=='__main__':main()
