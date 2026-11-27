"""Solve missing PV-growth cases, including the extended MFG ownership sweep."""
from results_study import *
from run_all import export
import gc,datetime


def solve_households(solar,pct,methods):
    folder=case_dir(solar,pct);folder.mkdir(parents=True,exist_ok=True)
    if all((folder/m/'summary.csv').exists() for m in ['baseline']+methods):
        print('REUSED HOUSEHOLD CASE',solar,pct,methods,flush=True);return
    parent=folder.parent;law=parent/'initial_distributions.csv'
    if not law.exists():
        metadata=initial_law(solar,law);metadata.update(configuration())
        (parent/'design.json').write_text(json.dumps(metadata,indent=2))
    op=GrowthOperator(n=288);op.retain_sensitivity=False;worker=None
    try:
        worker=Worker(folder/'households_production',pct/100,op.edges,pv_share=solar,
                      initial_distribution=law,exchange_scale=.16/(REFERENCE_SHARE*pct/100))
        E,P,owner,exchange=worker.config;baseline=worker.baseline
        assert abs(owner-solar*pct/100)<1e-12
        reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
        op.initial_dispatch=op.solve(baseline,baseline)
        full=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
        if not (folder/'baseline/summary.csv').exists():
            zero=np.zeros((1000,6));zero[:,0]=full
            export(folder,'baseline',dict(q=baseline,full=zero,local=0.,bellman=0.,mass=0.),
                   op.initial_dispatch,op,op.initial_dispatch['price'],0.,0.)
        target=folder/'mfg'
        if 'mfg' in methods and not (target/'summary.csv').exists():
            candidates=[]
            for oldsolar in [REFERENCE_SHARE,.05,.075,.10]:
                for oldpct in sorted(set(MFG_OWNERSHIP+[10])):
                    old=case_dir(oldsolar,oldpct)
                    if old==folder or not (old/'mfg/solution.npz').exists():continue
                    distance=abs(np.log(oldsolar/solar))+abs(np.log(oldpct/pct))
                    candidates.append((distance,oldsolar,oldpct,old))
            seed=None
            if candidates:
                _,osolar,opct,old=min(candidates,key=lambda x:x[0])
                oldprice=np.load(old/'mfg/solution.npz')['price']
                oldbase=loadcsv(old/'baseline/dispatch.csv')['price']
                seed=op.initial_dispatch['price']+(oldprice-oldbase)*(solar*pct)/(osolar*opct)
                print('MFG SEED',solar,pct,str(old),flush=True)
            r,d,cert=equilibrium(worker,op,'mfg',target,maxiter=100,initial_signal=seed)
            export(folder,'mfg',r,d,op,d['price'],E,P,cert)
        if 'tou' in methods and not (folder/'tou/summary.csv').exists():
            tariff=core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45]),
                np.array([0.,5+40/60,7.,17.,18.,21.,22.]),op.edges)
            r=worker.response(tariff);d=op.solve(r['q'],baseline)
            export(folder,'tou',r,d,op,tariff,E,P)
        if 'bmp' in methods and not (folder/'bmp/summary.csv').exists():
            np.savetxt(folder/'baseline_input.csv',np.c_[np.arange(1000)*.024,full],delimiter=',')
            if not (folder/'bmp_qp.csv').exists():
                subprocess.run([sys.executable,str(HERE/'solve_bmp_fixed_grid.py'),str(folder),str(E),str(P)],check=True)
            a=loadcsv(folder/'bmp_qp.csv');power=a['power'];lr=.08*(power/P)**2+.003*abs(power)
            r=dict(q=average(a['Q'],a['hour']),full=np.c_[a['Q'],a['B_start'],a['B_end'],power,abs(power),lr],
                   local=float(.024*lr.sum()),bellman=0.,mass=0.)
            d=op.solve(r['q'],baseline);export(folder,'bmp',r,d,op,np.zeros(288),E,P)
        (folder/'household_cases_complete.json').write_text(json.dumps(dict(
            passed=True,pv_share=solar,battery_ownership=pct,methods=methods,configuration_signature=signature()),indent=2))
        print('HOUSEHOLD CASE COMPLETE',solar,pct,methods,flush=True)
    finally:
        if worker:worker.close()
        worker=None;op=None;gc.collect()


def command(script,solar,pct):
    args=[sys.executable,'-u',str(HERE/script),'--solar',f'{100*solar:g}',
          '--pct',str(pct),'--case-dir',str(case_dir(solar,pct))]
    subprocess.run(args,cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','table','plots'],default='all');args=parser.parse_args()
    snapshot()
    (STUDY/'status.json').write_text(json.dumps(dict(complete=False,last_phase=args.phase,
        updated=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    if args.phase in ['all','table']:
        s=.075;pct=25;solve_households(s,pct,['mfg','tou','bmp'])
        if not (location(s,pct,'vpp')/'adoption_certificate.json').exists():command('vpp_hull.py',s,pct)
        if not (location(s,pct,'bess')/'certificate.json').exists():
            location(s,pct,'bess').mkdir(exist_ok=True)
            if not (location(s,pct,'bess')/'joint_lp_initializer.npz').exists():command('seed_bess_joint_lp.py',s,pct)
            command('bess_common_cost.py',s,pct)
    if args.phase in ['all','plots']:
        for solar in SOLARS:
            for pct in MFG_OWNERSHIP:solve_households(solar,pct,['mfg'])
    complete=all((location(s,p,'mfg')/'summary.json').exists() for s in SOLARS for p in MFG_OWNERSHIP)
    complete &= all((location(s,25,m)/'summary.csv').exists() for s in SOLARS for m in METHODS)
    (STUDY/'status.json').write_text(json.dumps(dict(complete=bool(complete),last_phase=args.phase,
        updated=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))


if __name__=='__main__':main()
