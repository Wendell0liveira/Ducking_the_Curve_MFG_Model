"""Export only certified VPP refinements into the unpublished common sweep."""
import argparse,csv,json,shutil
import run as base
np=base.np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',required=True);ap.add_argument('--source',choices=['resume','polish','newton','refined'],required=True);ap.add_argument('--output',type=base.Path);args=ap.parse_args()
    root=args.output.resolve() if args.output else base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';op=base.RegularizedOperator(root/'inputs')
    for pct in map(int,args.penetrations.split(',')):
        folder=root/f'pvowner{pct}pct';target=folder/'vpp';target.mkdir(exist_ok=True)
        source=folder/dict(resume='vpp_solver',polish='vpp_polish',newton='vpp_newton_tracking',refined='vpp_refinement_master')[args.source]
        summary=json.loads((source/('certified_summary.json' if args.source=='resume' else 'summary.json')).read_text())
        assert summary['converged']
        gap=float(summary['gap'] if args.source in ('resume','refined') else summary['first_order_gap']);assert -1e-9<=gap<=1e-8
        a=np.load(source/('certified_solution.npz' if args.source=='resume' else 'solution.npz'))
        agg=a['aggregate'];q=agg[:,0];d=op.solve(q);dt=op.dt
        if args.source=='refined':
            assert summary['gap_upper']<=1e-8 and summary['objective']<=summary['reference_objective']+1e-9
            old=folder/'vpp_solver';backup=folder/'vpp_solver_before_refined'
            if not backup.exists():shutil.copytree(old,backup)
            history=list(csv.DictReader((backup/'history.csv').open()));offset=int(history[-1]['iteration'])
            for item in csv.DictReader((source/'history.csv').open()):
                row={k:float('nan') for k in history[-1]}
                row.update({k:v for k,v in item.items() if k in row});row['iteration']=offset+int(item['iteration'])
                assert float(row['objective'])<=float(history[-1]['objective'])+2e-10
                history.append(row)
            base.savecsv(old/'history.csv',history)
            for name in ['policy_signals.csv','policy_weights.csv','columns_q.csv','columns_local.csv','weights.csv','weights_initial.csv']:
                shutil.copy2(source/name,old/name)
            (old/'algorithm.json').write_text(json.dumps(dict(method=summary['algorithm'],
                refinement_history=str(source/'history.csv'),newton_trials=str(folder/'vpp_newton_tracking/history.csv'),
                reference_objective=summary['reference_objective']),indent=2))
        if args.source in ('polish','newton'):
            assert summary['objective']<=summary['reference_objective']+1e-9
            assert summary.get('gap_upper',gap)<=1e-8
            old=folder/'vpp_solver';backup=folder/('vpp_solver_before_'+args.source)
            if not backup.exists():shutil.copytree(old,backup)
            np.savetxt(old/'policy_signals.csv',a['signal'][:,None],delimiter=',');np.savetxt(old/'policy_weights.csv',[1.],delimiter=',')
            np.savetxt(old/'columns_q.csv',q[:,None],delimiter=',');np.savetxt(old/'columns_local.csv',[float(op.dt@agg[:,4])],delimiter=',')
            for name in ['weights.csv','weights_initial.csv']:np.savetxt(old/name,[1.],delimiter=',')
            history=list(csv.DictReader((backup/'history.csv').open()))
            final=dict(history[-1]);final.update(iteration=int(final['iteration'])+1,objective=summary['objective'],gap=gap,converged=True)
            if 'gap_upper' in final:final['gap_upper']=summary.get('gap_upper',gap)
            if 'active' in final:final['active']=1
            if 'active_policies' in final:final['active_policies']=1
            wf=folder/('vpp_polish_households' if args.source=='polish' else 'vpp_newton_tracking_households')
            audit=np.loadtxt(wf/f"response_{int(summary['oracle_id'])}/summary.csv",delimiter=',').reshape(-1)
            for name,value in [('bellman_error',audit[1]),('bellman_aggregate_error',audit[5]),('bellman_relative_error',audit[6])]:
                if name in final:final[name]=float(value)
            assert summary['objective']<=float(history[-1]['objective'])+1e-9
            history.append(final);base.savecsv(old/'history.csv',history)
            (old/'algorithm.json').write_text(json.dumps(dict(method=summary.get('algorithm','policy_refinement'),
                history_contains_incumbent_certification_checkpoints=True,refinement_iterations=summary['iterations'],
                refinement_history=str(source/'history.csv'),reference_objective=summary['reference_objective']),indent=2))
        keys=['hour','Q','B_start','B_end','power','absolute_power','market_price','signal','local_penalty','hydro','thermal','wind','solar','curtailment']
        gen=d['x'];matrix=np.column_stack([op.lp.edges[:-1],q,agg[:,1:4],agg[:,5],d['price'],d['signal'],agg[:,4],
             gen[:,0],op.lp.fixed+gen[:,1:4].sum(axis=1),gen[:,4],gen[:,5],op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5]])
        np.savetxt(target/'trajectory.csv',matrix,delimiter=',',header=','.join(keys),comments='',fmt='%.17g')
        row=next(csv.DictReader((folder/'mfg/summary.csv').open()));wear=.003*float(dt@agg[:,5]);local=float(dt@agg[:,4])
        row.update(method='vpp',converged='true',first_order_gap=gap,signal_residual=float('nan'),physical_cost=d['physical_cost']/op.scale,
            thermal_cost=d['immediate_cost']/op.scale,water_cost=d['physical_water_cost']/op.scale,throughput_cost=wear,
            common_cost=d['physical_cost']/op.scale+wear,throughput_kwh=float(dt@agg[:,5]),local_penalty=local,
            collective_bill_objective=local+d['bill'],potential=local+d['smooth_cost'],peak_soc=float(max(agg[:,2])),terminal_soc=float(agg[-1,2]),
            soc_error=float(max(abs(agg[:,2]-agg[:,1]-dt*agg[:,3]))),balance_error=d['balance_error'],water_kkt=d['water_stationarity_error'],
            hydro_kwh=float(dt@gen[:,0]),thermal_kwh=float(dt@(op.lp.fixed+gen[:,1:4].sum(axis=1))),renewable_kwh=float(dt@(gen[:,4]+gen[:,5])),
            curtailment_kwh=float(dt@(op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5])))
        if args.source=='refined':
            cache={}
            for wf in [folder/'vpp_newton_tracking_households',folder/'vpp_refinement_master_households']:
                for path in wf.glob('request_*.csv'):
                    audit=wf/('response_'+path.stem.split('_')[1])/'summary.csv'
                    if audit.exists():cache[np.loadtxt(path,delimiter=',').tobytes()]=audit
            signals=np.loadtxt(source/'policy_signals.csv',delimiter=',',ndmin=2)
            weights=np.loadtxt(source/'policy_weights.csv',delimiter=',',ndmin=1)
            audits=[np.loadtxt(cache[signals[:,j].tobytes()],delimiter=',').reshape(-1) for j in np.flatnonzero(weights>0)]
        elif args.source=='resume':
            ids=[int(r['response_id']) for r in csv.DictReader((source/'active_responses.csv').open())]
            worker_folder=folder/'vpp_resume_households'
        else:
            ids=[int(summary['response_id'])];worker_folder=folder/('vpp_polish_households' if args.source=='polish' else 'vpp_newton_tracking_households')
        if args.source!='refined':audits=[np.loadtxt(worker_folder/f'response_{i}/summary.csv',delimiter=',').reshape(-1) for i in ids]
        row['bellman_error']=float(max(a[1] for a in audits));row['mass_error']=float(max(a[2] for a in audits))
        base.savecsv(target/'summary.csv',[row]);print('EXPORTED CERTIFIED VPP',pct,gap,flush=True)
if __name__=='__main__':main()
