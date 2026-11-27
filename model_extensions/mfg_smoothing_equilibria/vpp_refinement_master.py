"""Check a complete-policy mixture of nearby Newton trials with the original gap."""
import argparse,csv,json,subprocess,sys
import run as base
np=base.np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetration',type=int,default=50);ap.add_argument('--output',type=base.Path);ap.add_argument('--maxiter',type=int,default=300);args=ap.parse_args();pct=args.penetration
    root=args.output.resolve() if args.output else base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root;folder=root/f'pvowner{pct}pct'
    source=folder/'vpp_newton_tracking_households';target=folder/'vpp_refinement_master';target.mkdir(exist_ok=True)
    p=np.loadtxt(folder/'vpp_newton_tracking/last_signal.csv',delimiter=',')
    responses=[];seen=set()
    for path in sorted(source.glob('response_*/summary.csv'),key=lambda p:int(p.parent.name.split('_')[1])):
        i=int(path.parent.name.split('_')[1]);price=np.loadtxt(source/f'request_{i}.csv',delimiter=',')
        key=price.tobytes()
        if key in seen:continue
        seen.add(key);a=np.loadtxt(path.parent/'aggregate.csv',delimiter=',');s=np.loadtxt(path,delimiter=',')
        responses.append(dict(id=i,price=price,a=a,local=float(s[0])))
    pivot=next(i for i,r in enumerate(responses) if np.array_equal(r['price'],p))
    # Preserve all complete feasible responses, including their exact local costs.
    Q=np.column_stack([r['a'][:,0] for r in responses]);F=np.array([r['local'] for r in responses]);w=np.zeros(len(F));w[pivot]=1
    op=base.RegularizedOperator(root/'inputs',warm_start=True)
    reference=float(F@w+op.solve(Q@w)['bill']);history=[]
    worker=base.Worker(folder/'vpp_refinement_master_households',pct/100)
    try:
        if (target/'policy_signals.csv').exists():
            oldsignals=np.loadtxt(target/'policy_signals.csv',delimiter=',',ndmin=2)
            oldw=np.loadtxt(target/'policy_weights.csv',delimiter=',',ndmin=1)
            pool={r['price'].tobytes():r for r in responses}
            responses=[]
            for signal in oldsignals.T:
                r=pool.get(signal.tobytes())
                if r is None:r=worker.response(signal)
                responses.append(r)
            Q=np.column_stack([r['a'][:,0] for r in responses]);F=np.array([r['local'] for r in responses]);w=oldw
            history=list(csv.DictReader((target/'history.csv').open()))
            reference=float(history[0]['objective'])
        counter=int(history[-1]['iteration']) if history else 0
        for iteration in range(counter+1,counter+args.maxiter+1):
            for name,value in [('columns_q',Q),('columns_local',F),('weights_initial',w)]:np.savetxt(target/(name+'.csv'),value,delimiter=',')
            tolerance=1e-12 if history and float(history[-1]['gap'])<1e-6 else 2e-10
            subprocess.run([sys.executable,str(base.ROOT/'model_extensions/penetration_sweep/correct_weights.py'),str(target),str(root/'inputs'),str(tolerance)],check=True)
            w=np.loadtxt(target/'weights.csv',delimiter=',',ndmin=1);q=Q@w;local=float(F@w);d=op.solve(q)
            oracle=worker.response(d['signal']);gap=float(local-oracle['local']+op.dt@(d['signal']*(q-oracle['q'])))
            upper=gap+2*oracle['bellman_weighted'];objective=local+d['bill']
            row=dict(iteration=iteration,objective=objective,gap=gap,gap_upper=upper,converged=bool(-1e-9<=gap and upper<=1e-8))
            assert objective<=reference+1e-9 and (not history or objective<=float(history[-1]['objective'])+2e-10)
            history.append(row);base.savecsv(target/'history.csv',history);print('REFINEMENT MASTER',pct,row,flush=True)
            np.savetxt(target/'policy_signals.csv',np.column_stack([r['price'] for r in responses]),delimiter=',');np.savetxt(target/'policy_weights.csv',w,delimiter=',')
            if row['converged']:
                aggregate=sum(weight*r['a'] for weight,r in zip(w,responses))
                np.savez_compressed(target/'solution.npz',aggregate=aggregate,coordinator_signal=d['signal'],market_price=d['price'])
                (target/'summary.json').write_text(json.dumps(dict(**row,reference_objective=reference,oracle_id=oracle['id'],
                    algorithm='Feasible complete-policy correction of safeguarded Newton trials'),indent=2));break
            average=np.column_stack([r['price'] for r in responses])@w
            nearby=worker.response(average)
            for extra in [oracle,nearby]:
                responses.append(dict(id=extra['id'],price=extra['price'],a=extra['a'],local=extra['local']))
                Q=np.column_stack([Q,extra['q']]);F=np.r_[F,extra['local']];w=np.r_[w,0.]
        else:raise RuntimeError('Refinement master did not meet the original gap threshold')
    finally:worker.close()

if __name__=='__main__':main()
