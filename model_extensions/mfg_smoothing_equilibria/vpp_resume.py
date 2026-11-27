"""Resume policy-column VPP optimization without discarding completed HJB work."""
import argparse,csv,json,shutil,subprocess,sys
import run as base
np=base.np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='10,50');ap.add_argument('--maxiter',type=int,default=300);ap.add_argument('--output',type=base.Path);args=ap.parse_args()
    root=args.output.resolve() if args.output else base.ROOT/'results/simulations/operator_penetration_smoothing200_20261101';base.OUT=root
    for pct in map(int,args.penetrations.split(',')):
        folder=root/f'pvowner{pct}pct';target=folder/'vpp_solver';backup=folder/'vpp_solver_before_resume_20261102'
        if not backup.exists():shutil.copytree(target,backup)
        Q=np.loadtxt(target/'columns_q.csv',delimiter=',',ndmin=2);F=np.loadtxt(target/'columns_local.csv',delimiter=',',ndmin=1)
        signals=np.loadtxt(target/'policy_signals.csv',delimiter=',',ndmin=2);saved_weights=np.loadtxt(target/'policy_weights.csv',delimiter=',',ndmin=1)
        weights=np.loadtxt(target/'weights.csv',delimiter=',',ndmin=1)
        op=base.RegularizedOperator(root/'inputs',warm_start=True)
        if signals.shape[1]<Q.shape[1]:
            assert Q.shape[1]==signals.shape[1]+1
            fresh=base.RegularizedOperator(root/'inputs').solve(Q[:,:len(saved_weights)]@saved_weights)
            signals=np.column_stack([signals,fresh['signal']])
        if len(weights)<Q.shape[1]:weights=np.r_[weights,np.zeros(Q.shape[1]-len(weights))]
        assert Q.shape[1]==len(F)==len(weights)==signals.shape[1]
        history=list(csv.DictReader((target/'history.csv').open()));counter=int(history[-1]['iteration'])
        worker=base.Worker(folder/'vpp_resume_households',pct/100)
        try:
            for it in range(counter+1,args.maxiter+1):
                q=Q@weights;local=float(F@weights);d=op.solve(q);oracle=worker.response(d['signal'])
                gap=float(local-oracle['local']+op.dt@(d['signal']*(q-oracle['q'])))
                err=oracle['bellman_weighted'];upper=gap+2*err;obj=local+d['bill']
                row=dict(iteration=it,objective=float(obj),gap=gap,active_policies=int(sum(weights>1e-8)),
                    bellman_error=oracle['bellman'],bellman_aggregate_error=err,bellman_relative_error=oracle['bellman_relative'],
                    gap_upper=upper,converged=bool(-1e-9<=gap and upper<=1e-8))
                assert obj<=float(history[-1]['objective'])+2e-9
                history.append(row);base.savecsv(target/'history.csv',history)
                np.savetxt(target/'policy_signals.csv',signals,delimiter=',');np.savetxt(target/'policy_weights.csv',weights,delimiter=',')
                print('RESUMED VPP',pct,row,flush=True)
                if row['converged']:
                    active=np.where(weights>1e-12)[0];aggregate=np.zeros((op.n,7));ids=[]
                    for j in active:
                        r=worker.response(signals[:,j]);assert max(abs(r['q']-Q[:,j]))<1e-8
                        aggregate+=weights[j]*r['a'];ids.append(dict(response_id=r['id'],weight=float(weights[j])))
                    assert abs(sum(weights[active])-1)<1e-9
                    np.savez_compressed(target/'certified_solution.npz',aggregate=aggregate,coordinator_signal=d['signal'],market_price=d['price'])
                    (target/'certified_summary.json').write_text(json.dumps(row,indent=2));base.savecsv(target/'active_responses.csv',ids)
                    break
                # A midpoint signal adds a feasible curved-policy refinement:
                # mixing two complete policies pays their averaged quadratic
                # penalty, while a fresh intermediate optimum can avoid that
                # excess. The exact oracle still supplies the certificate.
                pivot=int(np.argmax(weights));midpoint=.5*(signals[:,pivot]+d['signal'])
                additions=[oracle]
                if it%2==0 and max(abs(midpoint-d['signal']))>1e-5:
                    middle=worker.response(midpoint);additions.append(middle)
                    print('POLICY MIDPOINT',pct,it,'response',middle['id'],flush=True)
                for new in additions:
                    Q=np.column_stack([Q,new['q']]);F=np.r_[F,new['local']];signals=np.column_stack([signals,new['price']]);weights=np.r_[weights,0.]
                np.savetxt(target/'columns_q.csv',Q,delimiter=',');np.savetxt(target/'columns_local.csv',F,delimiter=',');np.savetxt(target/'weights_initial.csv',weights,delimiter=',')
                np.savetxt(target/'policy_signals.csv',signals,delimiter=',')
                subprocess.run([sys.executable,str(base.ROOT/'model_extensions/penetration_sweep/correct_weights.py'),str(target),str(root/'inputs')],check=True)
                weights=np.loadtxt(target/'weights.csv',delimiter=',',ndmin=1)
            else:raise RuntimeError('VPP resume did not meet the original gap tolerance')
        finally:worker.close()
if __name__=='__main__':main()
