"""Isolated full-household VPP experiment with explicit objective and certificates.

Reuses feasible accepted policies as initial columns; every final certificate
uses a fresh 141 x 141 x 1001 household oracle. Publication files are untouched.
"""
from campaign import *
from scipy.optimize import minimize, LinearConstraint, brentq
from diagnose_vpp_signal import roughness, shape, table
import gzip

SOURCE=ROOT/'results/simulations/ons_regional_operator_20261102'
EXPERIMENT=ROOT/'results/diagnostics/vpp_signal_improvement_20261103'


class CompactWorker(Worker):
    def response(self, *args, **kwargs):
        return super().response(*args, **kwargs)


def run(pct, factor, ramp_penalty, maxiter):
    name=f'e{factor:g}_b1_r{ramp_penalty:g}_p{pct}'
    dest=EXPERIMENT/name; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'certificate.json').exists():
        print('ALREADY CERTIFIED',name,flush=True); return
    op=SmoothOperator(n=288,entropy=.000625*factor,barrier=5e-9)
    op.retain_sensitivity=False; op.cache_path=dest/'dispatch_warm.npz'
    folder=SOURCE/f'pvowner{pct}pct'
    base=table(folder/'baseline/trajectory.csv'); baseline=core.average_saved(base['Q'],base['hour'],op.edges)
    bmp=table(SOURCE/'pvowner100pct/bmp/trajectory.csv'); qbmp=core.average_saved(bmp['Q'],bmp['hour'],op.edges)
    denominator=sum(shape(baseline,baseline,op.dt))-sum(shape(qbmp,baseline,op.dt))
    for warm in [op.cache_path,ROOT/f'results/diagnostics/vpp_signal_20261103/p{pct}_n288_e20_b1.npz',
            ROOT/f'results/diagnostics/vpp_signal_20261103/p{pct}_n288_e20_b20.npz']:
        if warm.exists():
            with np.load(warm) as data:
                op.previous=dict(v=data['v'].copy(),b=data['b' if 'b' in data else 'rhs'].copy())
            break
    def ramp(q):return float(2/op.dt*np.sum(np.diff(np.r_[baseline[0],q])**2))
    def ramp_gradient(q):
        delta=np.diff(np.r_[baseline[0],q]); result=delta.copy(); result[:-1]-=delta[1:]
        return 4/op.dt**2*result
    evaluations=0
    def dispatch(q):
        nonlocal evaluations
        evaluations+=1
        return op.solve(q,baseline)
    checkpoint=dest/'checkpoint.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            Q=data['Q'].copy(); F=data['F'].copy(); full=data['full'].copy()
            signals=data['signals'].copy(); weights=data['weights'].copy()
        history=json.loads((dest/'history.json').read_text())
    else:
        columns=[]; costs=[]; paths=[]; inputs=[]
        for method in ['vpp','mfg']:
            with np.load(folder/method/'solution.npz') as data:
                columns.append(data['q'].copy()); paths.append(data['full'].copy());inputs.append(data['signal'].copy())
            costs.append(json.loads((folder/method/'summary.json').read_text())['local_cost'])
        Q=np.column_stack(columns); F=np.array(costs); full=np.stack(paths,axis=2);signals=np.column_stack(inputs)
        values=[F[j]+dispatch(Q[:,j])['bill']+ramp_penalty*ramp(Q[:,j]) for j in range(Q.shape[1])]
        weights=np.zeros(len(values));weights[int(np.argmin(values))]=1.;history=[]
    initial_q=Q@weights
    initial_value=float(F@weights+dispatch(initial_q)['bill']+ramp_penalty*ramp(initial_q))
    (dest/'design.json').write_text(json.dumps(dict(penetration=pct,entropy=op.entropy,barrier=op.barrier,
        aggregate_ramp_penalty=ramp_penalty,operator_steps=288,household_steps=1000,Nb=141,Nd=141,
        initial_objective=initial_value,objective='settlement bill + original local penalties + declared optional ramp penalty',
        stationarity_tolerance=1e-8,global_optimality_claim=False),indent=2))
    worker=None
    try:
        worker=CompactWorker(dest/'households',pct/100,op.edges)
        assert max(abs(worker.baseline-baseline))<1e-10
        for iteration in range(len(history)+1,maxiter+1):
            # Repeated oracle calls can return the same complete policy. Merge
            # those exact columns before the small constrained master solve.
            unique=[]; merged=[]
            for j in range(len(weights)):
                duplicate=next((k for k,i in enumerate(unique)
                    if abs(F[j]-F[i])<1e-13 and max(abs(Q[:,j]-Q[:,i]))<1e-13
                    and np.max(abs(full[:,:,j]-full[:,:,i]))<1e-12),None)
                if duplicate is None:unique.append(j);merged.append(weights[j])
                else:merged[duplicate]+=weights[j]
            if len(unique)<len(weights):
                Q=Q[:,unique];F=F[unique];full=full[:,:,unique];signals=signals[:,unique];weights=np.array(merged)
            # Restricted fully corrective steps stay close enough to reuse the
            # precise dispatch solve; the fresh HJB gap below is unrestricted.
            for correction in range(12):
                cache={}
                def fg(w):
                    if 'w' in cache and np.array_equal(cache['w'],w):return cache['value'],cache['gradient']
                    total=float(sum(w)); normalized=w/total; q=Q@normalized
                    state=dispatch(q); signal=state['signal']+ramp_penalty*ramp_gradient(q)
                    gradient=(F-F[0])+op.dt*(Q-Q[:,[0]]).T@signal
                    gradient=(gradient-gradient@normalized)/total
                    value=float(F@normalized+state['bill']+ramp_penalty*ramp(q))
                    cache.update(w=w.copy(),value=value,gradient=gradient,state=state,signal=signal)
                    return value,gradient
                anchor=Q@weights; initial,g=fg(weights)
                scale=max(1e-7,float(g@weights-min(g)))
                def objective(w):
                    value,g=fg(w);return (value-initial)/scale,g/scale
                result=minimize(objective,weights,jac=True,method='SLSQP',bounds=[(0,1)]*len(weights),
                    constraints=[{'type':'eq','fun':lambda w:sum(w)-1,'jac':lambda w:np.ones(len(w))},
                        LinearConstraint(Q,anchor-.001,anchor+.001)],
                    options=dict(maxiter=100,ftol=2e-11))
                trial=np.maximum(result.x,0);trial/=sum(trial);candidate=fg(trial)[0]
                if candidate<=initial+1e-11:weights=trial
                value,g=fg(weights); restricted=float(g@weights-min(g))
                if restricted>1e-9 and initial-value<2e-11:
                    # SLSQP can report success at a face with a measurable
                    # descent direction. A pairwise feasible correction uses
                    # the analytic directional derivative for its line search.
                    active=np.flatnonzero(weights>1e-12)
                    leave=int(active[np.argmax(g[active])]); enter=int(np.argmin(g))
                    start_weights=weights.copy()
                    limit=min(weights[leave],.001/max(float(max(abs(Q[:,enter]-Q[:,leave]))),1e-20))
                    def along(step):
                        w=start_weights.copy();w[leave]-=step;w[enter]+=step
                        v,gradient=fg(w)
                        return v,float(gradient[enter]-gradient[leave]),w
                    if leave!=enter and limit>1e-14:
                        end_value,end_slope,_=along(limit)
                        step=brentq(lambda a:along(a)[1],0.,limit,xtol=1e-9,maxiter=50) if end_slope>0 else limit
                        for _ in range(20):
                            trial_value,_,trial_weights=along(step)
                            if trial_value<value-1e-13:
                                weights=trial_weights;break
                            step*=.5
                        value,g=fg(weights);restricted=float(g@weights-min(g))
                        print('PAIRWISE',name,iteration,value,restricted,flush=True)
                print('MASTER',name,iteration,correction,value,restricted,result.message,flush=True)
                if restricted<1e-10 or initial-value<2e-12:break
            q=Q@weights; state=cache['state']; signal=cache['signal']; local=float(F@weights)
            oracle=worker.response(signal)
            gap=float(local-oracle['local']+op.dt*signal@(q-oracle['q']))
            assert gap>=-1e-8
            if history:assert value<=history[-1]['objective']+2e-9
            flat,ramps=shape(q,baseline,op.dt)
            row=dict(iteration=iteration,objective=value,bill=state['bill'],local_cost=local,
                added_ramp_cost=ramp_penalty*ramp(q),gap=max(0.,gap),restricted_gap=restricted,
                signal_total_variation=roughness(signal)['total_variation'],recovery=100*(sum(shape(baseline,baseline,op.dt))-flat-ramps)/denominator,
                active_policies=int(sum(weights>1e-12)),dispatch_evaluations=evaluations,oracle_seconds=oracle['seconds'])
            history.append(row);(dest/'history.json').write_text(json.dumps(history,indent=2))
            print('CANDIDATE',name,json.dumps(row),flush=True)
            if gap<=1e-8:
                physical=full@weights
                assert max(abs(core.average_saved(physical[:,0],np.arange(1000)*.024,op.edges)-q))<1e-10
                assert max(abs(physical[:,0]-base['Q']-physical[:,3]))<1e-9
                assert max(abs(physical[:,2]-physical[:,1]-.024*physical[:,3]))<1e-9
                assert abs(.024*sum(physical[:,5])-local)<1e-10
                assert state['balance_error']<1e-10 and state['stationarity']<1e-8 and state['reserve_margin_gw']>0
                certificate=dict(**row,converged=True,kind='fresh full-grid household first-order stationarity',
                    household_bellman_error=oracle['bellman'],household_mass_error=oracle['mass'],
                    operator_balance_error=state['balance_error'],operator_stationarity=state['stationarity'],
                    entropy=op.entropy,barrier=op.barrier,ramp_penalty=ramp_penalty,global_optimality_claim=False,
                    physical_cost=state['physical_cost'],throughput=float(.024*sum(physical[:,4])),
                    maximum_ramp_5min=float(max(abs(np.diff(q)))/op.dt),signal_roughness=roughness(signal),
                    price_roughness=roughness(state['price']),penalty_changes_declared=True)
                np.savez_compressed(dest/'solution.npz',q=q,baseline=baseline,price=state['price'],signal=signal,
                    raw_vpp_signal=state['signal'],full=physical,weights=weights,policy_signals=signals,
                    hydro=state['hydro'],thermal=state['thermal'],flow=state['flow'])
                (dest/'certificate.json').write_text(json.dumps(certificate,indent=2));break
            Q=np.column_stack([Q,oracle['q']]); F=np.r_[F,oracle['local']]
            full=np.concatenate([full,oracle['full'][:,:,None]],axis=2);signals=np.column_stack([signals,signal]);weights=np.r_[weights,0.]
            # Keep the accepted active policies and a few latest oracle columns.
            if len(weights)>14:
                keep=np.unique(np.r_[np.flatnonzero(weights>1e-12),len(weights)-3,len(weights)-2,len(weights)-1])
                Q=Q[:,keep];F=F[keep];full=full[:,:,keep];signals=signals[:,keep];weights=weights[keep];weights/=sum(weights)
            np.savez_compressed(checkpoint,Q=Q,F=F,full=full,signals=signals,weights=weights)
        else:raise RuntimeError('Candidate did not meet the full-grid first-order tolerance')
    finally:
        if worker:worker.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pct',type=int,required=True)
    p.add_argument('--entropy-factor',type=float,default=20);p.add_argument('--ramp-penalty',type=float,default=0)
    p.add_argument('--maxiter',type=int,default=100);a=p.parse_args()
    run(a.pct,a.entropy_factor,a.ramp_penalty,a.maxiter)
