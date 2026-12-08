"""Fallback: feasible complete-policy correction for the same regional VPP bill."""
from campaign import *
from scipy.optimize import minimize,LinearConstraint,brentq
from run_all import export
from types import SimpleNamespace

def main(*, operator_factory=None, use_neighbor_seeding=True, max_iterations=None,
         initial_policy_dir=None, initial_dispatch=None):
    parser=argparse.ArgumentParser();parser.add_argument('--pct',type=int,required=True)
    parser.add_argument('--solar',type=float)
    parser.add_argument('--case-dir',type=Path);args=parser.parse_args()
    growth=args.solar is not None
    if growth:
        from pv_growth import GROWTH,GrowthOperator,REFERENCE_SHARE
        from vpp_bill_master import BillOperator,quadratic_master
        folder=args.case_dir or GROWTH/f'pv{args.solar:g}pct'/f'pvowner{args.pct}pct'
    else:folder=OUT/f'pvowner{args.pct}pct'
    target=folder/'vpp';target.mkdir(exist_ok=True)
    if growth and (target/'adoption_certificate.json').exists():
        assert json.loads((target/'adoption_certificate.json').read_text())['passed']
        print('REUSED CERTIFIED ADOPTION VPP',args.solar,args.pct,flush=True);return
    operator = operator_factory or (BillOperator if growth else SmoothOperator)
    op=operator(n=288);op.retain_sensitivity=False
    if growth:op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    if growth:
        reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
        op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
        worker_kwargs=dict(pv_share=args.solar/100,
            initial_distribution=folder.parent/'initial_distributions.csv',
            exchange_scale=float(np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')[3]))
    else:worker_kwargs={}
    candidates=[];seen=set();source=folder/'households_production'
    def existing(path):return path if path.exists() else path.with_suffix(path.suffix+'.gz')
    paths=[]
    for name in ['households_production','vpp_hull_households','vpp_polish_households','vpp_probe_households']:
        if initial_policy_dir is not None and not (target/'hull_checkpoint.npz').exists():
            if folder/name != initial_policy_dir:continue
        for path in (folder/name).glob('response_*.csv*'):
            if path.suffix=='.gz' and path.with_suffix('').exists():continue
            paths.append(path)
    for path in sorted(paths,key=lambda p:(str(p.parent),int(p.name.split('_')[-1].split('.')[0]))):
        i=int(path.name.split('_')[-1].split('.')[0]);request=existing(path.parent/f'request_{i}.csv');full=existing(path.parent/f'full_response_{i}.csv');checks=existing(path.parent/f'checks_{i}.csv')
        if not all(p.exists() for p in [request,full,checks]):continue
        signal=np.loadtxt(request,delimiter=',',ndmin=1);a=np.loadtxt(path,delimiter=',')
        if len(signal)!=op.n or len(a)!=op.n:continue
        key=signal.tobytes()
        if key in seen:continue
        seen.add(key);c=np.loadtxt(checks,delimiter=',')
        candidates.append(dict(signal=signal,q=a[:,0],trajectory=a,full=np.loadtxt(full,delimiter=','),
            local=float(c[0]),bellman=float(c[1]),mass=float(c[2]),soc=float(c[3]),id=i,source=str(path.parent)))
    if not candidates:raise RuntimeError('No feasible household policies saved for VPP correction')
    # Select the best recorded VPP trials before expensive operator re-solves.
    # At this point the failed signal iteration has not started BESS.
    history_path=target/'history.csv'
    checkpoint=target/'hull_checkpoint.npz'
    if not checkpoint.exists():
        for name in ([] if initial_dispatch is not None else
                     ['dispatch_warm.npz','coupled_checkpoint.npz','potential_checkpoint.npz','newton_checkpoint.npz']):
            warm=folder/'mfg'/name
            if not warm.exists():continue
            with np.load(warm) as point:
                vkey='v' if 'v' in point else 'dispatch_v'
                bkey='b' if 'b' in point else 'dispatch_b'
                op.previous=dict(v=point[vkey].copy(),b=point[bkey].copy())
            break
        if initial_dispatch is not None:
            op.previous=initial_dispatch
    if not checkpoint.exists() and (folder/'mfg/summary.json').exists():
        hist=list(csv.DictReader(history_path.open())) if history_path.exists() else []
        anchor=json.loads((folder/'mfg/summary.json').read_text()).get('worker_response_id')
        if anchor is not None:
            ids={int(anchor)}
            accepted_signal=np.load(folder/'mfg/solution.npz')['signal']
            for row in sorted(hist,key=lambda row:float(row['objective']))[:8]:
                ids.add(int(float(row['response_id'])) if 'response_id' in row else int(anchor)+1+int(float(row['iteration'])))
            selected=[r for r in candidates if r['source']!=str(source) or r['id'] in ids
                or np.max(abs(r['signal']-accepted_signal))<1e-14]
            if selected:candidates=selected
    # Re-evaluate selected saved policies, retaining completed HJB work.
    if checkpoint.exists():
        cp=np.load(checkpoint);columns=[]
        if 'dispatch_v' in cp:
            op.previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
        for signal in cp['signals'].T:
            matches=[r for r in candidates if np.max(abs(r['signal']-signal))<1e-14]
            assert matches,'Missing complete policy for checkpoint signal'
            columns.append(matches[0])
        weights=cp['weights'].copy()
        assert np.max(abs(np.column_stack([r['q'] for r in columns])-cp['Q']))<1e-12
        for r in candidates:
            if r['source']!=str(source) and not any(np.array_equal(r['signal'],s['signal']) for s in columns):
                columns.append(r);weights=np.r_[weights,0.]
        history=list(csv.DictReader((target/'hull_history.csv').open()))
        history=[{k:(v=='True' if k=='converged' else float(v)) for k,v in row.items()} for row in history]
        reference=float(history[-1]['objective'])
    else:
        values=[]
        for r in candidates:
            d=op.solve(r['q'],baseline);values.append(r['local']+d['bill'])
        indices=np.argsort(values)[:min(8,len(values))];columns=[candidates[j] for j in indices]
        weights=np.zeros(len(columns));weights[0]=1.;history=[]
        reference=min(values)
    worker=None
    try:
        # Complete the initial dispatch before allocating the large household
        # value/control arrays in the separate Julia worker.
        op.solve(sum(w*r['q'] for w,r in zip(weights,columns)),baseline)
        worker=Worker(folder/'vpp_hull_households',args.pct/100,op.edges,**worker_kwargs)
        worker.counter=max([r['id'] for r in candidates if r['source']!=str(source)]+[0])
        neighbors=([p for p in [10,25,50,75,100] if p!=args.pct and
            (folder.parent/f'pvowner{p}pct/vpp/adoption_certificate.json').exists()] if growth else [])
        previous=None
        active_root=ROOT/'results/simulations/paper_q2_10pct_20261110'
        active70=ROOT/'results/simulations/paper_q2_70pct_20261115'
        density_campaign=False
        try:
            design=json.loads((folder.parent/'design.json').read_text())
            density_campaign=(design.get('weight_factor')==.7 and
                              design.get('ownership_grid')==list(range(5,101,5)))
        except (OSError,ValueError):pass
        if folder.is_relative_to(active70) or density_campaign:active_root=active70
        if use_neighbor_seeding and growth and (folder.is_relative_to(active_root) or density_campaign) and not checkpoint.exists():
            if active_root==active70:
                from paper_weight70 import cases as active_cases,case_dir as active_case_dir
            else:
                from paper_weight10 import cases as active_cases,case_dir as active_case_dir
            available=[(s,p) for s,p in active_cases() if
                (active_case_dir(s,p)/'vpp/adoption_certificate.json').exists() and active_case_dir(s,p)!=folder]
            if available:
                s,p=min(available,key=lambda c:abs(np.log((100*c[0])/args.solar))+abs(np.log(c[1]/args.pct)))
                previous=active_case_dir(s,p)
        elif use_neighbor_seeding and growth and args.solar in [7.5,10] and not checkpoint.exists():
            previous=(folder.parent/f'pvowner{min(neighbors,key=lambda p:abs(p-args.pct))}pct'
                if neighbors else GROWTH/'pv5pct'/f'pvowner{args.pct}pct')
        if previous is not None:
            seed=(np.load(previous/'vpp/solution.npz')['signal']+
                np.load(folder/'mfg/solution.npz')['price']-
                np.load(previous/'mfg/solution.npz')['price'])
            response=worker.response(seed)
            try:
                trial=op.solve(response['q'],baseline);trial_value=response['local']+trial['bill']
                columns.append(dict(**response,signal=seed.copy()))
                weights=np.r_[weights,0.]
                if trial_value<reference-1e-8:
                    weights=np.zeros(len(columns));weights[-1]=1.;reference=float(trial_value)
                    print('ACCEPTED NEIGHBORING-ADOPTION VPP WARM START',str(previous),trial_value,flush=True)
                else:
                    print('RETAINED NEIGHBORING-ADOPTION POLICY COLUMN',str(previous),trial_value,flush=True)
            except (ValueError,RuntimeError) as error:
                print('KEPT MFG VPP WARM START',str(error),flush=True)
        limit=201 if max_iterations is None else len(history)+max_iterations+1
        for iteration in range(len(history)+1,limit):
            # Remove numerically inactive columns from the small master only.
            # All complete policies remain saved, and the fresh global oracle
            # still checks the unrestricted household first-order condition.
            if history and len(columns)>12:
                cutoff=1e-8 if float(history[-1]['gap'])>1e-7 else 1e-11
                keep=np.unique(np.r_[np.flatnonzero(weights>cutoff),len(columns)-2,len(columns)-1])
                reduced=weights[keep];reduced/=sum(reduced)
                reduced_q=sum(w*columns[j]['q'] for w,j in zip(reduced,keep))
                reduced_f=sum(w*columns[j]['local'] for w,j in zip(reduced,keep))
                reduced_value=reduced_f+op.solve(reduced_q,baseline)['bill']
                if reduced_value<=float(history[-1]['objective'])+5e-10:
                    columns=[columns[j] for j in keep];weights=reduced
            # A fresh policy at the weighted input signal often improves upon
            # random assignment of nearby policies. It remains an ordinary
            # feasible HJB column, never an averaged feedback table.
            centroid=np.column_stack([r['signal'] for r in columns])@weights
            if not any(np.max(abs(centroid-r['signal']))<1e-13 for r in columns):
                candidate=worker.response(centroid)
                columns.append(dict(**candidate,signal=centroid.copy()));weights=np.r_[weights,0.]
            Q=np.column_stack([r['q'] for r in columns]);F=np.array([r['local'] for r in columns])
            cached={}
            def fg(w):
                if 'w' in cached and np.array_equal(cached['w'],w):return cached['value'],cached['gradient']
                total=float(sum(w));normalized=w/total
                try:d=op.solve(Q@normalized,baseline)
                except RuntimeError:
                    # A failed warm initialization is not an infeasibility
                    # certificate. Retry from a newly certified strict point.
                    op.previous=None
                    if hasattr(op,'nlp_previous'):del op.nlp_previous
                    d=op.solve(Q@normalized,baseline)
                gradient=(F-F[0])+op.dt*(Q-Q[:,[0]]).T@d['signal']
                gradient=(gradient-gradient@normalized)/total
                value=float(F@normalized+d['bill'])
                cached.update(w=w.copy(),value=value,gradient=gradient,state=d)
                return value,gradient
            initial=fg(weights)[0]
            scale=max(1e-6,float(fg(weights)[1]@weights-min(fg(weights)[1])))
            def objective(w):
                v,g=fg(w);return (v-initial)/scale,g/scale
            # Recentered demand steps keep trial dispatches near the strict
            # feasible incumbent. This restricts a numerical correction step,
            # while the final fresh oracle gap is checked without this bound.
            incumbent=Q@weights
            last_gap=float(history[-1]['gap']) if history else 1.
            inner_tol=1e-7 if last_gap>1e-4 else 1e-10 if last_gap>1e-7 else 1e-12
            if growth:inner_tol=max(inner_tol,1e-8)
            radius=(.05 if last_gap>1e-3 else .02 if last_gap>1e-4 else .006) if growth and last_gap>1e-6 else .001
            def paired_master(start):
                w=start.copy();moves=0
                for moves in range(1,7):
                    oldvalue,grad=fg(w)
                    if grad@w-min(grad)<5e-10:break
                    active=np.flatnonzero(w>1e-12)
                    leave=int(active[np.argmax(grad[active])]);enter=int(np.argmin(grad))
                    if leave==enter:break
                    dq=Q[:,enter]-Q[:,leave];qnow=Q@w
                    limit=float(w[leave])
                    pos=dq>1e-16;neg=dq< -1e-16
                    if pos.any():limit=min(limit,float(np.min((incumbent[pos]+radius-qnow[pos])/dq[pos])))
                    if neg.any():limit=min(limit,float(np.min((incumbent[neg]-radius-qnow[neg])/dq[neg])))
                    # Keep successive RHS changes below the expensive native
                    # reinitialization threshold, independently of PV share.
                    change=float(max(abs(op.D@dq)))
                    if change>0:limit=min(limit,.0006/change)
                    if limit<=1e-13:break
                    origin=w.copy()
                    def along(step):
                        trial=origin.copy();trial[leave]-=step;trial[enter]+=step
                        val,g=fg(trial);return val,float(g[enter]-g[leave]),trial
                    end,slope,_=along(limit)
                    step=brentq(lambda a:along(a)[1],0.,limit,xtol=1e-10,maxiter=40) if slope>0 else limit
                    for _ in range(20):
                        proposed,_,trial=along(step)
                        if proposed<=oldvalue+2e-10:w=trial;break
                        step*=.5
                    else:break
                    fg(w)
                return SimpleNamespace(x=w,nit=moves,message='Bounded pairwise policy correction')
            while True:
                try:
                    if growth:
                        result=quadratic_master(op,Q,fg,weights,incumbent,radius)
                        if fg(result.x)[0]>=initial-2e-11:result=paired_master(result.x)
                    else:result=minimize(objective,weights,jac=True,method='SLSQP',bounds=[(0,1)]*len(weights),
                        constraints=[{'type':'eq','fun':lambda w:sum(w)-1,'jac':lambda w:np.ones(len(w))},
                            LinearConstraint(Q,incumbent-radius,incumbent+radius)],
                        options={'maxiter':12 if growth else 100,'ftol':inner_tol})
                    break
                except (ValueError,RuntimeError) as error:
                    if not growth or radius<=.00025:raise
                    radius*=.5;cached.clear();op.previous=None
                    if hasattr(op,'nlp_previous'):del op.nlp_previous
                    print('REDUCED ADOPTION VPP NUMERICAL STEP',radius,str(error),flush=True)
            trial=np.maximum(result.x,0);trial/=sum(trial)
            if fg(trial)[0]<=initial+2e-10:weights=trial
            value,gradient=fg(weights);d=cached['state'];q=Q@weights;local=float(F@weights)
            restricted=float(gradient@weights-min(gradient))
            if restricted>1e-9 and initial-value<2e-11:
                active=np.flatnonzero(weights>1e-12);leave=int(active[np.argmax(gradient[active])]);enter=int(np.argmin(gradient))
                origin=weights.copy();limit=min(weights[leave],.001/max(float(max(abs(Q[:,enter]-Q[:,leave]))),1e-20))
                def along(step):
                    w=origin.copy();w[leave]-=step;w[enter]+=step
                    value,grad=fg(w);return value,float(grad[enter]-grad[leave]),w
                if leave!=enter and limit>1e-14:
                    end,slope,_=along(limit)
                    step=brentq(lambda a:along(a)[1],0.,limit,xtol=1e-9,maxiter=50) if slope>0 else limit
                    for _ in range(20):
                        proposed,_,trial=along(step)
                        if proposed<value-1e-13:weights=trial;break
                        step*=.5
                    value,gradient=fg(weights);d=cached['state'];q=Q@weights;local=float(F@weights)
            oracle=worker.response(d['signal'])
            gap=float(local-oracle['local']+op.dt*d['signal']@(q-oracle['q']))
            assert gap>=-1e-8
            assert value<=reference+1e-8
            if history:assert value<=history[-1]['objective']+2e-9
            row=dict(iteration=iteration,objective=value,gap=max(0,gap),active_policies=int(sum(weights>1e-12)),
                restricted_gap=float(gradient@weights-min(gradient)),converged=bool(gap<=1e-8))
            print('WEIGHT MASTER',iteration,len(columns),result.nit,result.message,flush=True)
            history.append(row);savecsv(target/'hull_history.csv',history)
            signals=np.column_stack([r['signal'] for r in columns])
            np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,signals=signals,Q=Q,F=F,
                dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            print('REGIONAL VPP HULL',args.pct,row,flush=True)
            if gap<=1e-8:
                if growth:
                    probes=[];improving=[]
                    direction=np.sin(2*np.pi*(op.edges[:-1]+op.dt/2)/24)
                    for sign in [-1,1]:
                        signal=d['signal']+sign*.01*direction
                        response=worker.response(signal)
                        trial=op.solve(response['q'],baseline)
                        change=response['local']+trial['bill']-value
                        probes.append(dict(amplitude=sign*.01,change=float(change),passed=bool(change>=-1e-7)))
                        if change< -1e-7:improving.append(dict(**response,signal=signal.copy()))
                    if improving:
                        columns.extend(improving);weights=np.r_[weights,np.zeros(len(improving))]
                        print('ADOPTION VPP IMPROVING PROBE; CONTINUING',probes,flush=True);continue
                    from check_adoption_gradients import check_gradient
                    derivative=check_gradient(op,q,baseline,d['signal'])
                full=sum(w*r['full'] for w,r in zip(weights,columns))
                trajectory=sum(w*r['trajectory'] for w,r in zip(weights,columns))
                r=dict(q=q,full=full,trajectory=trajectory,local=local,bellman=max(r['bellman'] for r in columns),
                    mass=max(r['mass'] for r in columns),soc=max(r['soc'] for r in columns))
                cert=dict(converged=True,iterations=iteration,signal_residual=float('nan'),fresh_hjb_gap=max(0,gap),
                    kind='Complete-policy VPP stationarity',global_optimality_claim=False,
                    local_cost=local,bill=d['bill'],objective=value,active_policies=int(sum(weights>1e-12)),
                    reference_saved_objective=reference)
                np.savez_compressed(target/'solution.npz',signal=d['signal'],price=d['price'],q=q,full=full,trajectory=trajectory,
                    baseline=baseline,weights=weights,policy_signals=signals,
                    **{k:d[k] for k in ['hydro','thermal','wind','solar','flow','reservoir']})
                (target/'summary.json').write_text(json.dumps(cert,indent=2))
                E,P,_,_=worker.config
                export(folder,'vpp',r,d,op,d['signal'],E,P,cert)
                if growth:
                    import hashlib
                    derivative.update(pv_share=args.solar/100,battery_ownership=args.pct,
                        solution_sha256=hashlib.sha256((target/'solution.npz').read_bytes()).hexdigest())
                    (target/'bill_derivative_check.json').write_text(json.dumps(derivative,indent=2))
                    check=dict(passed=True,pv_share=args.solar/100,battery_ownership=args.pct,
                        first_order_gap=max(0,gap),probe_checks=probes,
                        balance_error=d['balance_error'],stationarity=d['stationarity'],
                        reserve_margin_gw=d['reserve_margin_gw'],entropy=op.entropy,barrier=op.barrier,
                        operator_steps=288,control_steps=1000,reporting_minutes=5,
                        preference_scale=worker_kwargs['exchange_scale'],global_optimality_claim=False)
                    (target/'adoption_certificate.json').write_text(json.dumps(check,indent=2))
                    print('CERTIFIED ADOPTION VPP',args.solar,args.pct,check,flush=True)
                break
            columns.append(dict(**oracle,signal=d['signal'].copy()));weights=np.r_[weights,0.]
            if growth and args.pct>=25 and iteration%4==0 and gap>1e-7:
                # An improving pure household policy can collapse a nearly
                # redundant mixture. The final hull/oracle checks are unchanged.
                from vpp_newton_column import propose
                try:
                    candidate=propose(worker,op,q,d['signal'],baseline,local,iteration,
                        allow_distant=bool(args.pct==10 and folder.is_relative_to(active70)))
                    if candidate is not None:
                        columns.append(candidate);weights=np.r_[weights,0.]
                        if candidate['repriced_objective'] is not None and candidate['repriced_objective']<value-1e-11:
                            weights=np.zeros(len(columns));weights[-1]=1.
                        np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,
                            signals=np.column_stack([c['signal'] for c in columns]),
                            Q=np.column_stack([c['q'] for c in columns]),F=np.array([c['local'] for c in columns]),
                            dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
                        print('ADDED NEWTON COMPLETE POLICY',iteration,'pure replacement',bool(weights[-1]==1.),flush=True)
                except (OSError,RuntimeError,ValueError,np.linalg.LinAlgError) as error:
                    print('RETAINED CERTIFIED HULL INITIALIZATION',str(error),flush=True)
            if growth and iteration==1 and gap>1e-5:
                # A fully feasible, improving first oracle is a better initial
                # policy than walking to it through many small master steps.
                try:
                    first=op.solve(oracle['q'],baseline)
                    first_value=oracle['local']+first['bill']
                    if first_value<value-1e-7:
                        weights=np.zeros(len(columns));weights[-1]=1.
                        np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,
                            signals=np.column_stack([c['signal'] for c in columns]),
                            Q=np.column_stack([c['q'] for c in columns]),F=np.array([c['local'] for c in columns]),
                            dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
                        print('ACCEPTED FEASIBLE VPP INITIALIZATION',first_value,flush=True)
                except (ValueError,RuntimeError) as error:
                    print('KEPT ORIGINAL VPP INITIALIZATION',str(error),flush=True)
        else:raise RuntimeError('Regional VPP policy correction did not meet the original gap tolerance')
    finally:
        if worker:worker.close()

if __name__=='__main__':main()
