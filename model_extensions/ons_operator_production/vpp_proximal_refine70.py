"""Successive convex policy models for the unchanged 0.70 VPP objective.

The positive bill curvature is used only in a numerical subproblem. Every
accepted step is repriced with the original operator and local costs; the
original unrestricted household oracle is the stopping certificate.
"""
from paper_weight70 import *
from vpp_bill_master import BillOperator,quadratic_master
from mfg_newton import jvp,LinearOperator,gmres,lu_factor,lu_solve
from scipy.optimize import brentq
import datetime


def policy_model(worker,M,q0,phi0,L,tolerance=2e-7):
    p=phi0.copy();factor=lu_factor(np.eye(len(p))+L*M)
    pre=lambda v:lu_solve(factor,v)
    r=worker.response(p,hold=True)
    for it in range(1,17):
        residual=phi0+M@(r['q']-q0)-p
        merit=float(max(abs(residual)))
        print('CONVEX POLICY MODEL',it,merit,flush=True)
        if merit<tolerance:return dict(**r,signal=p.copy()),merit
        matrix=LinearOperator((len(p),len(p)),matvec=lambda v:pre(v)-M@jvp(worker,r,pre(v)),dtype=float)
        forcing=min(1e-4,max(1e-10,.001*merit/max(float(np.linalg.norm(residual)),1e-12)))
        y,info=gmres(matrix,residual,rtol=forcing,atol=1e-11,restart=24,maxiter=3)
        dp=pre(y)
        error=float(max(abs(dp-M@jvp(worker,r,dp)-residual)))
        assert np.all(np.isfinite(dp)) and error<.02*merit,(info,error,merit)
        alpha=1.;moved=False
        for attempt in range(12):
            trialp=p+alpha*dp;trial=worker.response(trialp,hold=True)
            trial_merit=float(max(abs(phi0+M@(trial['q']-q0)-trialp)))
            if trial_merit<merit*(1-1e-3*alpha) or trial_merit<tolerance:
                p=trialp;r=trial;moved=True;break
            alpha*=.5
        if not moved:break
    return dict(**r,signal=p.copy()),merit


def correct_weights(op,Q,F,weights,baseline):
    cached={}
    def fg(w):
        if 'w' in cached and np.array_equal(cached['w'],w):return cached['value'],cached['gradient']
        total=float(sum(w));normalized=w/total
        d=op.solve(Q@normalized,baseline)
        gradient=(F-F[0])+op.dt*(Q-Q[:,[0]]).T@d['signal']
        gradient=(gradient-gradient@normalized)/total
        value=float(F@normalized+d['bill'])
        cached.update(w=w.copy(),value=value,gradient=gradient)
        return value,gradient
    value=fg(weights)[0]
    result=quadratic_master(op,Q,fg,weights,Q@weights,.05)
    trial=np.maximum(result.x,0);trial/=sum(trial)
    if fg(trial)[0]<=value+2e-10:return trial
    return weights


def main(*, folder=None, study=None, operator_factory=None, ownership=10, share=.1,
         certified_finalize=None, iterations=None, exchange_scale=None):
    parser=argparse.ArgumentParser();parser.add_argument('--iterations',type=int,default=40)
    count=parser.parse_args().iterations if iterations is None else iterations
    folder=folder or case_dir(share,ownership)
    target=folder/'vpp'
    archive=(target/'proximal_audit' if study is not None else STUDY/'vpp_case_fix_20261115')
    archive.mkdir(parents=True,exist_ok=True)
    if not (archive/'before_case.zip').exists():
        with zipfile.ZipFile(archive/'before_case.zip','w',zipfile.ZIP_DEFLATED) as z:
            for path in target.rglob('*'):
                if path.is_file() and not path.is_relative_to(archive):z.write(path,path.relative_to(folder))
            if (folder/'weight70_complete.json').exists():z.write(folder/'weight70_complete.json','weight70_complete.json')
        with zipfile.ZipFile(archive/'before_paper.zip','w',zipfile.ZIP_DEFLATED) as z:
            for path in (ROOT/'paper').rglob('*'):
                if path.is_file():z.write(path,path.relative_to(ROOT))
            z.write(ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf','output/pdf/ducking_the_curve_regional_operator.pdf')
    target.mkdir(exist_ok=True)
    if (target/'hull_checkpoint.npz').exists():
        with np.load(target/'hull_checkpoint.npz') as cp:
            Q=cp['Q'].copy();F=cp['F'].copy();signals=cp['signals'].copy();weights=cp['weights'].copy()
            previous=dict(v=cp['dispatch_v'].copy(),b=cp['dispatch_b'].copy())
    else:
        with np.load(folder/'mfg/solution.npz') as initial:
            Q=initial['q'].copy()[:,None];signals=initial['signal'].copy()[:,None]
        full=loadcsv(folder/'mfg/trajectory.csv');F=np.array([float(.024*sum(full['local_penalty']))]);weights=np.ones(1)
        with np.load(folder/'mfg/dispatch_warm.npz') as point:previous=dict(v=point['v'].copy(),b=point['b'].copy())
    history=(list(csv.DictReader((target/'hull_history.csv').open())) if (target/'hull_history.csv').exists() else [])
    history=[{k:(v=='True' if k=='converged' else float(v)) for k,v in row.items()} for row in history]
    op=(operator_factory or BillOperator)(n=288);op.retain_sensitivity=False
    op.centrality_tolerance=1e-6;op.balance_tolerance=1e-13
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    op.op.reference+=op.op.weights[:,None]*op.S*(baseline-reference)
    op.previous=previous
    scale=gamma_config(share,ownership) if exchange_scale is None else exchange_scale
    worker=Worker(folder/'vpp_polish_households',ownership/100,op.edges,pv_share=share,
        initial_distribution=folder.parent/'initial_distributions.csv',exchange_scale=scale)
    assert max(abs(worker.baseline-baseline))<1e-11
    assert abs(worker.config[3]-scale)<1e-12
    worker.counter=max([int(p.name.split('_')[-1].split('.')[0]) for p in worker.folder.glob('request_*.csv*')]+[0])
    owner,exchange=worker.config[2:]
    L=float(owner*(np.array([.3481,.3866,.2653])@np.array([2.9946,5.2089,11.9278])**2)/exchange)
    try:
        for outer in range(1,count+1):
            q=Q@weights;local=float(F@weights);d=op.solve(q,baseline)
            value=local+d['bill'];phi=d['signal'].copy()
            oracle=worker.response(phi)
            gap=float(local-oracle['local']+op.dt*phi@(q-oracle['q']))
            print('ORIGINAL VPP OBJECTIVE',outer,value,'FRESH GAP',gap,flush=True)
            if not history:
                history.append(dict(iteration=0,objective=float(value),gap=max(0,gap),active_policies=1,restricted_gap=max(0,gap),converged=bool(gap<=1e-8)))
                savecsv(target/'hull_history.csv',history)
                np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,signals=signals,Q=Q,F=F,dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            if gap<=1e-8:
                print('ORIGINAL TARGET REACHED',flush=True);break
            H=op.bill_hessian(np.eye(op.n),q)/op.dt;H=(H+H.T)/2
            eig,basis=np.linalg.eigh(H)
            M=(basis*np.maximum(eig,0))@basis.T
            proposal,inner_residual=policy_model(worker,M,q,phi,L)
            direction=proposal['q']-q;delta_local=proposal['local']-local
            slope=float(delta_local+op.dt*phi@direction)
            if slope>=-1e-11:
                proposal=dict(**oracle,signal=phi.copy())
                direction=proposal['q']-q;delta_local=proposal['local']-local;slope=-gap
            warm={k:v.copy() for k,v in op.previous.items()}
            cache={0.:(float(value),float(slope),d,warm)}
            def along(a):
                a=float(a)
                if a not in cache:
                    closest=min(cache,key=lambda x:abs(x-a))
                    op.previous={k:v.copy() for k,v in cache[closest][3].items()}
                    dd=op.solve(q+a*direction,baseline)
                    cache[a]=(float(local+a*delta_local+dd['bill']),
                        float(delta_local+op.dt*dd['signal']@direction),dd,
                        {k:v.copy() for k,v in op.previous.items()})
                return cache[a][:3]
            alpha=1.
            try:
                end=along(alpha)
                if end[1]>0:
                    alpha=brentq(lambda a:along(a)[1],0.,1.,xtol=1e-9,rtol=1e-10,maxiter=40)
            except (RuntimeError,ValueError):
                op.previous={k:v.copy() for k,v in warm.items()};alpha=.5
            for attempt in range(24):
                try:trial_value,_,trial=along(alpha)
                except (RuntimeError,ValueError):
                    op.previous={k:v.copy() for k,v in warm.items()};alpha*=.5;continue
                if trial_value<=value+1e-4*alpha*slope+2e-12:break
                alpha*=.5
            else:raise RuntimeError('Original-objective line search failed')
            assert trial_value<=value+2e-10
            Q=np.column_stack([Q,proposal['q']]);F=np.r_[F,proposal['local']]
            signals=np.column_stack([signals,proposal['signal']]);weights=np.r_[(1-alpha)*weights,alpha]
            weights/=sum(weights)
            op.previous={k:v.copy() for k,v in cache[float(alpha)][3].items()}
            start_weights=weights.copy()
            try:weights=correct_weights(op,Q,F,weights,baseline)
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as error:
                print('RETAINED ORIGINAL-OBJECTIVE LINE STEP',str(error),flush=True)
                weights=start_weights
            q=Q@weights;local=float(F@weights);d=op.solve(q,baseline)
            fresh=worker.response(d['signal'])
            gap=float(local-fresh['local']+op.dt*d['signal']@(q-fresh['q']))
            row=dict(iteration=len(history)+1,objective=float(local+d['bill']),gap=max(0,gap),
                active_policies=int(sum(weights>1e-12)),
                restricted_gap=float(max(0,local+op.dt*d['signal']@q-min(F+op.dt*(Q.T@d['signal'])))),
                converged=bool(gap<=1e-8))
            history.append(row);savecsv(target/'hull_history.csv',history)
            # Keep the fresh oracle available to the ordinary final hull checks.
            Q=np.column_stack([Q,fresh['q']]);F=np.r_[F,fresh['local']]
            signals=np.column_stack([signals,d['signal']]);weights=np.r_[weights,0.]
            np.savez_compressed(target/'hull_checkpoint.npz',weights=weights,signals=signals,Q=Q,F=F,
                dispatch_v=op.previous['v'],dispatch_b=op.previous['b'])
            savecsv(archive/'proximal_history.csv',history)
            print('ACCEPTED ORIGINAL-OBJECTIVE STEP',outer,alpha,inner_residual,row,flush=True)
            if gap<=1e-8:break
        else:raise RuntimeError('Additional proximal refinements required; checkpoint retained')
    finally:worker.close()
    if certified_finalize is None:
        subprocess.run([sys.executable,'-u',str(HERE/'vpp_hull.py'),'--solar',str(100*share),'--pct',str(ownership),
                        '--case-dir',str(folder)],cwd=ROOT,check=True)
    else:
        certified_finalize()
    certificate=json.loads((target/'adoption_certificate.json').read_text())
    assert certificate['passed'] and certificate['first_order_gap']<1e-8
    assert all(probe['passed'] for probe in certificate['probe_checks'])
    status=json.loads((target/'summary.json').read_text())
    status.update(target=1e-8,weight_factor=FACTOR,status='converged',
        excluded_from_published_comparisons=False,physical_dispatch_checked=True,
        algorithm='Successive convex policy models with original-objective repricing and unrestricted final certification',
        updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (target/'optimization_status.json').write_text(json.dumps(status,indent=2))


if __name__=='__main__':main()
