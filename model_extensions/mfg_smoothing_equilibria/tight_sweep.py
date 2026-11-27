"""Continuation to 1/100 and 1/200 and certified original-LP MFG across ownership."""
from pathlib import Path
import argparse,csv,json,shutil,sys,traceback
import run as base
np=base.np
ROOT=base.ROOT
PREVIOUS=base.OUT
OUT=ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101'
base.OUT=OUT

def solve_original(worker,op,folder,start,eta,maxiter=200):
    folder.mkdir(exist_ok=True);p=start.copy();xs=[];fs=[];previous=np.inf;history=[]
    for it in range(1,maxiter+1):
        r=worker.response(p);prox=op.prox_price(r['q'],p,eta);correction=prox['price']-p
        residual=float(max(abs(correction)));support=op.certificate(r['q'],p)['gap']
        h=dict(iteration=it,residual=residual,support_gap=support,price_min=float(min(p)),price_max=float(max(p)))
        history.append(h);base.savecsv(folder/'history.csv',history);print('LP PROX',worker.folder.parent.name,h,flush=True)
        if residual<1e-8 and support<1e-8:
            return [r],np.array([1.]),p,dict(regret=0.,support=support,residual=residual,iterations=it,
                algorithm='Original-LP proximal price iteration with Anderson acceleration; independent support certificate',converged=True)
        if residual>2*previous:xs=[];fs=[]
        xs.append(p.copy());fs.append(correction.copy());xs=xs[-15:];fs=fs[-15:]
        step=correction.copy()
        if len(xs)>1:
            DX=np.column_stack([xs[j+1]-xs[j] for j in range(len(xs)-1)])
            DF=np.column_stack([fs[j+1]-fs[j] for j in range(len(fs)-1)])
            ridge=1e-9*max(float(np.sum(DF*DF)),1e-8)
            coeff=np.linalg.solve(DF.T@DF+ridge*np.eye(DF.shape[1]),DF.T@correction)
            step-=(DX+DF)@coeff
        step*=min(1.,.35/max(float(max(abs(step))),np.finfo(float).eps))
        p+=step;previous=residual
    raise RuntimeError('Original LP proximal iteration failed support/residual certificate')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='100,75,50,25,10');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'inputs').exists():shutil.copytree(PREVIOUS/'inputs',OUT/'inputs')
    if not (OUT/'paper_before.json').exists():
        (OUT/'paper_before.json').write_text(json.dumps(base.paper_hashes(),indent=2))
    source=[Path(__file__),Path(base.__file__),base.HERE/'household_worker.jl',ROOT/'src/operator_dispatch.py',ROOT/'src/regularized_dispatch.py']
    (OUT/'design.json').write_text(json.dumps(dict(penetrations=[10,25,50,75,100],scales=[1.,.2,.02,.01,.005,0.],
        scope='Coupled MFG continuation on original manuscript grid; original LP independently certified',
        sources={str(p.relative_to(ROOT)):base.sha(p) for p in source}),indent=2))
    for pct in map(int,args.penetrations.split(',')):
        folder=OUT/f'pvowner{pct}pct';folder.mkdir(exist_ok=True)
        old=PREVIOUS/f'pvowner{pct}pct'
        if (old/'households').exists() and not (folder/'households').exists():
            print('Reusing frozen household responses',pct,flush=True);shutil.copytree(old/'households',folder/'households')
        for case in ['current','original_lp','one_fifth','one_fiftieth']:
            if (old/case/'summary.json').exists() and not (folder/case).exists():shutil.copytree(old/case,folder/case)
        worker=base.Worker(folder/'households',pct/100)
        try:
            lp=base.Operator(OUT/'inputs');saved=np.genfromtxt(base.SAVED/f'pvowner{pct}pct/mfg/trajectory.csv',delimiter=',',names=True)
            start=saved['signal'];seed=worker.response(start)
            assert max(abs(seed['q']-saved['Q']))<1e-9
            eta=.8/sum(r['share']/r['gamma'] for r in worker.types if r['P']>0)
            for name,scale in [('current',1.),('one_fifth',.2),('one_fiftieth',.02),('one_hundredth',.01),('one_twohundredth',.005),('original_lp',0.)]:
                target=folder/name
                if (target/'summary.json').exists():
                    start=np.load(target/'equilibrium.npz')['price'];continue
                try:
                    op=base.smooth(scale) if scale else lp
                    if scale:cols,w,p,cert=base.solve_smooth(worker,op,target,start,eta,maxiter=240)
                    else:cols,w,p,cert=solve_original(worker,lp,target,start,eta)
                    base.save_case(worker,op,name,cols,w,p,cert,pct);start=p
                except Exception as e:
                    target.mkdir(exist_ok=True);(target/'failure.json').write_text(json.dumps({'error':str(e),'traceback':traceback.format_exc()},indent=2))
                    print('FAILED',pct,name,traceback.format_exc(),flush=True)
            if (folder/'original_lp/summary.json').exists():
                metrics=[]
                for name in ['current','one_fifth','one_fiftieth','one_hundredth','one_twohundredth']:
                    if (folder/name/'summary.json').exists():
                        r=base.distance_to_lp(folder,name);r['penetration']=pct;metrics.append(r)
                base.savecsv(folder/'distance_to_lp.csv',metrics)
            print('FINISHED OWNERSHIP',pct,flush=True)
        finally:worker.close()
    summaries=[json.loads(p.read_text()) for p in OUT.glob('pvowner*pct/*/summary.json')]
    if summaries:base.savecsv(OUT/'equilibrium_summary.csv',summaries)
    print('SWEEP FINISHED',flush=True)

if __name__=='__main__':main()
