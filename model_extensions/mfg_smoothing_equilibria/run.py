"""Coupled paper-resolution MFG comparison; paper and production code unchanged."""
from pathlib import Path
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'.local/python/ons_bess_dependencies')]
from regularized_dispatch import RegularizedOperator,np
from operator_dispatch import Operator
from scipy import sparse
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
SAVED=ROOT/'results/simulations/operator_penetration_beta0_20261014'
OUT=ROOT/'results/simulations/mfg_smoothing_equilibria_20261101'
JULIA=Path('C:/Users/wende/.julia/juliaup/julia-1.12.6+0.x64.w64.mingw32/bin/julia.exe')
TOL=1e-8

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savecsv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paper_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'paper',ROOT/'exports/overleaf']
            if folder.exists() for p in folder.rglob('*') if p.is_file()}
def smooth(scale):
    return RegularizedOperator(OUT/'inputs',generation_width=.125*scale,renewable_width=.125*scale,
        water_width=.002*scale,barrier_floor=1e-6*scale,reservoir_weight=1e-8*scale)

class Worker:
    def __init__(self,folder,fraction,*,jvp=False):
        self.folder=folder;folder.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(OUT/'inputs/initial_distributions.csv',folder/'initial_distributions.csv')
        self.counter=max([int(p.stem.split('_')[1]) for p in folder.glob('request_*.csv')]+[0])
        self.index={}
        for p in folder.glob('request_*.csv'):
            i=int(p.stem.split('_')[1])
            if (folder/f'response_{i}/summary.csv').exists():
                arr=np.loadtxt(p,delimiter=',');self.index[hashlib.sha256(arr.tobytes()).hexdigest()]=i
        self.log=(folder/'worker.log').open('a',encoding='utf-8')
        self.proc=subprocess.Popen([str(JULIA),'--startup-file=no','--threads=4',str(HERE/'household_worker.jl'),
                                    str(folder),str(fraction)]+(['jvp'] if jvp else []),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                    stderr=self.log,text=True,bufsize=1)
        self.wait('READY');self.baseline=np.loadtxt(folder/'baseline.csv',delimiter=',')
        self.config=np.loadtxt(folder/'config.csv',delimiter=',').reshape(-1)
        self.types=list(csv.DictReader((folder/'types.csv').open()))
        for r in self.types:
            for k in ['share','P','E','gamma']:r[k]=float(r[k])
    def wait(self,wanted):
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError(f'Julia worker exited; read {self.folder}/worker.log')
            if line.strip()==wanted:return
            self.log.write(line);self.log.flush()
    def load(self,i):
        folder=self.folder/f'response_{i}'
        a=np.loadtxt(folder/'aggregate.csv',delimiter=',');c=np.loadtxt(folder/'summary.csv',delimiter=',').reshape(-1)
        return dict(id=i,q=a[:,0],a=a,local=float(c[0]),bellman=float(c[1]),mass=float(c[2]),soc=float(c[3]),
                    bellman_weighted=float(c[5]) if len(c)>5 else float(c[1]),
                    bellman_relative=float(c[6]) if len(c)>6 else 0.,
                    seconds=float(c[4]),price=np.loadtxt(self.folder/f'request_{i}.csv',delimiter=','))
    def response(self,price,detail=False,fresh=False):
        price=np.asarray(price,dtype=float);key=hashlib.sha256(price.tobytes()).hexdigest()
        i=self.index.get(key)
        if i is not None and not fresh:
            if not detail or len(list((self.folder/f'response_{i}').glob('*_sample_power.csv')))==3:return self.load(i)
        self.counter+=1;i=self.counter
        np.savetxt(self.folder/f'request_{i}.csv',price,delimiter=',')
        print('HJB',self.folder.parent.name,i,'detail',detail,flush=True)
        self.proc.stdin.write(str(i)+(' DETAIL' if detail else '')+'\n');self.proc.stdin.flush();self.wait(f'RESULT {i}')
        self.index[key]=i;r=self.load(i)
        assert r['bellman_weighted']<1e-9 and r['bellman_relative']<1e-12 and max(r['mass'],r['soc'])<1e-8
        return r
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('STOP\n');self.proc.stdin.flush();self.proc.wait(timeout=30)
        self.log.close()

def restricted_lp(op,columns):
    Q=np.column_stack([r['q'] for r in columns]);F=np.array([r['local'] for r in columns]);k=len(columns);nv=len(op.cost)
    eq=sparse.vstack([sparse.hstack([op.balance,-sparse.csr_matrix(Q)]),
        sparse.hstack([sparse.csr_matrix((1,nv)),sparse.csr_matrix(np.ones((1,k)))])],format='csc')
    ub=sparse.hstack([op.upper,sparse.csr_matrix((len(op.rhs),k))],format='csc')
    c=np.r_[op.cost,F]
    res=linprog(c,A_ub=ub,b_ub=op.rhs,A_eq=eq,b_eq=np.r_[-op.fixed,1.],
        bounds=op.bounds+[(0,1)]*k,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError(res.message)
    w=res.x[nv:];assert min(w)>-1e-10 and abs(sum(w)-1)<1e-9
    return dict(q=Q@w,local=float(F@w),price=res.eqlin.marginals[:op.n]/op.dt,weights=w,potential=float(res.fun))

def solve_lp(worker,op,folder,seed,maxiter=100):
    folder.mkdir(exist_ok=True)
    columns=[seed,worker.response(np.ones(op.n))];history=[]
    for it in range(1,maxiter+1):
        state=restricted_lp(op,columns);p=state['price'];oracle=worker.response(p)
        gap=state['local']-oracle['local']+op.dt@(p*(state['q']-oracle['q']))
        support=op.certificate(state['q'],p)['gap']
        assert gap>-1e-8 and support<1e-7
        h=dict(iteration=it,gap=float(gap),support=float(support),potential=state['potential'],
               active=int(sum(state['weights']>1e-10)),price_min=float(min(p)),price_max=float(max(p)))
        history.append(h);savecsv(folder/'history.csv',history);print('LP',worker.folder.parent.name,h,flush=True)
        if gap<=TOL:
            # Prefer a pure best response if it independently satisfies market clearing.
            pure=op.dispatch(oracle['q'])
            if pure and op.certificate(oracle['q'],p,pure)['gap']<=TOL:
                columns=[oracle];state.update(q=oracle['q'],local=oracle['local'],weights=np.array([1.]),
                                             potential=pure['scaled_cost']+oracle['local']);gap=0.
            return columns,state['weights'],p,dict(regret=float(gap),support=float(op.certificate(state['q'],p)['gap']),
                residual=0.,iterations=it,algorithm='Fully corrective LP policy columns; exact original physical dispatch',converged=True)
        columns.append(oracle)
    raise RuntimeError('Original-LP equilibrium did not pass the regret certificate')

def solve_smooth(worker,op,folder,start,eta,maxiter=160):
    folder.mkdir(exist_ok=True);p=start.copy();xs=[];fs=[];previous=np.inf;history=[]
    for it in range(1,maxiter+1):
        r=worker.response(p);d=op.solve(r['q']);residual=float(max(abs(d['price']-p)))
        h=dict(iteration=it,residual=residual,potential=float(d['smooth_cost']+r['local']),
               water_kkt=d['water_stationarity_error'],price_min=float(min(d['price'])),price_max=float(max(d['price'])))
        history.append(h);savecsv(folder/'history.csv',history);print(folder.name,worker.folder.parent.name,h,flush=True)
        if residual<=1e-6:
            oracle=worker.response(d['price']);gap=r['local']-oracle['local']+op.dt@(d['price']*(r['q']-oracle['q']))
            assert -1e-8<=gap<=TOL
            return [r],np.array([1.]),d['price'],dict(regret=float(gap),support=0.,residual=residual,iterations=it,
                algorithm='Production proximal price iteration with limited-memory Anderson acceleration',converged=True)
        prox=op.proximal_price(r['q'],p,eta);correction=prox['price']-p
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
    raise RuntimeError(f'{folder.name}: did not pass the actual price residual')

def save_case(worker,op,name,columns,weights,price,certificate,pct):
    folder=worker.folder.parent/name;folder.mkdir(exist_ok=True)
    dt=op.dt;active=[(c,float(w)) for c,w in zip(columns,weights) if w>1e-12]
    assert abs(sum(w for c,w in active)-1)<1e-9
    aggregate=sum(w*c['a'] for c,w in active);q=aggregate[:,0]
    # Fresh private optimum at the final settlement price verifies each type.
    oracle=worker.response(price,detail=True)
    typerows=[];sample_arrays={};type_arrays={};regrets=[]
    detailed={c['id']:worker.response(c['price'],detail=True) for c,w in active}
    for typ in worker.types:
        t=typ['type'];a=sum(w*np.loadtxt(worker.folder/f'response_{c["id"]}'/(t+'.csv'),delimiter=',') for c,w in active)
        o=np.loadtxt(worker.folder/f'response_{oracle["id"]}'/(t+'.csv'),delimiter=',')
        bill=float(dt@(price*a[:,0]));local=float(dt@a[:,4]);cost=bill+local
        regret=cost-float(dt@(price*o[:,0]+o[:,4]));regrets.append(regret)
        assert -1e-8<=regret<1e-5
        typerows.append(dict(type=t,share=typ['share'],P=typ['P'],E=typ['E'],gamma=typ['gamma'],bill=bill,
                            local_cost=local,private_cost=cost,private_regret=regret,
                            charged_kwh=float(dt@np.maximum(a[:,3],0)),peak_soc=float(max(a[:,2]))))
        type_arrays[t]=a
        if typ['P']>0:
            paths=[np.loadtxt(worker.folder/f'response_{detailed[c["id"]]["id"]}'/(t+'_sample_power.csv'),delimiter=',') for c,w in active]
            rng=np.random.default_rng(20261101);choice=np.searchsorted(np.cumsum([w for c,w in active]),rng.random(paths[0].shape[0]))
            sample_arrays[t]=np.array([paths[j][i] for i,j in enumerate(choice)])
    if isinstance(op,Operator):
        d=op.dispatch(q);physical=d['cost'];potential=d['scaled_cost']+float(dt@aggregate[:,4]);support=op.certificate(q,price,d)['gap']
        gen=np.column_stack([d['hydro'],d['thermal'].T,d['wind'],d['solar']]);balance=d['balance_error'];water=0.
    else:
        d=op.solve(q);physical=d['physical_cost']/op.scale;potential=d['smooth_cost']+float(dt@aggregate[:,4]);support=0.
        gen=d['x'];balance=d['balance_error'];water=d['water_stationarity_error']
        assert max(abs(price-d['price']))<1e-9
    bill=float(dt@(price*q));local=float(dt@aggregate[:,4])
    assert abs(sum(t['share']*t['bill'] for t in typerows)-bill)<1e-9
    assert abs(sum(t['share']*t['local_cost'] for t in typerows)-local)<1e-9
    assert abs(sum(t['share']*t['private_regret'] for t in typerows)-certificate['regret'])<1e-8
    summary=dict(case=name,penetration=pct,**certificate,population_bill=bill,local_penalty=local,private_cost=bill+local,
                 potential=potential,physical_cost=physical,throughput=float(dt@aggregate[:,5]),
                 peak_soc=float(max(aggregate[:,2])),terminal_soc=float(aggregate[-1,2]),price_min=float(min(price)),
                 price_max=float(max(price)),price_mean=float(dt@price/sum(dt)),price_support_gap=float(support),
                 max_type_regret=float(max(regrets)),bellman_error=oracle['bellman'],mass_error=oracle['mass'],
                 soc_error=float(max(abs(aggregate[:,2]-aggregate[:,1]-dt*aggregate[:,3]))),
                 balance_error=balance,water_kkt=water,active_policies=len(active))
    np.savez_compressed(folder/'equilibrium.npz',hour=op.lp.edges[:-1] if hasattr(op,'lp') else op.edges[:-1],
                        aggregate=aggregate,price=price,generation=gen,baseline=worker.baseline,
                        **{'type_'+k:v for k,v in type_arrays.items()},**{'samples_'+k:v for k,v in sample_arrays.items()})
    savecsv(folder/'types.csv',typerows)
    savecsv(folder/'policies.csv',[dict(response_id=c['id'],weight=w) for c,w in active])
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    print('SAVED',name,pct,'bill',bill,'regret',summary['max_type_regret'],flush=True)
    return summary

def distance_to_lp(folder,name):
    a=np.load(folder/name/'equilibrium.npz');b=np.load(folder/'original_lp/equilibrium.npz')
    price_mae=float(np.mean(abs(a['price']-b['price'])))
    sa=json.loads((folder/name/'summary.json').read_text());sb=json.loads((folder/'original_lp/summary.json').read_text())
    ta=list(csv.DictReader((folder/name/'types.csv').open()));tb={r['type']:r for r in csv.DictReader((folder/'original_lp/types.csv').open())}
    bill_error=100*abs(sa['population_bill']/sb['population_bill']-1)
    type_bill=max(100*abs(float(r['bill'])-float(tb[r['type']]['bill']))/max(1.,abs(float(tb[r['type']]['bill']))) for r in ta)
    power_error=max(100*float(np.sqrt(np.mean((a['type_'+r['type']][:,3]-b['type_'+r['type']][:,3])**2)))/float(r['P']) for r in ta if float(r['P'])>0)
    metric=dict(case=name,price_mae=price_mae,price_max_error=float(max(abs(a['price']-b['price']))),
                population_bill_error_pct=bill_error,max_type_bill_error_pct=type_bill,max_type_mean_power_rms_pct_limit=power_error)
    metric['screen_passed']=bool(price_mae<=.01 and bill_error<=.5 and type_bill<=1. and power_error<=1.)
    return metric

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--penetrations',default='100,25');a=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'inputs').mkdir(exist_ok=True)
    for p in (SAVED/'inputs').iterdir():
        dest=OUT/'inputs'/p.name
        if not dest.exists():shutil.copyfile(p,dest)
        assert sha(dest)==sha(p)
    paper=paper_hashes();beforefile=OUT/'paper_before.json'
    if not beforefile.exists():beforefile.write_text(json.dumps(paper,indent=2))
    else:assert json.loads(beforefile.read_text())==paper
    sources=[Path(__file__),HERE/'household_worker.jl',ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
             ROOT/'model_extensions/penetration_sweep/run_sweep.jl',ROOT/'src/operator_dispatch.py',ROOT/'src/regularized_dispatch.py',
             *list((ROOT/'src').glob('*.jl')),ROOT/'data/raw/pph/pph_2019_powerbi_main_demand_curve.csv',
             ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
    (OUT/'design.json').write_text(json.dumps(dict(date='2026-11-01',household_grid=[141,141,1001],
        scope='Coupled MFG equilibria with original paper calibration; no paper changes',
        practical_screen={'price_mae_brl_kwh':.01,'population_bill_relative_pct':.5,'type_bill_relative_pct_floor_1brl':1.,
                          'type_mean_power_rms_pct_power_limit':1.,'interpretation':'Analyst-selected numerical screen, not a user-approved materiality threshold or theorem'},
        sources={str(p.relative_to(ROOT)):sha(p) for p in sources}),indent=2))
    summaries=[];distances=[]
    try:
        for pct in map(int,a.penetrations.split(',')):
            folder=OUT/f'pvowner{pct}pct';folder.mkdir(exist_ok=True)
            worker=Worker(folder/'households',pct/100)
            try:
                lp=Operator(OUT/'inputs');saved=np.genfromtxt(SAVED/f'pvowner{pct}pct/mfg/trajectory.csv',delimiter=',',names=True)
                seed=worker.response(saved['signal'])
                assert max(abs(seed['q']-saved['Q']))<1e-9
                L=sum(r['share']/r['gamma'] for r in worker.types if r['P']>0);eta=.8/L
                for name,scale in [('current',1.),('original_lp',0.),('one_fifth',.2)]:
                    if (folder/name/'summary.json').exists():s=json.loads((folder/name/'summary.json').read_text())
                    else:
                        if scale==0:cols,w,p,cert=solve_lp(worker,lp,folder/name,seed)
                        else:
                            op=smooth(scale)
                            start=saved['signal'] if scale==1 else np.load(folder/'original_lp/equilibrium.npz')['price']
                            cols,w,p,cert=solve_smooth(worker,op,folder/name,start,eta)
                        s=save_case(worker,lp if scale==0 else op,name,cols,w,p,cert,pct)
                    summaries.append(s)
                metrics=[distance_to_lp(folder,'current'),distance_to_lp(folder,'one_fifth')]
                # The user's request for close LP agreement authorizes a tighter check
                # if one-fifth smoothing does not pass the explicit practical screen.
                if not metrics[-1]['screen_passed']:
                    for name,scale in [('one_fiftieth',.02),('one_twohundredth',.005)]:
                        if (folder/name/'summary.json').exists():s=json.loads((folder/name/'summary.json').read_text())
                        else:
                            op=smooth(scale);start=np.load(folder/'original_lp/equilibrium.npz')['price']
                            cols,w,p,cert=solve_smooth(worker,op,folder/name,start,eta)
                            s=save_case(worker,op,name,cols,w,p,cert,pct)
                        summaries.append(s);metrics.append(distance_to_lp(folder,name))
                        if metrics[-1]['screen_passed']:break
                for r in metrics:r['penetration']=pct
                distances.extend(metrics)
                savecsv(OUT/'equilibrium_summary.csv',summaries);savecsv(OUT/'distance_to_lp.csv',distances)
            finally:worker.close()
    finally:
        unchanged=paper_hashes()==paper
        (OUT/'paper_unchanged.json').write_text(json.dumps(dict(unchanged=unchanged,files_checked=len(paper))))
        assert unchanged,'Paper changed during experiment'
    print('ALL DONE',flush=True)

if __name__=='__main__':main()
