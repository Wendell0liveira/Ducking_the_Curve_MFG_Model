"""New regional-operator simulation campaign with fresh household certificates."""
import os

from smooth_dispatch import *
import subprocess,csv,shutil,argparse
import gzip
from settings import *
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/simulations'/EXPERIMENT
OLD=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
JULIA = os.environ.get('JULIA', 'julia')

def savecsv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Worker:
    def __init__(self,folder,fraction,edges,nb=141,nd=141,nt=1001,
                 pv_share=None,initial_distribution=None,exchange_scale=None,save_type_results=True,
                 exchange_power_cap_kw=None,exchange_reference_power_kw=None):
        if exchange_power_cap_kw is not None and exchange_reference_power_kw is not None:
            raise ValueError('Use either capped or common exchange normalization')
        for value in (exchange_power_cap_kw,exchange_reference_power_kw):
            if value is not None and (not np.isfinite(value) or value<=0):
                raise ValueError('Exchange normalization power must be finite and positive')
        self.folder=folder;folder.mkdir(parents=True,exist_ok=True)
        self.counter=max([int(p.name.split('_')[-1].split('.')[0]) for p in folder.glob('request_*.csv*')]+[0])
        shutil.copyfile(initial_distribution or OLD/'inputs/initial_distributions.csv',folder/'initial_distributions.csv')
        np.savetxt(folder/'operator_edges.csv',edges,delimiter=',')
        self.log=(folder/'julia_stderr.log').open('w')
        import os
        threads=os.environ.get('MFG_HOUSEHOLD_THREADS','2')
        args=[JULIA,'--startup-file=no','--project='+str(ROOT),'--threads='+threads,str(HERE/'household_worker.jl'),
            str(folder),str(fraction),str(nb),str(nd),str(nt)]
        if pv_share is not None:
            assert exchange_scale is not None
            args += [str(pv_share),str(exchange_scale)]
        if not save_type_results:
            assert pv_share is not None
            args.append("skip_type_results")
        env=os.environ.copy()
        env["JULIA_LOAD_PATH"]=os.pathsep.join(("@", "@stdlib"))
        for name,value in (("MFG_EXCHANGE_POWER_CAP_KW",exchange_power_cap_kw),
                           ("MFG_EXCHANGE_REFERENCE_POWER_KW",exchange_reference_power_kw)):
            if value is None:
                env.pop(name,None)
            else:
                env[name]=str(value)
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
                                   text=True,bufsize=1,env=env)
        try:
            self.wait('READY')
            self.baseline=np.loadtxt(folder/'baseline.csv',delimiter=',')
            self.config=np.loadtxt(folder/'household_config.csv',delimiter=',')
        except BaseException:
            self.close()
            raise
    def wait(self,expected):
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError('Household worker exited: '+str(self.folder/'julia_stderr.log'))
            if line.strip()==expected:return
    def response(self,price,central=False,report=False,hold=False):
        self.counter+=1;i=self.counter
        np.savetxt(self.folder/f'request_{i}.csv',price,delimiter=',')
        self.proc.stdin.write(('BESS ' if central else 'REPORT ' if report else 'HOLD ' if hold else '')+str(i)+'\n');self.proc.stdin.flush();self.wait(f'RESULT {i}')
        a=np.loadtxt(self.folder/f'response_{i}.csv',delimiter=',');c=np.loadtxt(self.folder/f'checks_{i}.csv',delimiter=',')
        result=dict(q=a[:,0],trajectory=a,full=np.loadtxt(self.folder/f'full_response_{i}.csv',delimiter=','),
            local=float(c[0]),bellman=float(c[1]),mass=float(c[2]),soc=float(c[3]),seconds=float(c[4]),id=i)
        # Per-type exports are reproducible scratch; complete response columns,
        # prices and checks are retained losslessly for restart and replay.
        for path in self.folder.glob(f'type_{i}_*.csv'):
            if path.resolve().is_relative_to(self.folder.resolve()):
                path.unlink()
        for name in ['request','response','full_response','checks']:
            path=self.folder/f'{name}_{i}.csv';packed=path.with_suffix('.csv.gz');raw=path.read_bytes()
            with gzip.open(packed,'wb',compresslevel=5) as f:f.write(raw)
            with gzip.open(packed,'rb') as f:assert f.read()==raw
            try:
                path.unlink()
            except PermissionError:
                # A temporary Windows file lock may hold the redundant copy.
                # The checked archive and unique response ID are already saved.
                pass
        return result
    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('STOP\n');self.proc.stdin.flush();self.proc.wait(timeout=30)
            except (OSError,subprocess.TimeoutExpired):
                self.proc.terminate()
                try:self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:self.proc.kill()
        self.log.close()
    def release_policy(self):
        self.proc.stdin.write("RELEASE\n")
        self.proc.stdin.flush()
        self.wait("RELEASED")

def equilibrium(worker,op,method,folder,maxiter=100,initial_signal=None,relaxation=1.):
    folder.mkdir(parents=True,exist_ok=True)
    central=method=='bess';vpp=method=='vpp'
    if initial_signal is None:
        initial=getattr(op,'initial_dispatch',None)
        if initial is None:initial=op.solve(worker.baseline,worker.baseline);op.initial_dispatch=initial
        signal=(initial['signal'] if vpp else initial['price']).copy()
    else:signal=np.asarray(initial_signal).copy()
    xs=[];fs=[];history=[];previous=np.inf
    for it in range(maxiter):
        r=worker.response(signal,central)
        d=op.solve(r['q'],worker.baseline)
        target=d['signal'] if vpp else d['price'];f=target-signal
        residual=float(max(abs(f)))
        row=dict(iteration=it+1,response_id=r['id'],residual=residual,bill=d['bill'],objective=d['bill']+r['local'],
            balance=d['balance_error'],operator_stationarity=d['stationarity'],bellman=r['bellman'],mass=r['mass'],soc=r['soc'])
        history.append(row);savecsv(folder/'history.csv',history)
        print('EQUILIBRIUM',folder.parent.name,method,it+1,residual,flush=True)
        if residual<(1e-2 if vpp else 1e-6):
            fresh=worker.response(target,central)
            gap=r['local']-fresh['local']+op.dt*target@(r['q']-fresh['q'])
            assert gap>=-1e-8
            if gap<1e-8:
                summary=dict(converged=True,iterations=it+1,signal_residual=residual,fresh_hjb_gap=float(max(0,gap)),
                    global_optimality_claim=False if vpp else None,kind='VPP first-order stationarity' if vpp else 'convex potential equilibrium',
                    local_cost=r['local'],bill=d['bill'],objective=d['bill']+r['local'],worker_response_id=r['id'])
                np.savez_compressed(folder/'solution.npz',signal=signal,price=d['price'],q=r['q'],trajectory=r['trajectory'],
                    full=r['full'],baseline=worker.baseline,**{k:d[k] for k in ['hydro','thermal','wind','solar','flow','reservoir']})
                (folder/'summary.json').write_text(json.dumps(summary,indent=2));return r,d,summary
        if residual>2*previous:xs=[];fs=[]
        xs.append(signal.copy());fs.append(f.copy());xs=xs[-8:];fs=fs[-8:]
        step=relaxation*f.copy()
        if len(xs)>1:
            DX=np.column_stack([xs[j+1]-xs[j] for j in range(len(xs)-1)])
            DF=np.column_stack([fs[j+1]-fs[j] for j in range(len(fs)-1)])
            ridge=1e-10*max(float(np.sum(DF*DF)),1e-8)
            coef=np.linalg.solve(DF.T@DF+ridge*np.eye(DF.shape[1]),DF.T@f)
            step-=(DX+relaxation*DF)@coef
        step*=min(1.,.15/max(float(max(abs(step))),1e-20))
        signal+=step;previous=residual
    raise RuntimeError('Fresh-response convergence certificate not reached: '+str(folder))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--n',type=int,default=288);parser.add_argument('--pct',type=int,default=25)
    parser.add_argument('--method',default='mfg');parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    out=OUT/f'pvowner{args.pct}pct';out.mkdir(parents=True,exist_ok=True)
    op=SmoothOperator(n=args.n);worker=None
    try:
        worker=Worker(out/'households',args.pct/100,op.edges,nb=41 if args.pilot else 141,nd=41 if args.pilot else 141,nt=1001)
        print('HOUSEHOLD WORKER READY',worker.config,flush=True)
        equilibrium(worker,op,args.method,out/(args.method+('_pilot' if args.pilot else '')))
    finally:
        if worker:worker.close()
if __name__=='__main__':main()
