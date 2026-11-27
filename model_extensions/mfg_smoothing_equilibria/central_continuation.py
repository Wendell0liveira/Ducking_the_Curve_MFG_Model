"""Same central Bellman/adjoint model, warm continuation with an in-process operator."""
import argparse,csv,hashlib,json,subprocess
import run as base
np=base.np
ROOT=base.ROOT
from regularized_dispatch import RegularizedOperator

class CentralWorker(base.Worker):
    def __init__(self,folder,baseline,E,P):
        folder.mkdir(parents=True,exist_ok=True);self.folder=folder;self.baseline=baseline
        np.savetxt(folder/'baseline.csv',baseline,delimiter=',');np.savetxt(folder/'config.csv',[E,P],delimiter=',')
        self.counter=max([int(p.stem.split('_')[1]) for p in folder.glob('request_*.csv')]+[0]);self.index={}
        for p in folder.glob('request_*.csv'):
            i=int(p.stem.split('_')[1])
            if (folder/f'response_{i}/summary.csv').exists():self.index[hashlib.sha256(np.loadtxt(p,delimiter=',').tobytes()).hexdigest()]=i
        self.log=(folder/'worker.log').open('a')
        self.proc=subprocess.Popen([str(base.JULIA),'--startup-file=no','--threads=2',str(base.HERE/'central_worker.jl'),str(folder)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.wait('READY')

def solve(worker,op,p,eta,folder,maxiter=250):
    folder.mkdir(exist_ok=True);xs=[];fs=[];history=[];previous=np.inf
    for it in range(1,maxiter+1):
        r=worker.response(p);prox=op.proximal_price(r['q'],p,eta);f=prox['price']-p
        merit=float(max(abs(f)))
        try:d=op.solve(r['q']);residual=float(max(abs(d['price']-p)))
        except ValueError:d=None;residual=np.inf
        row=dict(iteration=it,unrelaxed_price_residual_brl_kwh=residual,proximal_residual=merit)
        history.append(row);base.savecsv(folder/'history.csv',history);print(folder.name,row,flush=True)
        if residual<1e-6:
            oracle=worker.response(d['price']);gap=r['local']-oracle['local']+op.dt@(d['price']*(r['q']-oracle['q']))
            assert -1e-8<gap<1e-8
            np.savez_compressed(folder/'equilibrium.npz',aggregate=r['a'],signal=p,price=d['price'])
            (folder/'summary.json').write_text(json.dumps(dict(residual=residual,regret=gap,iterations=it)))
            return r,p,d,history
        if merit>2*previous:xs=[];fs=[]
        xs.append(p.copy());fs.append(f.copy());xs=xs[-20:];fs=fs[-20:];step=f.copy()
        if len(xs)>1:
            DX=np.column_stack([xs[j+1]-xs[j] for j in range(len(xs)-1)])
            DF=np.column_stack([fs[j+1]-fs[j] for j in range(len(fs)-1)])
            ridge=1e-12*max(float(np.sum(DF*DF)),1e-12)
            coeff=np.linalg.solve(DF.T@DF+ridge*np.eye(DF.shape[1]),DF.T@f);step-=(DX+DF)@coeff
        step*=min(1.,.1/max(float(max(abs(step))),np.finfo(float).eps));p=p+step;previous=merit
    raise RuntimeError(f'Unconverged central continuation: {folder}')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--penetrations',default='100');a=ap.parse_args()
    out=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
    for pct in map(int,a.penetrations.split(',')):
        folder=out/f'pvowner{pct}pct';old=base.SAVED/f'pvowner{pct}pct'
        original=np.genfromtxt(old/'bess/trajectory.csv',delimiter=',',names=True)
        baseline=np.genfromtxt(old/'baseline/trajectory.csv',delimiter=',',names=True)['Q']
        E=.4514143095272578*pct/100;P=E/2
        worker=CentralWorker(folder/'central_households_precise',baseline,E,P);p=original['signal'].copy()
        try:
            for denominator in [5,20,50,100,200]:
                target=folder/f'central_scale_{denominator}'
                op=RegularizedOperator(out/'inputs',generation_width=.125/denominator,renewable_width=.125/denominator,
                    barrier_floor=1e-6/denominator,water_width=.002/denominator,reservoir_weight=1e-8/denominator)
                if (target/'summary.json').exists():
                    saved=np.load(target/'equilibrium.npz');p=saved['signal'];r=worker.response(p);d=op.solve(r['q']);h=list(csv.DictReader((target/'history.csv').open()))
                else:r,p,d,h=solve(worker,op,p,.8*.16/P**2,target)
            target=folder/'bess';target.mkdir(exist_ok=True);agg=r['a'];gen=d['x'];dt=op.dt
            keys=['hour','Q','B_start','B_end','power','absolute_power','market_price','signal','local_penalty','hydro','thermal','wind','solar','curtailment']
            matrix=np.column_stack([op.lp.edges[:-1],agg[:,0],agg[:,1:4],agg[:,5],d['price'],p,agg[:,4],gen[:,0],
                op.lp.fixed+gen[:,1:4].sum(axis=1),gen[:,4],gen[:,5],op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5]])
            np.savetxt(target/'trajectory.csv',matrix,delimiter=',',header=','.join(keys),comments='',fmt='%.17g')
            row=next(csv.DictReader((old/'bess/summary.csv').open()));physical=d['physical_cost']/op.scale;throughput=float(dt@agg[:,5]);local=float(dt@agg[:,4])
            row.update(converged='true',signal_residual=max(abs(d['price']-p)),physical_cost=physical,thermal_cost=d['immediate_cost']/op.scale,
                water_cost=d['physical_water_cost']/op.scale,throughput_cost=.003*throughput,common_cost=physical+.003*throughput,
                throughput_kwh=throughput,local_penalty=local,collective_bill_objective=local+d['bill'],potential=local+d['smooth_cost'],
                peak_soc=float(max(agg[:,2])),terminal_soc=float(agg[-1,2]),soc_error=r['soc'],balance_error=d['balance_error'],water_kkt=d['water_stationarity_error'],
                hydro_kwh=float(dt@gen[:,0]),thermal_kwh=float(dt@(op.lp.fixed+gen[:,1:4].sum(axis=1))),renewable_kwh=float(dt@(gen[:,4]+gen[:,5])),
                curtailment_kwh=float(dt@(op.lp.wind+op.lp.solar-gen[:,4]-gen[:,5])),bellman_error=r['bellman'],mass_error=r['mass'])
            base.savecsv(target/'summary.csv',[row]);base.savecsv(folder/'bess_history.csv',h)
            print('CENTRAL COMPLETED',pct,flush=True)
        finally:worker.close()
if __name__=='__main__':main()
