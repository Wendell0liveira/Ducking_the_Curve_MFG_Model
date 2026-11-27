"""Test the unchanged household model against the revised nonsmooth operator.

Column generation minimizes the MFG convex potential over population mixtures
of dynamically feasible policies. Master LP duals give prices; a fresh household
HJB is the pricing oracle. Its reduced cost is an equilibrium regret certificate.
No price smoothing, artificial economic penalty, or paper change is introduced.
"""
import argparse,csv,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from dispatch import GridOperator,ROOT

PROJECT=ROOT.parents[1]
JULIA=Path('C:/Users/wende/.julia/juliaup/julia-1.12.6+0.x64.w64.mingw32/bin/julia.exe')


def save_csv(path,records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def paper_hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for root in [PROJECT/'paper',PROJECT/'exports/overleaf']
            for p in root.rglob('*') if p.is_file()}


class HouseholdWorker:
    def __init__(self,folder,fraction,nb,nd,nt):
        self.folder=folder;folder.mkdir(parents=True,exist_ok=False);self.counter=0
        source=PROJECT/'results/simulations/operator_penetration_beta0_20261014/inputs/initial_distributions.csv'
        shutil.copyfile(source,folder/'initial_distributions.csv')
        self.log=(folder/'julia_stderr.log').open('w')
        self.proc=subprocess.Popen([str(JULIA),'--startup-file=no','--threads=2',str(ROOT/'household_test_worker.jl'),
            str(folder),str(fraction),str(nb),str(nd),str(nt)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.wait('READY')
        self.baseline=np.loadtxt(folder/'baseline.csv',delimiter=',')
        self.config=np.loadtxt(folder/'household_config.csv',delimiter=',',ndmin=1)

    def wait(self,expected):
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError(f'Household worker exited; inspect {self.folder}/julia_stderr.log')
            if line.strip()==expected:return

    def response(self,price):
        self.counter+=1;i=self.counter
        np.savetxt(self.folder/f'request_{i}.csv',price,delimiter=',')
        self.proc.stdin.write(f'{i}\n');self.proc.stdin.flush();self.wait(f'RESULT {i}')
        a=np.loadtxt(self.folder/f'response_{i}.csv',delimiter=',')
        checks=np.loadtxt(self.folder/f'checks_{i}.csv',delimiter=',')
        return dict(q=a[:,0],trajectory=a,local_cost=float(checks[0]),bellman_error=float(checks[1]),
            mass_error=float(checks[2]),soc_error=float(checks[3]),elapsed=float(checks[4]),id=i)

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write('STOP\n');self.proc.stdin.flush();self.proc.wait(timeout=30)
        self.log.close()


def master(op,baseline,columns):
    """BRL/household potential, with national GW constraints and exact unit conversion."""
    S=op.cfg['households']/1e6
    Q=np.column_stack([r['q'] for r in columns]);F=np.array([r['local_cost'] for r in columns]);k=len(F)
    background=op.reference_load-S*baseline
    eq=sparse.vstack([sparse.hstack([op.balance,-S*sparse.csr_matrix(Q)]),
        sparse.hstack([sparse.csr_matrix((1,op.nv)),sparse.csr_matrix(np.ones((1,k)))])],format='csr')
    reserve=sparse.lil_matrix((len(op.rhs),k));reserve[op.reserve_rows,:]=op.reserve_fraction*S*Q
    ub=sparse.hstack([op.upper,reserve.tocsr()],format='csr');rhs=op.rhs.copy()
    rhs[op.reserve_rows]=-op.reserve_fraction*background
    cost=np.r_[op.cost/S,F]
    res=linprog(cost,A_ub=ub,b_ub=rhs,A_eq=eq,b_eq=np.r_[background-op.fixed,1.],
        bounds=op.bounds+[(0,1)]*k,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError('Restricted equilibrium LP: '+res.message)
    w=res.x[op.nv:];q=Q@w;local=float(F@w)
    price=S*(res.eqlin.marginals[:24]-op.reserve_fraction*res.ineqlin.marginals[op.reserve_rows])
    # No arbitrary single dispatch dual is selected; these prices jointly support
    # the population mixture and physical generation at the restricted optimum.
    return dict(weights=w,q=q,local_cost=local,price=price,potential=float(res.fun),
        balance_error=float(np.max(abs(eq@res.x-np.r_[background-op.fixed,1.]))),
        inequality_error=float(max(0,np.max(ub@res.x-rhs))),res=res,background=background)


def solve_case(worker,op,folder,seed='baseline',maxiter=80,tolerance=1e-7):
    folder.mkdir(exist_ok=False);baseline=worker.baseline
    initial=op.solve()['price']/1000
    if seed=='flat':initial=np.full(24,.35)
    columns=[worker.response(initial)];history=[];started=time.time();state=None;oracle=None
    for it in range(1,maxiter+1):
        state=master(op,baseline,columns);oracle=worker.response(state['price'])
        gap=state['local_cost']+state['price']@state['q']-oracle['local_cost']-state['price']@oracle['q']
        if gap < -1e-8:raise AssertionError(f'Invalid negative household regret {gap}')
        if history and state['potential']>history[-1]['potential_brl_household']+1e-8:raise AssertionError('Potential increased')
        row=dict(iteration=it,policy_columns=len(columns),regret_brl_household=float(gap),
            potential_brl_household=state['potential'],active_policies=int(np.sum(state['weights']>1e-8)),
            price_min=float(min(state['price'])),price_max=float(max(state['price'])),
            bellman_error=oracle['bellman_error'],mass_error=oracle['mass_error'],soc_error=oracle['soc_error'],
            operator_balance_error_gw=state['balance_error'],operator_inequality_error_gw=state['inequality_error'],
            elapsed_seconds=time.time()-started,converged=bool(gap<=tolerance))
        history.append(row);save_csv(folder/'history.csv',history)
        print(folder.name,it,'gap',f'{gap:.3e}','seconds',round(time.time()-started,1),flush=True)
        if gap<=tolerance:break
        columns.append(oracle)
    trajectory=sum(w*r['trajectory'] for w,r in zip(state['weights'],columns))
    S=op.cfg['households']/1e6
    dispatch=op.solve_household_exchange(state['q'],baseline)
    assert abs(dispatch['objective_million_brl']/S+state['local_cost']-state['potential'])<1e-7
    assert max(abs(trajectory[:,3]-(state['q']-baseline)))<1e-9
    # Price-support verification: the returned master price supports the FULL
    # unconstrained-in-load operator value, not merely its feasible policy hull.
    A=op.balance
    shifted=op.upper.tolil(copy=True)
    for t,index in enumerate(op.reserve_rows):
        shifted[index,:]=shifted[index,:]+op.reserve_fraction*A.getrow(t)
    rhs=op.rhs.copy();rhs[op.reserve_rows]=-op.reserve_fraction*op.fixed
    dualtest=linprog(op.cost/S-A.T@(state['price']/S),A_ub=shifted.tocsr(),b_ub=rhs,
        bounds=op.bounds,method='highs')
    if not dualtest.success:raise RuntimeError(dualtest.message)
    support=dispatch['objective_million_brl']/S-(dualtest.fun+state['price']@(dispatch['load']-op.fixed)/S)
    assert -1e-7<=support<1e-7,support
    E,P,owner,chi=worker.config
    summary=dict(day=op.day,seed=seed,converged=history[-1]['converged'],iterations=len(history),
        regret_brl_household=history[-1]['regret_brl_household'],operator_price_support_gap_brl_household=float(max(0,support)),
        potential_brl_household=state['potential'],price_min_brl_kwh=float(min(state['price'])),price_max_brl_kwh=float(max(state['price'])),
        max_grid_load_change_gw=float(max(abs(dispatch['load']-op.reference_load))),
        objective_change_million_brl=dispatch['objective_million_brl']-op.solve()['objective_million_brl'],
        battery_energy_kwh_household=float(E),battery_power_kw_household=float(P),owner_share=float(owner),exchange_scale=float(chi),
        baseline_energy_kwh_household=float(sum(baseline)),max_soc_kwh_household=float(max(trajectory[:,2])),
        terminal_soc_kwh_household=float(trajectory[-1,2]),
        max_soc_accounting_error=float(max(abs(trajectory[:,2]-trajectory[:,1]-trajectory[:,3]))),
        active_policies=int(sum(state['weights']>1e-8)),elapsed_seconds=time.time()-started,
        best_response_profile_difference_kw=float(max(abs(oracle['q']-state['q']))),
        interpretation='Finite-grid mixed-policy MFG equilibrium if regret and operator support checks pass; hourly wholesale prices, unchanged household costs; not a VPP equilibrium')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))
    save_csv(folder/'trajectory.csv',[dict(hour=t,baseline_kw_household=baseline[t],exchange_kw_household=state['q'][t],
        price_brl_kwh=state['price'][t],grid_requirement_gw=dispatch['load'][t],hydro_gw=dispatch['hydro'][t],
        thermal_gw=dispatch['thermal'][:,t].sum()+dispatch['fixed'][t],soc_start=trajectory[t,1],soc_end=trajectory[t,2],
        storage_power_kw_household=trajectory[t,3],local_cost_rate=trajectory[t,4],throughput_kw_household=trajectory[t,5]) for t in range(24)])
    save_csv(folder/'policy_weights.csv',[dict(worker_response_id=r['id'],weight=float(w)) for w,r in zip(state['weights'],columns)])
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fraction',type=float,default=.25);p.add_argument('--nb',type=int,default=41)
    p.add_argument('--nd',type=int,default=41);p.add_argument('--nt',type=int,default=289)
    p.add_argument('--days',default='2024-09-05');p.add_argument('--segments',type=int,default=40)
    p.add_argument('--seed',choices=['baseline','flat'],default='baseline');p.add_argument('--maxiter',type=int,default=80)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    before=paper_hashes();(out/'paper_before.json').write_text(json.dumps(before,indent=2))
    sources=[ROOT/'dispatch.py',ROOT/'equilibrium_test.py',ROOT/'household_test_worker.jl',ROOT/'data/parameters.json',ROOT/'data/days.json',
        PROJECT/'model_extensions/numerical_audit/adjoint_forward.jl',*list((PROJECT/'src').glob('*.jl'))]
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    (out/'design.json').write_text(json.dumps(dict(fraction=a.fraction,Nb=a.nb,Nd=a.nd,Nt=a.nt,segments=a.segments,seed=a.seed,
        price_units='BRL/kWh wholesale',algorithm='Fully corrective policy-column LP with fresh household HJB and regret certificate',
        tolerance_brl_household=1e-7,source_sha256=hashes),indent=2))
    worker=None
    try:
        worker=HouseholdWorker(out/'households',a.fraction,a.nb,a.nd,a.nt)
        summaries=[]
        for day in a.days.split(','):
            summaries.append(solve_case(worker,GridOperator(day,hydro_segments=a.segments),out/day,seed=a.seed,maxiter=a.maxiter))
        (out/'summary.json').write_text(json.dumps(summaries,indent=2))
        if not all(r['converged'] for r in summaries):raise RuntimeError('At least one equilibrium failed the regret tolerance')
    finally:
        if worker:worker.close()
        unchanged=before==paper_hashes()
        (out/'paper_unchanged.json').write_text(json.dumps(dict(unchanged=unchanged,files_checked=len(before))))
        assert unchanged,'Paper changed during test'


if __name__=='__main__':main()
