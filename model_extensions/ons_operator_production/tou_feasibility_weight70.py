"""Certify and retain an infeasible prescribed ToU operating schedule."""
from paper_weight70 import *
from reporting import terms,average
from australia_adoption import physical_problem


def certify(folder,r,tariff,op):
    target=folder/'tou';target.mkdir(exist_ok=True)
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    load=op.op.household_load(r['q'],baseline)
    check,arrays=physical_problem(op.op,load)
    if check['feasible']:raise RuntimeError('ToU is physically feasible; the smooth dispatch needs a numerical retry')
    assert check['solver_status']==2
    floor=op.op.fixed+op.op.lower[:op.op.nr]
    for region in range(op.op.nr):
        floor[region]+=op.op.lower[op.op.nr:][op.op.plant_regions==region].sum(axis=0)
    margin=load.sum(axis=0)-floor.sum(axis=0)
    worst=int(np.argmin(margin))
    diagnostic,witness=physical_problem(op.op,load,absorption=True)
    assert diagnostic['feasible']
    check.update(passed=True,operator_feasible=False,household_feasible=True,
        minimum_national_floor_margin_gw=float(margin[worst]),worst_hour=float(op.edges[worst]),
        national_floor_witness=bool(margin[worst]<-1e-7),absorption_diagnostic=diagnostic,
        interpretation='The prescribed household schedule has no regional dispatch; diagnostic absorption is excluded from reported costs.')
    np.savez_compressed(target/'infeasibility_witness.npz',load=load,minimum_generation=floor,
        q=r['q'],baseline=baseline,**witness)
    (target/'infeasibility.json').write_text(json.dumps(check,indent=2))
    E,P,_,_=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    a=r['full'];dt=.024;signal=core.average_saved(tariff,op.edges[:-1],np.arange(1001)*dt)
    savecsv(target/'trajectory.csv',[dict(hour=t*dt,Q=a[t,0],B_start=a[t,1],B_end=a[t,2],
        power=a[t,3],absolute_power=a[t,4],signal=signal[t],local_penalty=a[t,5]) for t in range(1000)])
    wear=float(.003*dt*a[:,4].sum())
    row=dict(method='tou',converged=False,operator_feasible=False,household_feasible=True,
        first_order_gap=float('nan'),signal_residual=float('nan'),capacity_kwh=E,power_kw=P,
        common_cost=float('nan'),physical_cost=float('nan'),throughput_cost=wear,
        throughput_kwh=float(dt*a[:,4].sum()),local_penalty=r['local'],
        private_tariff_objective=float(dt*signal@a[:,0]+r['local']),
        bellman_error=r['bellman'],mass_error=r['mass'],
        entropy=op.entropy,barrier=op.barrier,operator_steps=288,household_steps=1000,Nb=141,Nd=141,reporting_steps=288)
    savecsv(target/'summary.csv',[row])
    print('CERTIFIED INFEASIBLE TOU',check,flush=True)
    return check


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pct',type=int,default=100);args=parser.parse_args()
    folder=case_dir(.1,args.pct)
    worker=folder/'tou_households_billmatched'
    if not worker.exists():worker=folder/'households_production'
    ids=sorted([int(p.name.split('_')[-1].split('.')[0]) for p in worker.glob('request_*.csv.gz')],reverse=True)
    op=GrowthOperator(n=288);op.retain_sensitivity=False
    baseline=np.loadtxt(worker/'baseline.csv',delimiter=',')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    op.op.reference+=op.op.weights[:,None]*op.S*(baseline-ref)
    tariff=tou_tariff(op.edges)
    for i in ids:
        if max(abs(np.loadtxt(worker/f'request_{i}.csv.gz',delimiter=',')-tariff))<1e-12:break
    else:raise RuntimeError('No saved prescribed-tariff response')
    a=np.loadtxt(worker/f'response_{i}.csv.gz',delimiter=',');c=np.loadtxt(worker/f'checks_{i}.csv.gz',delimiter=',')
    r=dict(q=a[:,0],trajectory=a,full=np.loadtxt(worker/f'full_response_{i}.csv.gz',delimiter=','),
        local=float(c[0]),bellman=float(c[1]),mass=float(c[2]),soc=float(c[3]))
    certify(folder,r,tariff,op)


if __name__=='__main__':main()
