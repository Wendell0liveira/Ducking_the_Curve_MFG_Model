"""PV-adoption sensitivity with fixed population demand and operator background.

Run --solar 5, 10 or 15. Each resumable run retains the production grids,
regularization and household preferences at the reference PV adoption share.
"""
from campaign import *
from run_all import export
from reporting import terms,average

GROWTH=ROOT/'results/simulations/pv_growth_entropy0125_20261104'
REFERENCE_SHARE=.0362836702330571
MIX=np.array([.3481,.3866,.2653])

class GrowthOperator(SmoothOperator):
    """Recenter large load changes before solving the unchanged final model."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.centrality_tolerance=1e-4

    def solve(self,q,baseline,sensitivity=True):
        b=self.rhs(q,baseline)
        # A saved point at this PV share can avoid an unnecessary strict-LP
        # reconstruction before the base solver searches its warm cache.
        self.load_warm_point(b)
        if self.previous is not None and max(abs(self.previous['b']-b))>.04:
            E=sparse.hstack([self.B,sparse.csr_matrix((self.ne,1))],format='csr')
            U=sparse.vstack([sparse.hstack([self.Un,np.ones((self.ns,1))]),
                sparse.hstack([-sparse.eye(self.nv),np.ones((self.nv,1))]),
                sparse.hstack([sparse.eye(self.nv),np.ones((self.nv,1))])],format='csr')
            res=linprog(np.r_[np.zeros(self.nv),-1.],A_eq=E,b_eq=b[:self.ne],A_ub=U,
                b_ub=np.r_[b[self.ne:],np.zeros(self.nv),np.ones(self.nv)],
                bounds=[(0,1)]*self.nv+[(0,.2)],method='highs-ipm')
            if not res.success or res.x[-1]<1e-10:raise ValueError('No strict feasible growth dispatch: '+res.message)
            z=res.x[:-1];v=np.r_[z,b[self.ne:]-self.Un@z]
            self.previous=dict(v=v,b=b.copy());target=self.barrier
            print('FEASIBLE GROWTH INITIALIZATION',float(res.x[-1]),flush=True)
            try:
                for barrier in [1e-3,1e-5,1e-7]:
                    self.barrier=barrier
                    super().solve(q,baseline,sensitivity=False)
            except RuntimeError:
                # A feasible LP point can be a poor primal-only homotopy
                # start at a large tariff jump. Solve the same final smooth
                # problem with the native primal-dual initializer instead.
                if hasattr(self,'nlp_previous'):del self.nlp_previous
                self.native_iteration_limit=1500
                self.newton_iteration_limit=500
                point=v
                for barrier in [1e-3,1e-5,1e-7,target]:
                    self.barrier=barrier
                    point=self.ipopt_initialization(point,b)
                    self.previous=dict(v=point,b=b.copy())
                    super().solve(q,baseline,sensitivity=False)
                    point=self.previous['v'].copy()
            finally:self.barrier=target
        return super().solve(q,baseline,sensitivity=sensitivity)

def initial_law(share,dest):
    original=np.loadtxt(OLD/'inputs/initial_distributions.csv',delimiter=',',skiprows=1)
    reference=np.r_[1-REFERENCE_SHARE,REFERENCE_SHARE*MIX]
    target=np.r_[1-share,share*MIX]
    joint=original[:,1:]*reference
    marginal=joint.sum(axis=1)
    # Iterative proportional fitting retains the demand/type odds ratios,
    # while enforcing both the population demand law and new type shares.
    for iteration in range(10000):
        joint*=target/joint.sum(axis=0)
        joint*= (marginal/joint.sum(axis=1))[:,None]
        if max(abs(joint.sum(axis=0)-target))<1e-14:break
    else:raise RuntimeError('Initial-law balancing failed')
    conditional=joint/target
    error=max(abs(conditional@target-marginal))
    assert error<1e-13 and max(abs(conditional.sum(axis=0)-1))<1e-11
    np.savetxt(dest,np.c_[original[:,0],conditional],delimiter=',',
        header='demand_kw,no_solar,small_pv,medium_pv,large_pv',comments='')
    return dict(pv_share=share,type_shares=target.tolist(),
        maximum_population_mass_error=float(error),balancing_iterations=iteration+1,
        conditional_initial_demand_kw=(original[:,0]@conditional).tolist())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--solar',type=int,required=True,choices=[5,10,15])
    args=parser.parse_args();share=args.solar/100
    out=GROWTH/f'pv{args.solar}pct';out.mkdir(parents=True,exist_ok=True)
    law=out/'initial_distributions.csv';metadata=initial_law(share,law)
    metadata.update(configuration(),reference_pv_share=REFERENCE_SHARE,
        preference_scale='0.16 / (reference_pv_share * battery_fraction)',
        operator_reference='Original ONS reference plus change from fixed reference household baseline',
        initialization='Strict feasible LP point and temporary barrier continuation for large changes; unchanged final operator coefficients',
        initial_law='Proportional fitting of reference joint demand/type law, fixing demand marginal and new type shares')
    (out/'design.json').write_text(json.dumps(metadata,indent=2))
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    op=GrowthOperator(n=OPERATOR_STEPS);op.retain_sensitivity=False
    original_reference=op.op.reference.copy();allrows=[];baseline_dispatch=None;scenario_baseline=None
    for pct in PENETRATIONS:
        folder=out/f'pvowner{pct}pct';folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            cert=json.loads((folder/'complete.json').read_text())
            assert cert['configuration_signature']==signature() and cert['pv_share']==share
            allrows.extend(list(csv.DictReader((folder/'comparison.csv').open())))
            print('REUSED',args.solar,pct,flush=True);continue
        worker=None
        try:
            worker=Worker(folder/'households_production',pct/100,op.edges,
                pv_share=share,initial_distribution=law,exchange_scale=.16/(REFERENCE_SHARE*pct/100))
            E,P,owner,exchange=worker.config;baseline=worker.baseline
            # Fixed national background: adding solar must not be canceled by
            # rebasing the scenario's household net demand to the ONS load.
            op.op.reference=original_reference+op.op.weights[:,None]*op.S*(baseline-reference)
            assert max(abs(op.op.household_load(baseline,baseline).sum(axis=0)-
                original_reference.sum(axis=0)-op.S*(baseline-reference)))<1e-10
            if baseline_dispatch is None:
                baseline_dispatch=op.solve(baseline,baseline);scenario_baseline=baseline.copy()
            else:assert max(abs(baseline-scenario_baseline))<1e-10
            op.initial_dispatch=baseline_dispatch
            baseline_full=np.loadtxt(worker.folder/'baseline_full.csv',delimiter=',')[:-1]
            zero=np.zeros((HOUSEHOLD_STEPS,6));zero[:,0]=baseline_full
            r=dict(q=baseline,full=zero,local=0.,bellman=0.,mass=0.)
            rows=[export(folder,'baseline',r,op.initial_dispatch,op,op.initial_dispatch['price'],0.,0.)]
            print('GROWTH START',args.solar,pct,'capacity',E,P,flush=True)
            target=folder/'mfg'
            if (target/'summary.csv').exists():rows.append(next(csv.DictReader((target/'summary.csv').open())))
            else:
                # Continue the storage-induced price change from the previous
                # PV share. This is only an initial iterate; the same fresh
                # response and actual residual checks certify every new case.
                previous_share={5:REFERENCE_SHARE,10:.05,15:.10}[args.solar]
                previous_root=OUT if args.solar==5 else GROWTH/f'pv{int(100*previous_share)}pct'
                oldcase=previous_root/f'pvowner{pct}pct'
                seed=None
                if (oldcase/'mfg/solution.npz').exists():
                    oldprice=np.load(oldcase/'mfg/solution.npz')['price']
                    oldbase=np.genfromtxt(oldcase/'baseline/dispatch.csv',delimiter=',',names=True)['price']
                    seed=op.initial_dispatch['price']+(oldprice-oldbase)*share/previous_share
                prior_pcts=[p for p in PENETRATIONS if p<pct]
                if prior_pcts:
                    same_solar=out/f'pvowner{prior_pcts[-1]}pct/mfg/solution.npz'
                    if same_solar.exists():seed=np.load(same_solar)['price']
                if args.solar==15 and pct>=25:
                    trials=[]
                    for oldhistory in [target/'history.csv',target/'preconditioned_history.csv']:
                        if oldhistory.exists():trials.extend(list(csv.DictReader(oldhistory.open())))
                    if trials:
                        best=min(trials,key=lambda row:float(row['residual']))
                        i=int(float(best['response_id']))
                        path=worker.folder/f'request_{i}.csv.gz'
                        if path.exists():seed=np.loadtxt(path,delimiter=',')
                    from mfg_newton import equilibrium_newton,equilibrium_path
                    solver=equilibrium_path if pct>=50 else equilibrium_newton
                    r,d,cert=solver(worker,op,target,seed)
                else:r,d,cert=equilibrium(worker,op,'mfg',target,maxiter=100,initial_signal=seed)
                rows.append(export(folder,'mfg',r,d,op,d['price'],E,P,cert))
            if (folder/'tou/summary.csv').exists():rows.append(next(csv.DictReader((folder/'tou/summary.csv').open())))
            else:
                tariff=core.average_saved(np.array([.45,.70,.45,.70,1.,.70,.45]),
                    np.array([0.,5+40/60,7.,17.,18.,21.,22.]),op.edges)
                r=worker.response(tariff);d=op.solve(r['q'],baseline)
                rows.append(export(folder,'tou',r,d,op,tariff,E,P))
            np.savetxt(folder/'baseline_input.csv',np.c_[np.arange(HOUSEHOLD_STEPS)*24/HOUSEHOLD_STEPS,baseline_full],delimiter=',')
            if not (folder/'bmp_qp.csv').exists():
                subprocess.run([sys.executable,str(HERE/'solve_bmp_fixed_grid.py'),str(folder),str(E),str(P)],check=True)
            a=np.genfromtxt(folder/'bmp_qp.csv',delimiter=',',names=True)
            power=a['power'];lr=.08*(power/P)**2+.003*abs(power)
            full=np.c_[a['Q'],a['B_start'],a['B_end'],power,abs(power),lr]
            r=dict(q=average(a['Q'],a['hour']),full=full,local=float(24/HOUSEHOLD_STEPS*lr.sum()),bellman=0.,mass=0.)
            d=op.solve(r['q'],baseline);rows.append(export(folder,'bmp',r,d,op,np.zeros(op.n),E,P))
            for row in rows:
                row.update(pv_share=share,penetration_pct=pct)
                a=np.genfromtxt(folder/row['method']/'trajectory.csv',delimiter=',',names=True)
                row.update(terms(average(a['Q'],a['hour']),baseline))
            savecsv(folder/'comparison.csv',rows);allrows.extend(rows)
            (folder/'complete.json').write_text(json.dumps(dict(pv_share=share,
                all_converged=True,configuration_signature=signature()),indent=2))
            savecsv(out/'summary.csv',allrows)
            print('GROWTH COMPLETE',args.solar,pct,flush=True)
        finally:
            if worker:worker.close()
    savecsv(out/'summary.csv',allrows)
    print('SOLAR COMPLETE',args.solar,flush=True)

if __name__=='__main__':main()
