"""Matched-capacity joint LP schedule used only as a smoothed-BESS initializer."""
from bess_common_cost import *
from pv_growth import GROWTH

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--solar',type=float,required=True)
    parser.add_argument('--pct',type=int,required=True);parser.add_argument('--case-dir',type=Path);args=parser.parse_args()
    folder=args.case_dir or GROWTH/f'pv{args.solar:g}pct'/f'pvowner{args.pct}pct'
    config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
    baseline=np.loadtxt(folder/'households_production/baseline.csv',delimiter=',')
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    E,P=config[:2];storage=Storage(E,P,baseline)
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    population=op.cfg['households']/1e6
    op.reference+=population*op.weights[:,None]*(baseline-reference)
    load=op.household_load(baseline,baseline)
    eqmap=sparse.lil_matrix((op.eq.shape[0],storage.size))
    for region in range(op.nr):
        for t in range(op.n):eqmap[region*op.n+t,3*storage.n+t]=-population*op.weights[region]*P
    reserve=sparse.lil_matrix((len(op.rhs),storage.size))
    for t,row in enumerate(op.reserve_rows):reserve[row,3*storage.n+t]=op.rho*population*P
    eq=sparse.vstack([sparse.hstack([op.eq,eqmap.tocsr()]),
        sparse.hstack([sparse.csr_matrix((storage.neq,op.nv)),storage.C[:storage.neq]])],format='csr')
    eqrhs=np.r_[(load-op.fixed).ravel(),np.zeros(op.nr),storage.b[:storage.neq]]
    upper=sparse.vstack([sparse.hstack([op.upper,reserve.tocsr()]),
        sparse.hstack([sparse.csr_matrix((len(storage.b)-storage.neq,op.nv)),storage.C[storage.neq:]])],format='csr')
    rhs=op.rhs.copy();rhs[op.reserve_rows]=-op.rho*load.sum(axis=0)
    rhs=np.r_[rhs,storage.b[storage.neq:]]
    objective=np.r_[op.cost/population,np.zeros(2*storage.n),
        np.full(storage.n,.003*storage.dt*P),np.zeros(288)]
    cuts={(r,t,j) for r in range(op.nr) for t in range(op.n)
        for j in [0,op.blocks//4,op.blocks//2,3*op.blocks//4,op.blocks-1]}
    history=[]
    for iteration in range(50):
        rows=[];cols=[];values=[];bounds=[]
        for row,(r,t,j) in enumerate(sorted(cuts)):
            rows.extend([row,row]);cols.extend([op.h[r,t],op.y[r,t]])
            values.extend([op.kappa*(j+.5)/op.blocks,-1.])
            bounds.append(op.kappa*op.hcap[r,t]*j*(j+1)/(2*op.blocks**2))
        extra=sparse.coo_matrix((values,(rows,cols)),shape=(len(cuts),op.nv+storage.size)).tocsr()
        result=linprog(objective*1e4,A_eq=eq,b_eq=eqrhs,
            A_ub=sparse.vstack([upper,extra],format='csr'),b_ub=np.r_[rhs,bounds],
            bounds=op.bounds+[(None,None)]*storage.size,method='highs',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert result.success,result.message
        H=result.x[op.h];j=np.minimum(op.blocks-1,np.maximum(0,np.floor(H/op.hcap*op.blocks).astype(int)))
        exact=op.kappa*(j+.5)/op.blocks*H-op.kappa*op.hcap*j*(j+1)/(2*op.blocks**2)
        missing=exact-result.x[op.y];bad=np.argwhere(missing>2e-6)
        history.append(dict(iteration=iteration+1,cost=result.fun/1e4,missing=float(max(0,missing.max()))))
        print('JOINT LP INITIALIZER',history[-1],flush=True)
        if not len(bad):break
        for r,t in bad:
            for jj in [j[r,t]-1,j[r,t],j[r,t]+1]:
                if 0<=jj<op.blocks:cuts.add((int(r),int(t),int(jj)))
    else:raise RuntimeError('Joint LP cut generation did not converge')
    u=result.x[op.nv+storage.n:op.nv+2*storage.n]
    soc=P*storage.dt*np.cumsum(u)
    assert min(soc)>-1e-8 and max(soc)<E+1e-8 and max(abs(u))<1+1e-8
    np.savez_compressed(folder/'bess/joint_lp_initializer.npz',u=u)
    (folder/'bess/joint_lp_initializer.json').write_text(json.dumps(dict(
        initializer_only=True,pv_share=args.solar/100,battery_ownership=args.pct,
        capacity_kwh=E,power_kw=P,control_steps=1000,operator_steps=288,
        initial_storage=0,terminal_constraint='free',lp_common_cost=result.fun/1e4,
        history=history,final_target='Unchanged smoothed operator physical cost plus wear'),indent=2))

if __name__=='__main__':main()
