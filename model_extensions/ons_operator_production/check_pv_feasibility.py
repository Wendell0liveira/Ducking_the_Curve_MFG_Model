"""Independent linear feasibility check for expanded-PV dispatch loads."""
from pv_growth import *

def main():
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    five=np.loadtxt(GROWTH/'pv5pct/pvowner10pct/households_production/baseline.csv',delimiter=',')
    profile=(five-ref)/(.05-REFERENCE_SHARE)
    reports=[]
    for share in [.05,.1,.15]:
        q=ref+(share-REFERENCE_SHARE)*profile;load=op.household_load(q,ref)
        rhs=op.rhs.copy();rhs[op.reserve_rows]=-op.rho*load.sum(axis=0)
        b=np.r_[(load-op.fixed).ravel(),np.zeros(op.nr)]
        res=linprog(np.zeros(op.nv),A_ub=op.upper,b_ub=rhs,A_eq=op.eq,b_eq=b,bounds=op.bounds,method='highs')
        row=dict(pv_share=share,feasible=res.success,status=res.message,minimum_regional_load_gw=float(load.min()))
        if res.success:
            row['balance_error']=float(max(abs(op.eq@res.x-b)))
            row['inequality_violation']=float(max(0,max(op.upper@res.x-rhs)))
        else:
            # Diagnose minimum extra absorbable power, leaving the original
            # feasibility result intact. This is not a simulation policy.
            extra=sparse.vstack([sparse.eye(op.nr*op.n),sparse.csr_matrix((op.nr,op.nr*op.n))],format='csr')
            E=sparse.hstack([op.eq,-extra],format='csr')
            U=sparse.hstack([op.upper,sparse.csr_matrix((len(rhs),op.nr*op.n))],format='csr')
            diag=linprog(np.r_[np.zeros(op.nv),np.ones(op.nr*op.n)],A_eq=E,b_eq=b,A_ub=U,b_ub=rhs,
                bounds=op.bounds+[(0,None)]*(op.nr*op.n),method='highs')
            row['extra_absorption_feasible']=diag.success
            if diag.success:
                x=diag.x[op.nv:].reshape(op.nr,op.n)
                row.update(extra_absorption_gwh=float(x.sum()*op.dt),peak_extra_absorption_gw=float(x.sum(axis=0).max()))
                np.savez_compressed(GROWTH/f'feasibility_{int(100*share)}.npz',load=load,extra_absorption=x)
        print(json.dumps(row),flush=True);reports.append(row)
    (GROWTH/'baseline_feasibility.json').write_text(json.dumps(reports,indent=2))

if __name__=='__main__':main()
