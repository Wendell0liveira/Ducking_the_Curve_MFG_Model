"""BMP QP: shared 1000-step dynamics, fixed five-minute shape objective."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
sys.path.insert(0,str(ROOT/'.local/python/bmp_solver_dependencies'))
import numpy as np,clarabel
from scipy import sparse
from settings import REPORT_STEPS,REPORT_DT,HOUSEHOLD_STEPS

def main():
    folder=Path(sys.argv[1]);E=float(sys.argv[2]);P=float(sys.argv[3])
    data=np.loadtxt(folder/'baseline_input.csv',delimiter=',');t,A=data.T
    n=len(A);assert n==HOUSEHOLD_STEPS;dt=24/n;edges=np.linspace(0,24,REPORT_STEPS+1)
    overlap=np.maximum(0,np.minimum(edges[1:,None],np.r_[t[1:],24.])-np.maximum(edges[:-1,None],t))
    M=sparse.csc_matrix(overlap/REPORT_DT);A5=np.asarray(M@A)
    D5=sparse.diags([np.ones(REPORT_STEPS),-np.ones(REPORT_STEPS-1)],[0,-1],format='csc')
    aD=D5@A5;aD[0]=0
    H=2*REPORT_DT*(M.T@M)+4/REPORT_DT*(M.T@D5.T@D5@M)
    I=sparse.eye(n,format='csc');Z=sparse.csc_matrix((n,n));D=sparse.diags([np.ones(n),-np.ones(n-1)],[0,-1],format='csc')
    Hess=sparse.block_diag([Z,H,Z],format='csc')
    linear=np.r_[np.zeros(n),np.asarray(M.T@(2*REPORT_DT*(A5-A5.mean())+4/REPORT_DT*(D5.T@aD)))/P,np.full(n,.02*dt/P)]
    mat=sparse.vstack([sparse.hstack([D,-dt*P/E*I,Z]),sparse.hstack([I,Z,Z]),
        sparse.hstack([Z,I,Z]),sparse.hstack([Z,-I,I]),sparse.hstack([Z,I,I]),sparse.hstack([Z,Z,I])],format='csc')
    low=np.r_[np.zeros(n),np.zeros(n),np.full(n,-1.),np.zeros(3*n)]
    high=np.r_[np.zeros(n),np.ones(n),np.ones(n),np.full(3*n,np.inf)];high[2*n-1]=0
    eq=np.isfinite(low)&np.isfinite(high)&(low==high);upper=np.isfinite(high)&~eq;lower=np.isfinite(low)&~eq
    conic=sparse.vstack([mat[eq],mat[upper],-mat[lower]],format='csc');rhs=np.r_[high[eq],high[upper],-low[lower]]
    cones=[clarabel.ZeroConeT(int(eq.sum())),clarabel.NonnegativeConeT(int(upper.sum()+lower.sum()))]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=250
    settings.tol_gap_abs=1e-10;settings.tol_gap_rel=1e-10;settings.tol_feas=1e-10
    settings.static_regularization_constant=1e-11;settings.iterative_refinement_max_iter=20
    settings.iterative_refinement_abstol=1e-13;settings.iterative_refinement_reltol=1e-13
    solver=clarabel.DefaultSolver(sparse.triu(Hess).tocsc(),linear,conic,rhs,cones,settings);r=solver.solve()
    assert str(r.status) in ('Solved','AlmostSolved') and max(r.r_prim,r.r_dual)<1e-8
    x=np.array(r.x);B=E*x[:n];power=P*x[n:2*n];Q=A+power;Q5=M@Q
    error=max(float(max(abs(D@B-dt*power))),max(0,-min(B)),max(0,max(B)-E),max(0,max(abs(power))-P),abs(B[-1]))
    gap=float(abs(r.obj_val-r.obj_val_dual)*P**2);assert error<1e-8 and gap<1e-8
    objective=float(REPORT_DT*np.sum((Q5-A5.mean())**2)+2/REPORT_DT*np.sum(np.diff(np.r_[A5[0],Q5])**2)+.02*dt*sum(abs(power)))
    np.savetxt(folder/'bmp_qp.csv',np.c_[t,Q,np.r_[0,B[:-1]],B,power],delimiter=',',header='hour,Q,B_start,B_end,power',comments='')
    report=dict(status=str(r.status),iterations=r.iterations,primal_residual=r.r_prim,dual_residual=r.r_dual,
        physical_error=float(error),unscaled_primal_dual_gap=gap,objective=objective,solver='Clarabel',
        household_steps=n,reporting_steps=REPORT_STEPS,metric_minutes=60*REPORT_DT,
        note='Same fixed-five-minute shape functional as reporting; 1000-step storage dynamics and individual throughput accounting.')
    (folder/'bmp_qp_diagnostics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
