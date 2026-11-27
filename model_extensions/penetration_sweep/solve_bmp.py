"""Exact convex QP for the existing BMP flatness+ramp+throughput objective."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from operator_dispatch import np
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / ".local/python/bmp_solver_dependencies"))
import clarabel

def main():
    folder=Path(sys.argv[1]);E=float(sys.argv[2]);Pmax=float(sys.argv[3])
    data=np.loadtxt(folder/'baseline_input.csv',delimiter=',');t,A=data[:,0],data[:,1]
    n=len(A);dt=24/n;I=sparse.eye(n,format='csc');Z=sparse.csc_matrix((n,n))
    D=sparse.diags([np.ones(n),-np.ones(n-1)],[0,-1],format='csc')
    aD=D@A;aD[0]=0 # q_prev = A[0] at the first interval
    H=2*dt*I+4/dt*(D.T@D)
    Hess=sparse.block_diag([Z,H,Z],format='csc')
    # Variables are b/E, p/P, |p|/P; divide the objective by P^2.
    # This is exactly the same QP, with well-scaled capacity constraints.
    linear=np.r_[np.zeros(n),(2*dt*(A-A.mean())+4/dt*(D.T@aD))/Pmax,np.full(n,.02*dt/Pmax)]
    mat=sparse.vstack([sparse.hstack([D,-dt*Pmax/E*I,Z]),sparse.hstack([I,Z,Z]),
        sparse.hstack([Z,I,Z]),sparse.hstack([Z,-I,I]),sparse.hstack([Z,I,I]),
        sparse.hstack([Z,Z,I])],format='csc')
    low=np.r_[np.zeros(n),np.zeros(n),np.full(n,-1.),np.zeros(3*n)]
    high=np.r_[np.zeros(n),np.ones(n),np.ones(n),np.full(3*n,np.inf)]
    high[2*n-1]=0 # exact empty terminal reservoir
    eq=np.isfinite(low)&np.isfinite(high)&(low==high)
    upper=np.isfinite(high)&~eq;lower=np.isfinite(low)&~eq
    conic=sparse.vstack([mat[eq],mat[upper],-mat[lower]],format='csc')
    rhs=np.r_[high[eq],high[upper],-low[lower]]
    cones=[clarabel.ZeroConeT(int(eq.sum())),clarabel.NonnegativeConeT(int(upper.sum()+lower.sum()))]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=200
    settings.tol_gap_abs=1e-9;settings.tol_gap_rel=1e-10;settings.tol_feas=1e-9
    settings.static_regularization_constant=1e-11
    settings.iterative_refinement_max_iter=20
    settings.iterative_refinement_abstol=1e-13
    settings.iterative_refinement_reltol=1e-13
    solver=clarabel.DefaultSolver(sparse.triu(Hess).tocsc(),linear,conic,rhs,cones,settings)
    r=solver.solve();print(r,flush=True)
    assert str(r.status) in ('Solved','AlmostSolved'),str(r.status)
    assert r.r_prim<1e-8 and r.r_dual<1e-8
    assert abs(r.obj_val-r.obj_val_dual)*Pmax**2<1e-8
    solution=np.array(r.x);B=E*solution[:n];power=Pmax*solution[n:2*n];Q=A+power
    physical_error=max(np.max(abs(D@B-dt*power)),max(0,-B.min()),max(0,B.max()-E),max(0,np.max(abs(power))-Pmax),abs(B[-1]))
    print('physical_error',physical_error,flush=True)
    assert physical_error<1e-8
    np.savetxt(folder/'bmp_qp.csv',np.column_stack([t,Q,np.r_[0,B[:-1]],B,power]),delimiter=',',
        header='hour,Q,B_start,B_end,power',comments='')
    (folder/'bmp_qp_diagnostics.json').write_text(json.dumps(dict(status=str(r.status),iterations=r.iterations,
        primal_residual=float(r.r_prim),dual_residual=float(r.r_dual),physical_error=float(physical_error),
        primal_dual_gap=float(abs(r.obj_val-r.obj_val_dual)),solver='Clarabel 0.11.1',
        unscaled_primal_dual_gap=float(abs(r.obj_val-r.obj_val_dual)*Pmax**2),
        objective=float(dt*np.sum((Q-A.mean())**2)+2/dt*np.sum((D@Q-np.r_[A[0],np.zeros(n-1)])**2)+.02*dt*np.sum(abs(power))),
        note='Same continuous-control BMP objective; convex QP avoids the former action/SOC/previous-power discretization.'),indent=2))
if __name__=='__main__':main()
