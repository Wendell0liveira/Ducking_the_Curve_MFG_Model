"""Small, curvature-based policy master for the unchanged VPP bill objective."""
from bess_common_cost import CostOperator,np,sparse,clarabel
from pv_growth import GrowthOperator
from types import SimpleNamespace

class BillOperator(CostOperator,GrowthOperator):
    def bill_hessian(self,directions,q):
        inv,solve=self.cost_factor
        v=self.previous['v'];x=self.lo+self.width*v[:self.nv]
        dual=solve(self.D@directions)
        dx=inv[:,None]*(self.A.T@dual)
        dxq=inv*(self.A.T@solve(self.D@q))
        third=np.zeros(len(v));ids=self.active_entropy
        e=self.entropy*self.entweight[ids]
        third[:self.nv][ids]=e*self.width[ids]**3*(-1/x[ids]**2+1/(self.entcap[ids]-x[ids])**2)
        z=v[:self.nv];sl=v[self.nv:]
        third[:self.nv]+=self.barrier*self.bound_weight*(-2/z**3+2/(1-z)**3)
        third[self.nv:]=-2*self.barrier*self.slack_weight/sl**3
        # B(q)=q' grad V(q): Hess B=2 Hess V+third V[q].
        H=2*np.asarray(directions.T@(self.D.T@dual))+dx.T@((third*dxq)[:,None]*dx)
        return (H+H.T)/2

def quadratic_master(op,Q,fg,start,incumbent,radius,*,max_iterations=24,tangent_warm=False):
    w=start.copy();k=len(w);directions=Q-Q[:,[0]]
    c=np.asarray(abs(op.D).max(axis=0).toarray()).ravel()
    # Keep each trial inside the dispatch warm-start neighborhood. Larger
    # changes repeatedly rebuilt a native solve near sharp price transitions;
    # several exact small corrections reach the same unrestricted oracle test.
    rhs_limit=.0007
    local_limit=np.minimum(radius,rhs_limit/np.maximum(c,1e-12))
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=100
    settings.tol_gap_abs=1e-11;settings.tol_gap_rel=1e-11;settings.tol_feas=1e-11
    settings.static_regularization_constant=1e-12
    # At the reduced household penalty, most of an early oracle gap can lie
    # inside the existing policy hull. Correct that inexpensive small master
    # before spending another complete household solve on a new column.
    for iteration in range(1,max_iterations+1):
        old,g=fg(w);gap=float(g@w-min(g))
        if gap<5e-10:break
        q=Q@w
        selected=np.unique(np.r_[np.flatnonzero(w>1e-12),int(np.argmin(g))])
        m=len(selected)
        # Curvature matters only on sum(delta weights)=0. Project before
        # clipping negative curvature: clipping in the ambient space can
        # introduce artificial curvature along feasible simplex directions.
        tangent=np.linalg.qr(np.ones((m,1)),mode='complete')[0][:,1:]
        raw=op.bill_hessian(Q[:,selected]-q[:,None],q)
        values,basis=np.linalg.eigh(tangent.T@raw@tangent)
        print('VPP MASTER CURVATURE',iteration,gap,float(values[0]),float(values[-1]),flush=True)
        largest=max(1e-8,float(max(abs(values))))
        basis=tangent@basis
        # Modified Newton curvature: negative bill curvature still has a
        # meaningful magnitude. Replacing it by zero produces distant trials
        # across very narrow dispatch transitions and excessive backtracking.
        H=(basis*np.maximum(abs(values),largest*1e-8))@basis.T
        low=np.maximum(incumbent-radius,q-local_limit)
        high=np.minimum(incumbent+radius,q+local_limit)
        # Scale the increment by its Newton magnitude. Both the QP gradient
        # and curvature then remain well scaled at a sharp price transition.
        tau=min(1.,max(gap,1e-14)/largest)
        # Keep the full simplex feasible set. Capping scaled increments at
        # 100 artificially freezes low-curvature weight directions when tau
        # is small, although their actual demand changes remain harmless.
        lower=-w[selected]/tau
        upper=(1-w[selected])/tau
        C=tau*directions[:,selected]
        possible_high=np.sum(np.maximum(C*lower,C*upper),axis=1)
        possible_low=np.sum(np.minimum(C*lower,C*upper),axis=1)
        take_high=possible_high>high-q;take_low=possible_low<low-q
        extra=np.vstack([C[take_high],-C[take_low]])
        rhs=np.r_[(high-q)[take_high],(q-low)[take_low]]
        row_scale=np.maximum(np.maximum(np.max(abs(extra),axis=1),abs(rhs)),1e-15) if len(rhs) else np.zeros(0)
        extra=extra/row_scale[:,None] if len(rhs) else extra
        rhs=rhs/row_scale if len(rhs) else rhs
        identity=sparse.eye(m,format='csc')
        A=sparse.vstack([sparse.csc_matrix(np.ones((1,m))),-identity,identity,sparse.csc_matrix(extra)],format='csc')
        b=np.r_[0.,-lower,upper,rhs]
        cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(2*m+len(rhs))]
        scale=1/max(tau*gap,1e-30)
        solver=clarabel.DefaultSolver(sparse.triu(sparse.csc_matrix(H*tau*tau*scale)).tocsc(),
            g[selected]*tau*scale,A,b,cones,settings)
        solved=solver.solve()
        if str(solved.status) not in ('Solved','AlmostSolved'):print('VPP MASTER QP STATUS',str(solved.status),flush=True)
        step=np.asarray(solved.x)*tau
        if not np.all(np.isfinite(step)):break
        proposed=w.copy();proposed[selected]+=step
        proposed=np.maximum(proposed,0);proposed/=sum(proposed)
        direction=proposed-w
        slope=float(g@direction)
        if slope>=0:break
        alpha=1.
        if tangent_warm:
            base=op.previous.copy()
            rhs_step=op.D@(Q@direction)
            inv,solve=op.cost_factor
            primal_step=inv*(op.A.T@solve(rhs_step))
        while alpha>1e-7:
            trial=w+alpha*direction
            if tangent_warm:
                v=base['v']+alpha*primal_step
                if np.all(v>0) and np.all(v[:op.nv]<1):
                    op.previous=dict(v=v,b=base['b']+alpha*rhs_step)
            value,_=fg(trial)
            if value<=old+1e-4*alpha*slope+2e-10:break
            alpha*=.5
        if alpha<=1e-7:break
        print('VPP MASTER STEP',alpha,float(old-value),float(max(abs(Q@(trial-w)))),flush=True)
        w=trial;fg(w)
    return SimpleNamespace(x=w,nit=iteration,message='Bounded quadratic policy correction')
