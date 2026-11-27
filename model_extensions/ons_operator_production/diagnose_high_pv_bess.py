"""Isolated, reproducible constraint diagnosis for the high-PV BESS screen.

Counterfactuals are feasibility/minimum-curtailment LPs, never new published
common-cost optima. Production parameters and original study files are read-only.
"""
from australia_adoption import *
from scipy.interpolate import PchipInterpolator

DIAG = ROOT/'results/simulations/high_pv_bess_diagnosis_20261109'


def assemble(share, energy_factor=1., power_factor=1., relax=(), outlet=None,
             capacity_scale=None, peak_energy_cap=None):
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    original=np.load(STUDY/f'pv{100*share:.6g}_pvowner15.npz')
    q=original['baseline'];load=op.household_load(q,reference)
    pop=op.cfg['households']/1e6
    metadata=json.loads((STUDY/f'pv{100*share:.6g}pct/design.json').read_text())
    per_owner=np.array([metadata['per_battery_owner_capacity_kwh'],metadata['per_battery_owner_power_kw']])
    E,P=per_owner*share*.15*np.array([energy_factor,power_factor])
    storage=Storage(E,P,q)
    fixed=np.zeros_like(op.fixed) if 'fixed_thermal' in relax else op.fixed.copy()
    bounds=list(op.bounds)
    for name,indices in [('hydro_minimum',op.h),('flexible_thermal_minimum',op.g)]:
        if name in relax:
            for i in indices.ravel():bounds[i]=(0.,bounds[i][1])
    if 'transmission' in relax:
        for i in op.flow.ravel():bounds[i]=(None,None)
    keep=np.ones(len(op.rhs),dtype=bool)
    if 'ramps' in relax:keep &= ~np.isin(op.labels,['hourly_up','hourly_down'])
    if 'reserve' in relax:keep &= op.labels!='reserve'
    eqmap=sparse.lil_matrix((op.eq.shape[0],storage.size))
    for region in range(op.nr):
        for t in range(op.n):eqmap[region*op.n+t,3*storage.n+t]=-pop*op.weights[region]*P
    reserve=sparse.lil_matrix((len(op.rhs),storage.size))
    for t,row in enumerate(op.reserve_rows):reserve[row,3*storage.n+t]=op.rho*pop*P
    eq=sparse.vstack([sparse.hstack([op.eq,eqmap.tocsr()]),
        sparse.hstack([sparse.csr_matrix((storage.neq,op.nv)),storage.C[:storage.neq]])],format='csr')
    eqrhs=np.r_[(load-fixed).ravel(),np.zeros(op.nr),storage.b[:storage.neq]]
    upper=sparse.vstack([sparse.hstack([op.upper[keep],reserve.tocsr()[keep]]),
        sparse.hstack([sparse.csr_matrix((len(storage.b)-storage.neq,op.nv)),storage.C[storage.neq:]])],format='csr')
    rhs=op.rhs.copy();rhs[op.reserve_rows]=-op.rho*load.sum(axis=0)
    rhs=np.r_[rhs[keep],storage.b[storage.neq:]]
    bounds += [(None,None)]*storage.size
    objective=np.zeros(len(bounds));extra_start=len(bounds)
    raw=np.genfromtxt(ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv',delimiter=',',names=True)
    profile=np.maximum(0,PchipInterpolator(np.r_[raw['hour'],24.],
        np.r_[raw['gbar_kw_per_kwp_hourly_mean'],raw['gbar_kw_per_kwp_hourly_mean'][0]])(np.arange(1000)*.024))
    mean_kwp=per_owner[0]/2
    rooftop5=core.average_saved(share*mean_kwp*profile,np.arange(1000)*.024,op.edges)*pop
    if outlet is not None:
        injection=sparse.vstack([sparse.eye(op.nr*op.n),
            sparse.csr_matrix((eq.shape[0]-op.nr*op.n,op.nr*op.n))],format='csr')
        eq=sparse.hstack([eq,-injection],format='csr')
        extra=sparse.lil_matrix((len(op.rhs),op.nr*op.n))
        for t,row in enumerate(op.reserve_rows):
            for region in range(op.nr):extra[row,region*op.n+t]=op.rho
        extra=sparse.vstack([extra.tocsr()[keep],
            sparse.csr_matrix((len(rhs)-int(keep.sum()),op.nr*op.n))],format='csr')
        upper=sparse.hstack([upper,extra],format='csr')
        cap=np.full((op.nr,op.n),np.inf)
        if outlet=='rooftop_curtailment':cap=op.weights[:,None]*rooftop5
        elif outlet!='unbounded_absorption':raise ValueError(outlet)
        bounds += [(0.,float(c)) for c in cap.ravel()]
        objective=np.r_[objective,np.full(op.nr*op.n,op.dt)]
    if peak_energy_cap is not None:
        assert outlet=='rooftop_curtailment' and capacity_scale is None
        peak=sparse.lil_matrix((op.n,len(bounds)))
        for t in range(op.n):
            for region in range(op.nr):peak[t,extra_start+region*op.n+t]=1.
        upper=sparse.vstack([
            sparse.hstack([upper,sparse.csr_matrix((len(rhs),1))]),
            sparse.hstack([peak.tocsr(),-np.ones((op.n,1))]),
            sparse.csr_matrix(np.r_[objective,0.][None,:])],format='csr')
        rhs=np.r_[rhs,np.zeros(op.n),peak_energy_cap]
        eq=sparse.hstack([eq,sparse.csr_matrix((eq.shape[0],1))],format='csr')
        bounds.append((0.,None));objective=np.r_[np.zeros(len(bounds)-1),1.]
    if capacity_scale:
        assert outlet is None
        # Storage has unit upper bounds on normalized energy and signed power.
        C=storage.C[storage.neq:].tocsr();b=storage.b[storage.neq:]
        selected=np.zeros(len(b),dtype=bool)
        for i in np.flatnonzero(b==1):
            col=C.indices[C.indptr[i]:C.indptr[i+1]]
            assert len(col)==1
            is_energy=col[0]<storage.n
            selected[i]=capacity_scale=='both' or (is_energy and capacity_scale=='energy') or (not is_energy and capacity_scale=='power')
        assert selected.sum()==(3000 if capacity_scale=='both' else 1000 if capacity_scale=='energy' else 2000)
        rhs[int(keep.sum()):][selected]=0.
        scale_col=np.r_[np.zeros(int(keep.sum())),-selected.astype(float)]
        upper=sparse.hstack([upper,sparse.csr_matrix(scale_col[:,None])],format='csr')
        eq=sparse.hstack([eq,sparse.csr_matrix((eq.shape[0],1))],format='csr')
        bounds.append((0.,100.));objective=np.r_[objective,1.]
    return dict(op=op,storage=storage,baseline=q,load=load,population=pop,
                fixed=fixed,eq=eq,eqrhs=eqrhs,upper=upper,rhs=rhs,bounds=bounds,
                objective=objective,extra_start=extra_start,outlet=outlet,scale=capacity_scale,
                rooftop5=rooftop5,mean_kwp=mean_kwp,peak_optimization=peak_energy_cap is not None)


def solve_case(name,**kwargs):
    p=assemble(**kwargs);op=p['op'];st=p['storage']
    r=linprog(p['objective'],A_eq=p['eq'],b_eq=p['eqrhs'],A_ub=p['upper'],
              b_ub=p['rhs'],bounds=p['bounds'],method='highs',
              options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    row=dict(case=name,**kwargs,feasible=bool(r.success),solver_status=int(r.status),message=r.message)
    if r.success:
        balance=float(max(abs(p['eq']@r.x-p['eqrhs'])))
        inequality=float(max(0,max(p['upper']@r.x-p['rhs'])))
        bound_error=max([0.]+[max(0,l-r.x[i]) for i,(l,u) in enumerate(p['bounds']) if l is not None]
                        +[max(0,r.x[i]-u) for i,(l,u) in enumerate(p['bounds']) if u is not None])
        dual=float(p['eqrhs']@r.eqlin.marginals+p['rhs']@r.ineqlin.marginals)
        dual+=sum(l*r.lower.marginals[i] for i,(l,u) in enumerate(p['bounds']) if l is not None and np.isfinite(l))
        dual+=sum(u*r.upper.marginals[i] for i,(l,u) in enumerate(p['bounds']) if u is not None and np.isfinite(u))
        row.update(balance_error=balance,inequality_error=inequality,bound_error=float(bound_error),
                   primal_dual_gap=float(abs(r.fun-dual)))
        assert max(balance,inequality,bound_error)<3e-7 and row['primal_dual_gap']<1e-6
        arrays=dict(x=r.x,baseline=p['baseline'],load=p['load'],
                    storage_power=st.P*r.x[op.nv+st.n:op.nv+2*st.n],
                    storage_soc=st.E*r.x[op.nv:op.nv+st.n])
        if p['scale']:row['minimum_multiplier']=float(r.x[-1])
        if p['outlet']:
            extra=r.x[p['extra_start']:-1 if p['peak_optimization'] else None].reshape(op.nr,op.n)
            row.update(extra_energy_gwh=float(extra.sum()*op.dt),
                       peak_outlet_gw=float(extra.sum(axis=0).max()))
            arrays['extra_gw']=extra
            if p['outlet']=='rooftop_curtailment':
                row.update(rooftop_generation_gwh=float(p['rooftop5'].sum()*op.dt),
                           curtailed_share=float(extra.sum()/p['rooftop5'].sum()))
                assert max((extra-op.weights[:,None]*p['rooftop5']).ravel())<1e-7
        np.savez_compressed(DIAG/(name+'.npz'),**arrays)
    elif r.status!=2:raise RuntimeError(r.message)
    print(json.dumps(row),flush=True)
    return row


def national_certificate(share):
    p=assemble(share);op=p['op'];S=p['population'];st=p['storage']
    floor=op.fixed.sum(axis=0)+op.lb[op.h].sum(axis=0)+op.lb[op.g].sum(axis=0)
    net=p['load'].sum(axis=0);necessary=np.maximum(0,floor-net)
    # Every interval in a positive connected component requires net charging.
    active=necessary>1e-9;parts=[];start=None
    for i in range(op.n+1):
        if i<op.n and active[i] and start is None:start=i
        if start is not None and (i==op.n or not active[i]):
            parts.append(dict(start_hour=float(op.edges[start]),end_hour=float(op.edges[i]),
                              required_energy_gwh=float(necessary[start:i].sum()*op.dt)))
            start=None
    energy=max([x['required_energy_gwh'] for x in parts]+[0.])
    j=int(np.argmax(necessary));t=int(np.argmin(net))
    row=dict(pv_share=share,battery_ownership=.15,battery_population_share=share*.15,
             population_households=int(op.cfg['households']),mean_owner_pv_kwp=p['mean_kwp'],
             modeled_rooftop_capacity_gw=S*share*p['mean_kwp'],
             battery_energy_gwh=S*st.E,battery_power_gw=S*st.P,
             minimum_net_requirement_gw=float(net[t]),minimum_net_hour=float(op.centers[t]),
             peak_required_charging_gw=float(necessary[j]),peak_hour=float(op.centers[j]),
             fixed_thermal_at_peak_gw=float(op.fixed[:,j].sum()),
             minimum_hydro_at_peak_gw=float(op.lb[op.h][:,j].sum()),
             minimum_flexible_thermal_at_peak_gw=float(op.lb[op.g][:,j].sum()),
             unavoidable_generation_at_peak_gw=float(floor[j]),
             net_requirement_at_charge_peak_gw=float(net[j]),
             instantaneous_power_shortfall_gw=float(max(0,necessary.max()-S*st.P)),
             minimum_energy_in_one_charge_window_gwh=energy,
             energy_capacity_shortfall_gwh=float(max(0,energy-S*st.E)),charge_windows=parts)
    np.savez_compressed(DIAG/f'national_certificate_{100*share:g}.npz',hour=op.centers,
                       net=net,floor=floor,necessary_charging=necessary,
                       rooftop=p['rooftop5'],fixed=op.fixed.sum(axis=0),
                       hydro_floor=op.lb[op.h].sum(axis=0),thermal_floor=op.lb[op.g].sum(axis=0))
    return row


def main():
    DIAG.mkdir(parents=True,exist_ok=True)
    certs=[national_certificate(s) for s in [.20,.30,.40]]
    (DIAG/'national_certificates.json').write_text(json.dumps(certs,indent=2))
    cases=[]
    def run(name,**kwargs):
        cases.append(solve_case(name,**kwargs));(DIAG/'counterfactuals.json').write_text(json.dumps(cases,indent=2))
    run('original',share=.4)
    for group in ['ramps','reserve','transmission','hydro_minimum','flexible_thermal_minimum','fixed_thermal']:
        run('relax_'+group,share=.4,relax=[group],outlet='unbounded_absorption')
    run('all_generation_floors_removed',share=.4,
        relax=['fixed_thermal','hydro_minimum','flexible_thermal_minimum'])
    run('tenfold_energy_only',share=.4,energy_factor=10.)
    run('tenfold_power_only',share=.4,power_factor=10.)
    run('tenfold_energy_and_power',share=.4,energy_factor=10.,power_factor=10.)
    for kind,ef,pf in [('both',1.,1.),('energy',1.,10.),('power',10.,1.)]:
        run('minimum_'+kind+'_multiplier',share=.4,energy_factor=ef,power_factor=pf,capacity_scale=kind)
    for share in [.20,.30,.40]:
        run(f'bounded_rooftop_curtailment_{100*share:g}',share=share,outlet='rooftop_curtailment')
    energy=cases[-1]['extra_energy_gwh']
    run('bounded_rooftop_curtailment_40_minimum_peak',share=.4,
        outlet='rooftop_curtailment',peak_energy_cap=energy+1e-7)
    (DIAG/'validation.json').write_text(json.dumps(dict(passed=True,cases=len(cases),
        interpretation='Counterfactual feasibility and minimum-curtailment tests; no new common-cost BESS optimum',
        source_study=str(STUDY.relative_to(ROOT))),indent=2))


if __name__=='__main__':main()
