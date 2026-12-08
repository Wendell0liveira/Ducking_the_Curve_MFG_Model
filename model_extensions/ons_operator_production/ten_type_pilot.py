"""Current-PV ten-type sensitivity. All output is isolated from the manuscript.

Run with --paper-grid --pct 10 25 50 75 100 for the manuscript discretization.
Without --paper-grid, a 41-node storage grid provides optional starting policies.
Plot all five solved cases with plot_ten_type_pilot.py --paper-grid.
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ["MFG_CEMIG_RESTORED_Q2"] = "1"
import cemig_recalibration as cemig
from campaign import Worker, savecsv
from reporting import terms
from scipy.special import ndtr

np = cemig.np
ROOT = cemig.ROOT
OUT = ROOT / "results/simulations/ten_type_current_pv"
SOLAR = ROOT / "data/processed/solar"
REF = cemig.STUDY / "reference"
P0 = cemig.REFERENCE_SHARE
PCTS = (10, 25, 50, 75, 100)
PRIOR_MIX = np.array([.3481, .3866, .2653])
PRIOR_K = np.array([2.9946, 5.2089, 11.9278])
NB = 41


def clipped_laws(grid, means, sigma):
    x = grid[:, None]
    mu = np.log(means) - sigma**2 / 2
    cdf = ndtr((np.log(x) - mu) / sigma)
    moment = means * ndtr((np.log(x) - mu - sigma**2) / sigma)
    prob, first = np.diff(cdf, axis=0), np.diff(moment, axis=0)
    law = np.zeros_like(cdf)
    law[0], law[-1] = cdf[0], 1 - cdf[-1]
    law[:-1] += (x[1:] * prob - first) / np.diff(x, axis=0)
    law[1:] += (first - x[:-1] * prob) / np.diff(x, axis=0)
    return np.maximum(law, 0)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    with (SOLAR / "aneel_pv_capacity_size_bins.csv").open() as f:
        bins = [r for r in csv.DictReader(f) if r["group"] == "residential_pf_one_credit_unit"]
    groups = [[r] for r in bins[:9]] + [bins[9:]]
    labels = [g[0]["bin"] for g in groups[:-1]] + [">15"]
    counts = np.array([sum(int(r["count"]) for r in g) for g in groups])
    kw = np.array([sum(int(r["count"])*float(r["mean"]) for r in g) for g in groups]) / counts
    mix = counts / counts.sum()
    # Match the operating model's rounded three-type capacity, to machine precision.
    factor = (PRIOR_MIX @ PRIOR_K) / (mix @ kw)
    kw *= factor
    shares = np.r_[1-P0, P0*mix]
    # The calibration notebook integrates the Gaussian log-demand kernels over +/-8 sigma.
    density = np.genfromtxt(SOLAR / "model_ready_solar_type_density_decomposition.csv",
                             delimiter=",", names=True)
    y = np.linspace(-8, 8, 16001)
    sigma, mu = np.polyfit(density["standardized_log_demand_y"], np.log(density["L0_kw"]), 1)
    d0 = np.exp(mu + sigma*y)
    monthly = d0 * (density["monthly_demand_kwh"][0]/density["L0_kw"][0])
    with (SOLAR/"model_ready_solar_type_coupling_diagnostics.csv").open() as f:
        params = {r["quantity"]: r["value"] for r in csv.DictReader(f)}
    centers = kw * float(params["monthly_generation_kwh_per_kwp"])
    bandwidth = float(params["self_consumption_bandwidth_log"])
    kernel = np.exp(-.5*(np.log(monthly[:, None]/centers)/bandwidth)**2)
    mass = np.exp(-.5*y*y)
    mass[[0,-1]] *= .5
    mass /= mass.sum()
    weights = np.ones(10)
    for _ in range(10000):
        odds = kernel*weights
        p0 = 1/(1+odds.sum(axis=1))
        probabilities = np.column_stack((p0, odds*p0[:,None]))
        integrated = mass @ probabilities
        if np.max(abs(integrated - shares)) < 2e-14:
            break
        weights *= shares[1:]/integrated[1:]
    else:
        raise ValueError("Demand-PV probability calibration failed")
    means = (mass*d0) @ probabilities / integrated
    original = np.loadtxt(REF/"initial_distributions.csv", delimiter=",", skiprows=1)
    grid = original[:,0]
    demand_marginal = original[:,1:] @ np.r_[1-P0, P0*PRIOR_MIX]
    # Use the production clipped-lognormal law, then retain the old population
    # marginal under the finer partition using the project's IPF procedure.
    joint = clipped_laws(grid, means, sigma)*shares
    for _ in range(10000):
        joint *= (demand_marginal/joint.sum(axis=1))[:,None]
        joint *= shares/joint.sum(axis=0)
        if max(abs(joint.sum(axis=1)-demand_marginal)) < 2e-15:
            break
    laws = joint/shares
    assert np.max(abs(laws.sum(axis=0)-1)) < 1e-12
    assert np.max(abs(laws@shares-demand_marginal)) < 1e-13
    assert abs(mix@kw - PRIOR_MIX@PRIOR_K) < 1e-14
    np.savetxt(OUT/"initial_distributions.csv", np.c_[grid,laws], delimiter=",",
               header="demand_kw,no_pv,"+",".join(f"pv{i+1}" for i in range(10)), comments="")
    savecsv(OUT/"fleet.csv", [dict(band=label,systems=int(n),pv_owner_share=p,
        population_share=P0*p,pv_kwp=k,battery_kwh=2*k,battery_kw=k,
        kernel_weight=w,conditional_initial_demand_kw=grid@laws[:,i+1])
        for i,(label,n,p,k,w) in enumerate(zip(labels,counts,mix,kw,weights))])
    for pct in PCTS:
        case = OUT/f"pvowner{pct}pct"
        folder = case/"households_production"
        folder.mkdir(exist_ok=True,parents=True)
        rows = [[1-P0,0,0,1]]
        for i,(k,p) in enumerate(zip(kw,shares[1:])):
            if pct < 100:
                rows.append([p*(1-pct/100),k,0,i+2])
            rows.append([p*pct/100,k,2*k,i+2])
        np.savetxt(folder/"population.csv",rows,delimiter=",",
                   header="share,pv_kwp,battery_kwh,law_column",comments="")
    (OUT/"calibration.json").write_text(json.dumps(dict(systems=int(counts.sum()),
        pv_share=P0, mean_kwp_per_owner=float(mix@kw),capacity_rounding_factor=factor,
        prior_kwp_per_household=P0*(PRIOR_MIX@PRIOR_K),ten_kwp_per_household=P0*(mix@kw),
        max_demand_marginal_error=float(max(abs(laws@shares-demand_marginal))),
        max_type_probability_error=float(max(abs(integrated-shares))),kernel_bandwidth=bandwidth),indent=2))


def run_case(pct, paper_grid=False, methods=("mfg","vpp")):
    import shutil
    grid_nodes = 141 if paper_grid else NB
    pilot_case = OUT/f"pvowner{pct}pct"
    case = (OUT/"paper_grid"/pilot_case.name) if paper_grid else pilot_case
    source = REF/case.name
    folder = case/"households_production"
    if paper_grid:
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(pilot_case/"households_production/population.csv",folder/"population.csv")
    if all((case/m/"checked.npz").exists() for m in methods):
        return
    edges = np.linspace(0,24,289)
    worker = Worker(folder,pct/100,edges,nb=grid_nodes,nd=141,nt=1001,pv_share=P0,
                    initial_distribution=OUT/"initial_distributions.csv",
                    exchange_scale=cemig.exchange_scale(P0,pct))
    try:
        prior = np.load(source/"mfg/solution.npz")
        assert np.max(abs(worker.baseline-prior["baseline"])) < 1e-12
        owner = P0*pct/100
        assert np.allclose(worker.config[:3],[2*owner*(PRIOR_MIX@PRIOR_K),
                           owner*(PRIOR_MIX@PRIOR_K),owner],rtol=0,atol=1e-13)
        for method in methods:
            dest = case/method
            dest.mkdir(exist_ok=True)
            if (dest/"checked.npz").exists():
                continue
            op = cemig.RetailVPP(n=288) if method=="vpp" else cemig.RetailReference(n=288)
            op.retain_sensitivity=False
            op.newton_iteration_limit=500
            op.native_iteration_limit=1500
            op.cache_path=dest/"dispatch_warm.npz"
            op.previous=cemig.warm_point(source/method)
            if method=="vpp" and op.previous is None:
                with np.load(source/method/"hull_checkpoint.npz") as point:
                    op.previous=dict(v=point["dispatch_v"],b=point["dispatch_b"])
            with np.load(source/method/"solution.npz") as initial:
                seed=initial["signal"].copy()
            pilot=pilot_case/method/"checked.npz"
            if paper_grid and pilot.exists():
                with np.load(pilot) as coarser:
                    seed=coarser["signal"].copy()
                with np.load(pilot.parent/"dispatch_warm.npz") as cp:
                    op.previous=dict(v=cp["v"],b=cp["b"])
            solve_policies(worker,op,dest,method,seed,grid_nodes,pct)
    finally:
        worker.close()


def curvature_signal(op, demand, gradient, signals, q, weights, response_scale):
    """Propose a new policy by locally linearizing the bill and household response.

    All reported objectives and fresh household gaps use the original operator.
    The small projected model only selects the input to another exact HJB solve.
    """
    center=weights@np.asarray(signals)
    change=gradient-center
    axes=np.eye(op.n)[:,np.argsort(abs(change))[-16:]]
    cols=np.column_stack([change,axes,(np.asarray(signals)-center).T,(np.asarray(q)-demand).T])
    norms=np.linalg.norm(cols,axis=0)
    basis,sv,_=np.linalg.svd(cols[:,norms>1e-12]/norms[norms>1e-12],full_matrices=False)
    basis=basis[:,sv>1e-7]
    hess=op.bill_hessian(basis,demand)/op.dt
    vals,vecs=np.linalg.eigh(hess)
    positive=(vecs*np.maximum(vals,0))@vecs.T
    size=basis.shape[1]
    slope=np.eye(size)*response_scale
    for price_step,load_step in zip(np.diff(signals,axis=0),np.diff(q,axis=0)):
        s,y=basis.T@price_step,-basis.T@load_step
        bs=slope@s
        if s@y>1e-14 and s@bs>1e-14:
            slope+=np.outer(y,y)/(s@y)-np.outer(bs,bs)/(s@bs)
    step=np.linalg.solve(np.eye(size)+positive@slope,basis.T@change)
    return center+basis@step


def solve_policies(worker,op,dest,method,seed,grid_nodes,pct,*,curvature=False,reseed=True,proximal=None,
                   gap_tolerance=1e-6,max_iterations=200,bounded_master=False,retain_recent=0,
                   newton_column=False):
    """Generate feasible full HJB policies and reprice their population mixture.

    For MFG the smooth dispatch potential is the objective. For VPP the
    aggregate retail bill is the objective and its gradient is the VPP signal.
    Both cases use a fresh unrestricted household oracle to test stationarity.
    """
    from scipy.optimize import minimize,LinearConstraint
    baseline=worker.baseline
    local_value="objective" if method=="mfg" else "bill"
    field="price" if method=="mfg" else "signal"
    checkpoint=dest/"policy_master.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as cp:
            full=list(cp["full"]); q=list(cp["q"]); local=list(cp["local"])
            weights=cp["weights"].copy();signals=list(cp["signals"])
            op.previous=dict(v=cp["v"],b=cp["b"])
            iteration=int(cp["iteration"])
        if reseed and min(max(abs(s-seed)) for s in signals)>1e-8:
            proposal=worker.response(seed)
            start_value=np.dot(weights,local)+op.solve(weights@np.asarray(q),baseline)[local_value]
            candidate_value=proposal["local"]+op.solve(proposal["q"],baseline)[local_value]
            q.append(proposal["q"]); local.append(proposal["local"]); full.append(proposal["full"])
            signals.append(seed.copy())
            weights=np.r_[weights,0.]
            if candidate_value<start_value:
                weights[:]=0.;weights[-1]=1.
    else:
        response=worker.response(seed)
        full=[response["full"]];q=[response["q"]];local=[response["local"]]
        weights=np.ones(1);signals=[seed.copy()];iteration=0
    history=[]
    if checkpoint.exists() and (dest/"progress.csv").exists():
        with (dest/"progress.csv").open() as file:
            history=[row for row in csv.DictReader(file) if int(row["iteration"])<=iteration]
    high_vpp=method=="vpp" and (pct>=50 or curvature)
    with (OUT/"fleet.csv").open() as file:
        second_moment=sum(float(row["pv_owner_share"])*float(row["pv_kwp"])**2 for row in csv.DictReader(file))
    response_scale=worker.config[2]*second_moment/worker.config[3]
    master_tolerance=min(1e-8,.1*gap_tolerance)
    for iteration in range(iteration+1,max_iterations+1):
        Q=np.array(q).T;F=np.asarray(local);delta=Q-Q[:,[0]]
        memo={}
        def evaluate(w):
            if "w" not in memo or not np.array_equal(w,memo["w"]):
                state=op.solve(Q@w,baseline)
                g=F-F[0]+op.dt*delta.T@state[field]
                memo.update(w=w.copy(),state=state,objective=float(F@w+state[local_value]),g=g)
            return memo["objective"],memo["g"]
        anchor,_=evaluate(weights)
        if len(weights)>1:
            # Numerical rescaling keeps SLSQP accurate even for tiny bill improvements.
            scale=max(float(memo["g"]@weights-min(memo["g"])),1e-8)
            def objective(w):
                val,grad=evaluate(w)
                return (val-anchor)/scale,grad/scale
            simplex=dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))
            if proximal is not None or bounded_master:
                from vpp_bill_master import quadratic_master

                # Tie the local trust region to the regional dispatch RHS.
                # Scarcity transitions can make larger trial dispatches costly.
                point={key:value.copy() for key,value in op.previous.items()}
                try:
                    radius = .01 if bounded_master else .002
                    corrections = 12 if bounded_master else 8
                    result=quadratic_master(op,Q,evaluate,weights,Q@weights,radius,
                                            max_iterations=corrections,tangent_warm=bounded_master)
                except (RuntimeError,ValueError,np.linalg.LinAlgError) as error:
                    print("VPP local correction failed:",error,flush=True)
                    op.previous=point
                    memo.clear()
                else:
                    weights=result.x
            elif high_vpp:
                for _ in range(8):
                    anchor,g=evaluate(weights)
                    scale=max(float(g@weights-g.min()),1e-8)
                    if float(g@weights-g.min())<=master_tolerance:
                        break
                    hull=delta-delta.mean(axis=1,keepdims=True)
                    curvature=op.bill_hessian(hull,Q@weights)
                    eig,basis=np.linalg.eigh(curvature)
                    convex=(basis*np.maximum(abs(eig),1e-12))@basis.T
                    def quadratic(w):
                        step=w-weights
                        return ((g@step+.5*step@convex@step)/scale,(g+convex@step)/scale)
                    origin=delta@weights
                    box=LinearConstraint(delta,origin-.002,origin+.002)
                    result=minimize(quadratic,weights,jac=True,method="SLSQP",bounds=[(0.,1.)]*len(weights),
                                    constraints=[simplex,box],options=dict(maxiter=80,ftol=1e-10))
                    trial=np.maximum(0.,result.x);trial/=trial.sum()
                    direction=trial-weights
                    if g@direction>=-1e-12:
                        break
                    warm={key:point.copy() for key,point in op.previous.items()}
                    for alpha in 2.**-np.arange(12):
                        candidate=weights+alpha*direction
                        try:
                            value=evaluate(candidate)[0]
                        except (RuntimeError,ValueError):
                            op.previous={key:point.copy() for key,point in warm.items()}
                            memo.clear()
                            continue
                        if value<=anchor+1e-4*alpha*(g@direction)+1e-12:
                            weights=candidate
                            break
                    else:
                        break
            else:
                result=minimize(objective,weights,jac=True,method="SLSQP",
                        bounds=[(0.,1.)]*len(weights),constraints=[simplex],
                        options=dict(maxiter=50,ftol=1e-10))
                trial=np.maximum(0.,result.x);trial/=trial.sum()
                if evaluate(trial)[0] <= anchor+1e-12:
                    weights=trial
        value,_=evaluate(weights);state=memo["state"]
        oracle=worker.response(state[field])
        demand=Q@weights
        gap=float(F@weights-oracle["local"]+op.dt*state[field]@(demand-oracle["q"]))
        assert gap > -1e-9
        print("PILOT",dest.parent.name,method,iteration,"gap",gap,flush=True)
        history.append(dict(iteration=iteration,objective=value,fresh_gap=gap))
        savecsv(dest/"progress.csv",history)
        trajectory=np.tensordot(weights, np.asarray(full),axes=1)
        # Explicit pilot tolerance in BRL per household-day for the original
        # objective. Only the final, independently repriced mixture is reported.
        if gap < gap_tolerance:
            assert state["balance_error"] < 1e-8 and state["reserve_margin_gw"] > 0
            assert max(abs(trajectory[:,2]-trajectory[:,1]-.024*trajectory[:,3]))<1e-9
            basefull=np.loadtxt(worker.folder/"baseline_full.csv",delimiter=",")[:-1]
            assert max(abs(trajectory[:,0]-trajectory[:,3]-basefull))<1e-9
            np.savez_compressed(dest/"checked.npz",q=demand,price=state["price"],
                signal=state[field],baseline=baseline,full=trajectory,local=F@weights,
                cost=state["physical_cost"]+.003*.024*sum(trajectory[:,4]),gap=gap,
                balance_error=state["balance_error"],reserve_margin_gw=state["reserve_margin_gw"],
                operator_stationarity=state["stationarity"],weights=weights,
                policy_signals=signals,storage_nodes=grid_nodes,demand_nodes=141)
            return
        # Keep active policies and the new direction. The mixture of complete
        # policies preserves storage feasibility and the exact forward dynamics.
        extra=None
        if proximal is not None and iteration%4==0 and gap>1e-5:
            proposal=None
            if newton_column and gap<.005:
                warm=op.previous.copy()
                try:
                    if gap<.004:
                        from vpp_coupled_initializer import propose
                        proposal=propose(worker,op,demand,state[field],baseline,float(F@weights),iteration,
                                         max_steps=6,scaled_merit=True)
                    else:
                        from vpp_newton_column import propose
                        proposal=propose(worker,op,demand,state[field],baseline,float(F@weights),iteration)
                except (RuntimeError,ValueError,AssertionError,np.linalg.LinAlgError) as error:
                    print("Newton policy proposal failed:",error,flush=True)
                finally:
                    if worker.proc.poll() is None:
                        worker.release_policy()
                    op.previous=warm
                    op.solve(demand,baseline)
            try:
                if proposal is None:
                    proposal=proximal(worker,op,demand,state[field],response_scale)
                descent=proposal["local"]-F@weights+op.dt*state[field]@(proposal["q"]-demand)
                if descent < -1e-11:
                    extra=(proposal["signal"],proposal)
            except (RuntimeError,ValueError,AssertionError,np.linalg.LinAlgError) as error:
                print("Tangent policy proposal failed:",error,flush=True)
        if high_vpp and extra is None:
            predicted=curvature_signal(op,demand,state[field],signals,q,weights,response_scale)
            if min(max(abs(predicted-s)) for s in [*signals,state[field]])>1e-7:
                r=worker.response(predicted)
                descent=r["local"]-F@weights+op.dt*state[field]@(r["q"]-demand)
                if descent < -1e-11:
                    extra=(predicted,r)
        keep=np.flatnonzero(weights>1e-11)
        if retain_recent:
            keep=np.union1d(keep,np.arange(max(0,len(weights)-retain_recent),len(weights)))
        full=[full[i] for i in keep]+[oracle["full"]]
        q=[q[i] for i in keep]+[oracle["q"]]
        local=[local[i] for i in keep]+[oracle["local"]]
        signals=[signals[i] for i in keep]+[state[field].copy()]
        weights=np.r_[weights[keep]/weights[keep].sum(),0.]
        if extra is not None:
            price,r=extra;signals.append(price);full.append(r["full"]);q.append(r["q"]);local.append(r["local"])
            weights=np.r_[weights,0.]
        np.savez_compressed(checkpoint,full=full,q=q,local=local,signals=signals,
                            weights=weights,iteration=iteration,**op.previous)
    raise RuntimeError(f"Fresh household gap still above tolerance in {dest}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pct",type=int,nargs="+",choices=PCTS)
    parser.add_argument("--paper-grid",action="store_true")
    parser.add_argument("--methods",choices=("mfg","vpp"),nargs="+",default=("mfg","vpp"))
    args=parser.parse_args()
    if args.pct:
        if not all((OUT/f"pvowner{p}pct/households_production/population.csv").exists() for p in args.pct):
            prepare()
        for pct in args.pct:
            run_case(pct,args.paper_grid,args.methods)
    else:
        prepare()
