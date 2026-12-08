"""Ten-size replication of the Cemig paper and its new-PV policy experiment."""
import argparse
import csv
import json
import shutil
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

for setting in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(setting,"1")

import ten_type_pilot as pilot
from campaign import Worker, equilibrium, savecsv
from check_adoption_gradients import check_gradient
from mfg_coupled_newton import equilibrium_continuation, equilibrium_coupled
from new_pv_battery_threshold import score
from reporting import average, terms
from run_all import export
from settings import BARRIER, ENTROPY, PAPER_ENTROPY

np = pilot.np
cemig = pilot.cemig
ROOT = pilot.ROOT
OLD, OLD_ATTACHMENT = cemig.STUDY, cemig.ATTACHMENT
LEGACY_STUDY = ROOT / "results/simulations/paper_cemig_ten_types"
LEGACY_ATTACHMENT = ROOT / "results/simulations/new_pv_cemig_ten_types"
EXCHANGE_MODEL = os.environ.get("MFG_TEN_TYPE_EXCHANGE", "common")
if EXCHANGE_MODEL not in ("common", "size-dependent"):
    raise ValueError("MFG_TEN_TYPE_EXCHANGE must be common or size-dependent")
COMMON_EXCHANGE = EXCHANGE_MODEL == "common"
PREVIOUS_COMMON = LEGACY_STUDY.with_name(LEGACY_STUDY.name+"_common")
PREVIOUS_COMMON_ATTACHMENT = LEGACY_ATTACHMENT.with_name(LEGACY_ATTACHMENT.name+"_common")
DISPATCH_ENTROPY = float(os.environ.get("MFG_TEN_TYPE_ENTROPY", PAPER_ENTROPY if COMMON_EXCHANGE else ENTROPY))
REFRESH_DISPATCH = DISPATCH_ENTROPY != ENTROPY
ENTROPY_SUFFIX = f"_entropy{DISPATCH_ENTROPY:g}".replace(".", "") if REFRESH_DISPATCH else ""
BASE_STUDY = PREVIOUS_COMMON if COMMON_EXCHANGE else LEGACY_STUDY
BASE_ATTACHMENT = PREVIOUS_COMMON_ATTACHMENT if COMMON_EXCHANGE else LEGACY_ATTACHMENT
STUDY = BASE_STUDY.with_name(BASE_STUDY.name + ENTROPY_SUFFIX)
ATTACHMENT = BASE_ATTACHMENT.with_name(BASE_ATTACHMENT.name + ENTROPY_SUFFIX)
if output_dir := os.environ.get("MFG_PAPER_OUTPUT_DIR"):
    destination = (ROOT / output_dir).resolve()
    if not destination.is_relative_to(ROOT):
        raise ValueError("MFG_PAPER_OUTPUT_DIR must be inside the repository")
    STUDY = destination / STUDY.name
    ATTACHMENT = destination / ATTACHMENT.name
P0 = pilot.P0
PV_SHARES = (P0, .05, .075, .10)
RATES = (0, 25, 50, 75, 85, 90, 100)
CHI = cemig.exchange_scale(P0, 25)
CORE = tuple(cemig.paper_cases(dense=True))
EDGES = np.linspace(0, 24, 289)


def core_path(share, pct, root=STUDY):
    group = "reference" if share == P0 else f"growth/pv{100*share:g}pct"
    return root / group / f"pvowner{pct}pct"


def attachment_path(share, rate, root=ATTACHMENT):
    return root / f"pv{100*share:g}pct/attach{rate:g}pct"


def read_summary(path):
    with path.open(newline="") as stream:
        return next(csv.DictReader(stream))


@contextmanager
def campaign_lock(path):
    # Hold the lock only for simultaneous work on one case, or for a full
    # ten-policy derivative cache that would contend for the same system RAM.
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell()==0:
                lock.write(b"0")
                lock.flush()
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError:
                    time.sleep(2)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX)
            yield


def balanced(prior, marginal, masses):
    joint = prior.copy()
    for _ in range(10000):
        joint *= (masses / joint.sum(axis=0))
        joint *= (marginal / joint.sum(axis=1))[:, None]
        if max(abs(joint.sum(axis=0) - masses)) < 2e-15:
            return joint / masses
    raise RuntimeError("Demand-law balancing did not converge")


def laws_for(share, attachment):
    reference = np.loadtxt(STUDY / "initial_distributions.csv", delimiter=",", skiprows=1)
    with (STUDY/"fleet.csv").open(newline="") as stream:
        fleet = list(csv.DictReader(stream))
    mix = np.array([float(row["pv_owner_share"]) for row in fleet])
    capacity = np.array([float(row["pv_kwp"]) for row in fleet])
    laws = reference[:, 1:]
    old_masses = np.r_[1-P0, P0*mix]
    if attachment:
        masses = np.r_[1-share, (share-P0)*mix]
        laws_new = balanced(laws * masses, (1-P0)*laws[:, 0], masses)
        laws = np.column_stack([laws_new[:, 0], laws[:, 1:], laws_new[:, 1:]])
        masses = np.r_[masses[0], P0*mix, masses[1:]]
        capacities = np.r_[0., capacity, capacity]
    else:
        masses = np.r_[1-share, share*mix]
        if share != P0:
            laws = balanced(laws * old_masses, laws @ old_masses, masses)
        capacities = np.r_[0., capacity]
    assert abs(masses @ capacities - share*(pilot.PRIOR_MIX @ pilot.PRIOR_K)) < 1e-13
    assert max(abs(laws@masses-reference[:, 1:]@old_masses)) < 1e-13
    return reference[:, 0], laws, masses, capacities


def reference_power(root=STUDY):
    with (root/"fleet.csv").open(newline="") as stream:
        second_moment = sum(float(row["pv_owner_share"])*float(row["battery_kw"])**2
                            for row in csv.DictReader(stream))
    return float(np.sqrt(second_moment))


def check_exchange(folder, chi, power):
    population = np.loadtxt(folder/"population.csv", delimiter=",", skiprows=1)
    gamma = np.loadtxt(folder/"exchange_weights.csv", delimiter=",")
    active = population[:, 2] > 0
    np.testing.assert_allclose(gamma, np.where(active, chi/power**2, 0.), atol=1e-13, rtol=0)
    return chi/power**2


def write_common_calibration():
    power=reference_power()
    calibration_path=STUDY/"calibration.json"
    calibration=json.loads(calibration_path.read_text())
    calibration["household_exchange"] = dict(model=EXCHANGE_MODEL, reference_power_kw=power,
        exchange_numerator=cemig.EXCHANGE_NUMERATOR, reference_pv_share=P0,
        new_pv_attachment_gamma=CHI/power**2, inactive_gamma=0.,
        anchor_gammas={pct:cemig.exchange_scale(P0,pct)/power**2 for pct in (10,25,50,75,90,95,100)})
    calibration_path.write_text(json.dumps(calibration,indent=2))


def reuse_reference_sensitivity():
    sensitivity = LEGACY_STUDY/"common_exchange_sensitivity"
    if not (sensitivity/"summary.json").exists():
        return
    design=json.loads((sensitivity/"design.json").read_text())
    np.testing.assert_allclose(design["reference_power_kw"], reference_power(), atol=1e-12, rtol=0)
    assert design["household_grids"] == [141,141,1000] and design["operator_steps"] == 288
    for pct in design["battery_ownership_pct"]:
        original = core_path(P0,pct,LEGACY_STUDY)
        target = core_path(P0,pct)
        source = sensitivity/target.name
        if not (target/"baseline/summary.csv").exists():
            shutil.copytree(source/"baseline",target/"baseline",dirs_exist_ok=True)
        for method, worker in (("mfg","households_production"),("vpp","vpp_households")):
            if (target/method/"summary.csv").exists():
                continue
            check_exchange(source/worker, cemig.exchange_scale(P0,pct), reference_power())
            for name in ("population.csv","household_config.csv","initial_distributions.csv","baseline.csv"):
                assert (source/worker/name).read_bytes() == (original/"households_production"/name).read_bytes(), name
            (target/worker).mkdir(exist_ok=True,parents=True)
            for name in ("population.csv","household_config.csv","initial_distributions.csv","baseline.csv",
                         "baseline_full.csv","operator_edges.csv","exchange_weights.csv"):
                shutil.copyfile(source/worker/name,target/worker/name)
            shutil.copytree(source/method,target/method,dirs_exist_ok=True)


def prepare():
    STUDY.mkdir(exist_ok=True, parents=True)
    ATTACHMENT.mkdir(exist_ok=True, parents=True)
    if not (pilot.OUT / "fleet.csv").exists():
        pilot.prepare()
    for name in ("initial_distributions.csv", "fleet.csv", "calibration.json"):
        shutil.copyfile(pilot.OUT / name, STUDY / name)
    if COMMON_EXCHANGE:
        write_common_calibration()
    primary_inputs = LEGACY_STUDY if COMMON_EXCHANGE and (LEGACY_STUDY/"design.json").is_file() else OLD
    attachment_inputs = (LEGACY_ATTACHMENT if COMMON_EXCHANGE and (LEGACY_ATTACHMENT/"design.json").is_file()
                         else OLD_ATTACHMENT)
    for root, old in ((STUDY, primary_inputs), (ATTACHMENT, attachment_inputs)):
        design = json.loads((old/"design.json").read_text())
        design.update(pv_types=10, fleet=str((STUDY/"fleet.csv").relative_to(ROOT)),
                      entropy=DISPATCH_ENTROPY, barrier=BARRIER,
                      initial_law="Ten-type pilot laws and proportional fitting",
                      mean_kwp_per_owner=float(pilot.PRIOR_MIX@pilot.PRIOR_K),
                      battery_energy_kwh_per_kwp=2., battery_power_kw_per_kwp=1.,
                      exchange_model=EXCHANGE_MODEL,
                      exchange_reference_power_kw=reference_power() if COMMON_EXCHANGE else None,
                      exchange_weight_formula="chi / sum(pv_owner_share * battery_kw^2)" if COMMON_EXCHANGE else "chi / battery_kw^2",
                      mfg_price_residual_tolerance=1e-6, mfg_response_gap_tolerance=1e-8,
                      vpp_response_gap_tolerance=1e-6)
        (root/"design.json").write_text(json.dumps(design, indent=2))
    checks=[]
    solar=cemig.paper.loadcsv(pilot.SOLAR/"pvgis_rio_model_ready_gbar.csv")["gbar_kw_per_kwp"]
    reference_grid,reference_laws,reference_shares,_=laws_for(P0,False)
    demand_marginal=reference_laws@reference_shares
    for share in PV_SHARES:
        for attachment in (False, True) if share > P0 else (False,):
            case = attachment_path(share, 0) if attachment else core_path(share, 25)
            table = case.parent/"initial_distributions.csv"
            table.parent.mkdir(exist_ok=True, parents=True)
            grid, laws, masses, capacities = laws_for(share, attachment)
            assert np.array_equal(grid,reference_grid)
            solar_path=solar*(masses@capacities)
            original_path=solar*share*(pilot.PRIOR_MIX@pilot.PRIOR_K)
            profile_error=float(max(abs(solar_path-original_path)))
            assert profile_error<1e-13
            checks.append(dict(pv_share=share,attachment=attachment,capacity_kwp_per_household=float(masses@capacities),
                max_pv_path_error_kw=profile_error,max_demand_marginal_error=float(max(abs(laws@masses-demand_marginal)))))
            np.savetxt(table, np.c_[grid, laws], delimiter=",", comments="",
                       header="demand_kw,"+",".join(f"law_{i}" for i in range(1, laws.shape[1]+1)))
    if COMMON_EXCHANGE and not REFRESH_DISPATCH:
        reuse_reference_sensitivity()
    (STUDY/"calibration_checks.json").write_text(json.dumps(checks,indent=2))


def population(case, share, pct, attachment=False, worker_name="households_production"):
    _, _, masses, capacities = laws_for(share, attachment)
    rows = []
    for index, (mass, kwp) in enumerate(zip(masses, capacities)):
        eligible = index > (10 if attachment else 0)
        uptake = pct/100 if eligible else 0
        rows.extend((weight, kwp, storage, index+1) for weight, storage in
                    ((mass*(1-uptake), 0.), (mass*uptake, 2*kwp)) if weight > 0)
    folder = case/worker_name
    folder.mkdir(exist_ok=True, parents=True)
    np.savetxt(folder/"population.csv", rows, delimiter=",", comments="",
               header="share,pv_kwp,battery_kwh,law_column")
    owner = (share-P0 if attachment else share)*pct/100
    return folder, owner, owner*(pilot.PRIOR_MIX@pilot.PRIOR_K)


def start(case, share, pct, attachment=False, worker_name="households_production",exchange_power_cap_kw=None,
          exchange_reference_power_kw=None):
    folder, owner, power = population(case, share, pct, attachment, worker_name)
    chi = CHI if attachment else cemig.exchange_scale(share, pct)
    worker = Worker(folder, 1., EDGES, pv_share=share, exchange_scale=chi,save_type_results=False,
                    initial_distribution=case.parent/"initial_distributions.csv",exchange_power_cap_kw=exchange_power_cap_kw,
                    exchange_reference_power_kw=exchange_reference_power_kw)
    cohort=np.loadtxt(folder/"population.csv",delimiter=",",skiprows=1)
    active=cohort[:,2]>0
    normalization_power=cohort[active,1]
    if exchange_power_cap_kw is not None:
        normalization_power=np.minimum(normalization_power,exchange_power_cap_kw)
    if exchange_reference_power_kw is not None:
        normalization_power=np.full_like(normalization_power,exchange_reference_power_kw)
    worker.household_response_bound=float(cohort[active,0]@normalization_power**2/chi)
    old = core_path(share, 25, OLD)/"households_production"
    try:
        for name in ("baseline.csv", "baseline_full.csv"):
            np.testing.assert_allclose(
                np.loadtxt(folder/name, delimiter=","), np.loadtxt(old/name, delimiter=","),
                atol=1e-12, rtol=0)
        np.testing.assert_allclose(worker.config, [2*power, power, owner, chi], atol=1e-12, rtol=0)
        if exchange_reference_power_kw is not None:
            check_exchange(folder,chi,exchange_reference_power_kw)
    except BaseException:
        worker.close()
        raise
    return worker


def operator(case, baseline, vpp=False, warm=None, *, entropy=None):
    settings = {"entropy": DISPATCH_ENTROPY if entropy is None else entropy}
    if vpp:
        op = cemig.RetailVPP(n=288, **settings)
        op.centrality_tolerance = 1e-6
        op.balance_tolerance = 1e-13
    else:
        op = cemig.RetailGrowth(n=288, **settings)
    op.cache_path = case/("vpp_warm_cache.npz" if vpp else "dispatch_warm_cache.npz")
    op.retain_sensitivity = False
    op.newton_iteration_limit = 500
    op.native_iteration_limit = 1500
    ref = np.loadtxt(cemig.paper.OUT/"pvowner10pct/households_production/baseline.csv", delimiter=",")
    op.op.reference += op.op.weights[:, None]*op.S*(baseline-ref)
    op.previous = warm
    return op


def warm_point(folder):
    warm = cemig.warm_point(folder)
    if warm is None and (folder/"hull_checkpoint.npz").is_file():
        with np.load(folder/"hull_checkpoint.npz") as source:
            warm = dict(v=source["dispatch_v"], b=source["dispatch_b"])
    return warm


def entropy_seed(case, previous, prefix, maximum_distance, method="mfg"):
    """Transfer a nearby entropy correction as a warm start for a fresh solve."""
    if not REFRESH_DISPATCH or previous.parent.name!=case.name:
        return None
    def rate(folder):
        return float(folder.name[len(prefix):-3])

    previous_group = previous.parent.parent
    neighbors = [p for p in case.parent.glob(f"{prefix}*pct") if p!=case
                 and (p/method/"summary.csv").is_file() and (p/method/"solution.npz").is_file()
                 and (previous_group/p.name/method/"solution.npz").is_file()]
    if not neighbors:
        return None
    neighbor = min(neighbors,key=lambda p:abs(rate(p)-rate(case)))
    if abs(rate(neighbor)-rate(case))>maximum_distance:
        return None
    with np.load(previous/"solution.npz") as old, np.load(neighbor/method/"solution.npz") as new_neighbor, \
         np.load(previous_group/neighbor.name/method/"solution.npz") as old_neighbor:
        field = "signal" if method=="vpp" else "price"
        return tuple(old[k]+new_neighbor[k]-old_neighbor[k] for k in (field,"q"))


def tariff():
    reference = core_path(P0, 25)/"mfg/solution.npz"
    with np.load(reference) as result:
        base, price = result["baseline"], result["price"]
    unshifted = cemig.paper.core.average_saved(cemig.CEMIG[cemig.POSTS], cemig.WINDOW_STARTS, EDGES)
    shift = float((price-unshifted)@base / base.sum())
    shifted = unshifted+shift
    bill = float(price@base/12)
    assert abs(float(shifted@base/12)-bill)<1e-12
    path=STUDY/"matching_checks.json"
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(
        tou_rates_brl_kwh=(cemig.CEMIG+shift).tolist(), mfg_reference_bill_brl=bill,
        energy_weighted_price_brl_kwh=float(price@base/base.sum()), tariff_shift=shift), indent=2))
    tmp.replace(path)
    return shifted


def fast_mfg(worker, op, target, price, demand, maxiter=6):
    """Use a secant approximation of the household derivative as an initializer."""
    identity=np.eye(op.n)
    scale=worker.household_response_bound
    household_slope=scale*identity
    price,demand=price.copy(),demand.copy()
    response=worker.response(price)
    state=op.solve(demand,worker.baseline,sensitivity=False)
    for iteration in range(1,maxiter+2):
        demand_error=response["q"]-demand
        price_error=state["price"]-price
        merit=np.linalg.norm(np.r_[demand_error/scale,price_error])
        if max(abs(price_error))<1e-6:
            actual=op.solve(response["q"],worker.baseline,sensitivity=False)
            residual=float(max(abs(actual["price"]-price)))
            if residual<1e-6:
                fresh=worker.response(actual["price"])
                gap=float(response["local"]-fresh["local"]+
                          op.dt*actual["price"]@(response["q"]-fresh["q"]))
                if -1e-8<gap<1e-8:
                    certificate=dict(converged=True,iterations=iteration,signal_residual=residual,
                        fresh_hjb_gap=max(0.,gap),worker_response_id=response["id"],
                        algorithm="Coupled secant iteration with original-price and fresh-response certification")
                    return response,actual,certificate,price
        if iteration>maxiter:
            break
        action=state["jacobian_action"]
        if action is None:
            old_retain=op.retain_sensitivity
            try:
                op.retain_sensitivity=True
                action=op.solve(demand,worker.baseline)["jacobian_action"]
            finally:
                op.retain_sensitivity=old_retain
        derivative=action(identity)
        step_price=np.linalg.solve(identity+derivative@household_slope,price_error+derivative@demand_error)
        step_demand=demand_error-household_slope@step_price
        incumbent={k:v.copy() for k,v in op.previous.items()}
        for alpha in (1.,.5,.25):
            trial_price=price+alpha*step_price
            trial_q=demand+alpha*step_demand
            try:
                trial_state=op.solve(trial_q,worker.baseline,sensitivity=False)
            except (RuntimeError,ValueError):
                op.previous={k:v.copy() for k,v in incumbent.items()}
                continue
            trial=worker.response(trial_price)
            trial_merit=np.linalg.norm(np.r_[(trial["q"]-trial_q)/scale,trial_state["price"]-trial_price])
            if trial_merit<merit*(1-1e-3*alpha):
                displacement=trial_price-price
                dual=response["q"]-trial["q"]
                old=household_slope@displacement
                if displacement@dual>1e-14 and displacement@old>1e-14:
                    household_slope+=np.outer(dual,dual)/(displacement@dual)-np.outer(old,old)/(displacement@old)
                price,demand,response,state=trial_price,trial_q,trial,trial_state
                np.savez_compressed(target/"coupled_checkpoint.npz",price=price,q=demand,
                                    dispatch_v=op.previous["v"],dispatch_b=op.previous["b"])
                print("MFG SECANT",target.parent.name,iteration,float(trial_merit),flush=True)
                break
            op.previous={k:v.copy() for k,v in incumbent.items()}
        else:
            break
    return None


def fit_mfg(case, worker, op, seed_folder, seed_override=None, *, prefer_secant=False):
    target = case/"mfg"
    target.mkdir(exist_ok=True)
    checkpoint=target/"coupled_checkpoint.npz"
    reference=core_path(P0,25)
    use_secant = prefer_secant or worker.config[2]>=.012
    if not checkpoint.exists():
        with np.load(seed_folder/"solution.npz") as previous:
            price, demand = (previous["price"],previous["q"]) if seed_override is None else seed_override
        if case!=reference and not use_secant:
            history = target/"history.csv"
            if history.exists():
                with history.open() as stream:
                    best=min(csv.DictReader(stream),key=lambda row:float(row["residual"]))
                previous_id=int(best["response_id"])
                previous_price=worker.folder/f"request_{previous_id}.csv.gz"
                if previous_price.is_file():
                    price=np.loadtxt(previous_price,delimiter=",")
            try:
                response, dispatch, certificate=equilibrium(worker,op,"mfg",target,maxiter=5,
                    initial_signal=price,relaxation=1.)
            except (RuntimeError,ValueError) as error:
                if worker.proc.poll() is not None:
                    raise
                print(f"Refining MFG with coupled Newton: {error}",flush=True)
                if (target/"history.csv").exists():
                    with (target/"history.csv").open() as stream:
                        best=min(csv.DictReader(stream),key=lambda row:float(row["residual"]))
                    lead=int(best["response_id"])
                    price=np.loadtxt(worker.folder/f"request_{lead}.csv.gz",delimiter=",")
                    demand=np.loadtxt(worker.folder/f"response_{lead}.csv.gz",delimiter=",")[:,0]
            else:
                np.savez_compressed(target/"dispatch_warm.npz",**op.previous)
                export(case,"mfg",response,dispatch,op,dispatch["price"],*worker.config[:2],certificate)
                return
    else:
        with np.load(checkpoint) as previous:
            price=previous["price"]
            demand=previous["q"] if REFRESH_DISPATCH and "q" in previous else None
        if demand is not None:
            op.previous=warm_point(target) or op.previous
    if demand is not None and (case!=reference or REFRESH_DISPATCH) and use_secant:
        retain=op.retain_sensitivity
        try:
            if REFRESH_DISPATCH:
                op.retain_sensitivity=True
            steps=18 if REFRESH_DISPATCH else 10 if COMMON_EXCHANGE else 6
            fast=fast_mfg(worker,op,target,price,demand,maxiter=steps)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as error:
            if worker.proc.poll() is not None:
                raise
            print(f"Refining the MFG initialization with exact derivatives: {error}",flush=True)
            fast=None
        finally:
            op.retain_sensitivity=retain
        if fast is not None:
            response,dispatch,certificate,signal=fast
            fields={k:dispatch[k] for k in ("hydro","thermal","wind","solar","flow","reservoir")}
            np.savez_compressed(target/"solution.npz",signal=signal,price=dispatch["price"],
                q=response["q"],trajectory=response["trajectory"],full=response["full"],
                baseline=worker.baseline,**fields)
            (target/"summary.json").write_text(json.dumps(certificate,indent=2))
            np.savez_compressed(target/"dispatch_warm.npz",**op.previous)
            export(case,"mfg",response,dispatch,op,dispatch["price"],*worker.config[:2],certificate)
            return
    if op.previous is not None and not checkpoint.exists():
        np.savez_compressed(checkpoint,price=price,q=demand,
                            dispatch_v=op.previous["v"],dispatch_b=op.previous["b"])
    with campaign_lock(STUDY/"household_derivatives.lock"):
        try:
            verify = (case in (reference,core_path(P0,30)) if COMMON_EXCHANGE
                      else case==reference or not (reference/"mfg/newton_derivative_checks.json").exists())
            response, dispatch, certificate = equilibrium_coupled(worker, op, target, price,maxiter=90,
                verify_derivatives=verify,
                derivative_symmetry_tolerance=1e-6)
        except (RuntimeError, ValueError) as error:
            if worker.proc.poll() is not None:
                raise
            print(f"Retrying MFG with dispatch barrier continuation: {error}",flush=True)
            response, dispatch, certificate = equilibrium_continuation(worker,op,target,price)
    np.savez_compressed(target/"dispatch_warm.npz", **op.previous)
    export(case,"mfg",response,dispatch,op,dispatch["price"],*worker.config[:2],certificate)


def fit_tou(case, worker, op, anchor):
    signal = tariff()
    response = worker.response(signal)
    baseline = worker.baseline
    try:
        dispatch = op.solve(response["q"], baseline)
    except (RuntimeError, ValueError):
        from australia_adoption import physical_problem
        reachable, _ = physical_problem(op.op, op.op.household_load(response["q"], baseline))
        if not reachable["feasible"]:
            from tou_feasibility_weight70 import certify
            certify(case, response, signal, op)
            return
        op.previous = warm_point(case/"mfg")
        for fraction in np.linspace(.05, 1., 20):
            dispatch = op.solve(anchor + fraction*(response["q"]-anchor),baseline)
    export_tou(case,worker,op,signal,response,dispatch)


def export_tou(case, worker, op, signal, response, dispatch):
    destination=case/"tou"
    destination.mkdir(exist_ok=True)
    np.savez_compressed(destination/"solution.npz",q=response["q"],price=dispatch["price"],
        **{key:dispatch[key] for key in ("hydro","thermal","wind","solar","flow","reservoir")})
    np.savez_compressed(destination/"dispatch_warm.npz",**op.previous)
    export(case,"tou",response,dispatch,op,signal,*worker.config[:2])


def fit_baseline(case, worker, seed):
    baseline = worker.baseline
    full = np.zeros((1000, 6))
    full[:, 0] = np.loadtxt(worker.folder/"baseline_full.csv", delimiter=",")[:-1]
    with campaign_lock(case.parent/"baseline.lock"):
        for previous in case.parent.glob("*/baseline"):
            if previous.parent==case or not (previous/"summary.csv").is_file():
                continue
            with np.load(previous/"solution.npz") as saved:
                same_load=np.allclose(saved["q"],baseline,rtol=0,atol=1e-12)
            if same_load:
                saved=np.genfromtxt(previous/"trajectory.csv",delimiter=",",names=True)
                if np.allclose(saved["Q"],full[:,0],rtol=0,atol=1e-12):
                    shutil.copytree(previous,case/"baseline",dirs_exist_ok=True)
                    return
        solve_baseline(case, baseline, full, seed)


def solve_baseline(case, baseline, full, seed):
    op = operator(case, baseline, warm=warm_point(seed))
    dispatch = op.solve(baseline, baseline)
    response = dict(q=baseline, full=full, local=0., bellman=0., mass=0.)
    destination = case/"baseline"
    destination.mkdir(exist_ok=True)
    np.savez_compressed(destination/"solution.npz", q=baseline, price=dispatch["price"],
                        **{name:dispatch[name] for name in ("hydro", "thermal", "wind", "solar", "flow", "reservoir")})
    np.savez_compressed(destination/"dispatch_warm.npz", **op.previous)
    export(case, "baseline", response, dispatch, op, dispatch["price"], 0., 0., baseline=baseline)


def fit_benchmarks(case, source, share, pct):
    from bess_common_cost import solve_case

    target = case/"bess"
    target.mkdir(exist_ok=True)
    checkpoint = target/"checkpoint.npz"
    if not checkpoint.is_file():
        with np.load(source/"bess/solution.npz") as saved:
            np.savez_compressed(checkpoint, u=saved["u"])
    solve_case(pct, maxiter=180, solar=100*share, case_dir=case, lp_comparison=False,
               report_price=cemig.retail_price, entropy=DISPATCH_ENTROPY,
               warm=warm_point(target) or warm_point(case/"mfg"))
    if (case/"bmp/summary.csv").is_file():
        return
    folder = case/"households_production"
    baseline = np.loadtxt(folder/"baseline.csv", delimiter=",")
    full = np.loadtxt(folder/"baseline_full.csv", delimiter=",")[:-1]
    capacity, power = np.loadtxt(folder/"household_config.csv", delimiter=",")[:2]
    np.savetxt(case/"baseline_input.csv", np.c_[np.arange(1000)*.024, full], delimiter=",")
    subprocess.run([sys.executable, str(Path(__file__).with_name("solve_bmp_fixed_grid.py")),
                    str(case), str(capacity), str(power)], cwd=ROOT, check=True)
    data = np.genfromtxt(case/"bmp_qp.csv", delimiter=",", names=True)
    p = data["power"]
    local = .08*(p/power)**2 + .003*abs(p)
    full = np.c_[data["Q"], data["B_start"], data["B_end"], p, abs(p), local]
    q = average(data["Q"], data["hour"])
    op = operator(case, baseline, warm=warm_point(case/"mfg"))
    dispatch = op.solve(q, baseline)
    response = dict(q=q, full=full, local=float(.024*local.sum()), bellman=0., mass=0.)
    export(case, "bmp", response, dispatch, op, np.zeros(288), capacity, power)


def initialize_vpp_master(case, source, worker, proposal=None):
    checkpoint = case/"vpp/policy_master.npz"
    if checkpoint.is_file() or not (source/"policy_master.npz").is_file():
        return
    checkpoint.parent.mkdir(exist_ok=True)
    with np.load(source/"policy_master.npz") as prior:
        arrays = dict(prior)
    if proposal is not None and min(max(abs(s-proposal)) for s in arrays["signals"])>1e-8:
        response = worker.response(proposal)
        for name in ("q","full","local"):
            arrays[name] = np.concatenate((arrays[name],np.expand_dims(response[name],axis=0)))
        arrays["signals"] = np.vstack((arrays["signals"],proposal))
        arrays["weights"] = np.r_[arrays["weights"],0.]
    arrays["iteration"] = 0
    np.savez_compressed(checkpoint, **arrays)


def fit_vpp(case, worker, source, pct, *, reuse_pilot=True, entropy=None, bounded_master=False):
    dest = case/"vpp"
    dest.mkdir(exist_ok=True)
    with np.load(source/"solution.npz") as saved:
        seed = saved["signal"].copy()
    seed_source = pilot.OUT/"paper_grid"/case.name/"vpp"
    share = float(worker.config[2])*100/pct
    pilot_exists=(reuse_pilot and not REFRESH_DISPATCH and entropy is None and abs(share-P0)<1e-12
                  and (seed_source/"checked.npz").exists())
    if pilot_exists:
        with np.load(seed_source/"checked.npz") as saved:
            seed = saved["signal"].copy()
    op = operator(case, worker.baseline, vpp=True, warm=warm_point(source), entropy=entropy)
    if not (dest/"checked.npz").exists():
        if pilot_exists:
            with np.load(seed_source/"checked.npz") as saved:
                np.testing.assert_allclose(saved["baseline"],worker.baseline,atol=1e-12,rtol=0)
            original_worker=seed_source.parent/"households_production"
            for filename in ("population.csv","initial_distributions.csv","household_config.csv"):
                skip=0 if filename=="household_config.csv" else 1
                arrays=[np.loadtxt(f/filename,delimiter=",",skiprows=skip) for f in
                        (original_worker,worker.folder)]
                np.testing.assert_allclose(*arrays,atol=1e-13,rtol=0)
            shutil.copyfile(seed_source/"checked.npz",dest/"checked.npz")
            shutil.copyfile(seed_source/"dispatch_warm.npz",dest/"dispatch_warm.npz")
        else:
            proximal=None
            stiff_case=share>.099 and pct==10
            if stiff_case:
                # Bound the stiffness of the search model for the shared-curvature fleet.
                # Acceptance and certification always use the original bill and oracle.
                proximal=(partial(proximal_vpp_policy, curvature_limit=12.)
                          if COMMON_EXCHANGE else proximal_vpp_policy)
            pilot.solve_policies(worker,op,dest,"vpp",seed,141,pct,curvature=share>.099,
                                 reseed=False,proximal=proximal,bounded_master=bounded_master,
                                 retain_recent=16 if REFRESH_DISPATCH and stiff_case else 0,
                                 newton_column=REFRESH_DISPATCH and stiff_case)
            np.savez_compressed(dest/"dispatch_warm.npz",**op.previous)
    with np.load(dest/"checked.npz") as stored:
        solved = dict(stored)
    op.previous = warm_point(dest) or op.previous
    dispatch = op.solve(solved["q"],worker.baseline)
    assert abs(dispatch["physical_cost"]+.003*.024*solved["full"][:,4].sum()-solved["cost"])<1e-8
    derivative = check_gradient(op,solved["q"],worker.baseline,dispatch["signal"],
                                epsilons=.00125 * .5**np.arange(10))
    (dest/"bill_derivative_check.json").write_text(json.dumps(derivative,indent=2))
    response = dict(full=solved["full"],q=solved["q"],local=float(solved["local"]))
    fresh=worker.response(dispatch["signal"])
    gap=float(solved["local"]-fresh["local"]+op.dt*dispatch["signal"]@(solved["q"]-fresh["q"]))
    assert -1e-8<gap<1e-6, gap
    cert = dict(converged=True,fresh_hjb_gap=max(0.,gap),gap_tolerance=1e-6,
                fresh_bellman_error=fresh["bellman"],fresh_mass_error=fresh["mass"],
                global_optimality_claim=False)
    (dest/"summary.json").write_text(json.dumps(cert,indent=2))
    solved.update({key:dispatch[key] for key in ("hydro","thermal","wind","solar","flow","reservoir","signal","price")})
    np.savez_compressed(dest/"solution.npz", **solved)
    export(case,"vpp",response,dispatch,op,dispatch["signal"],*worker.config[:2],cert,baseline=worker.baseline)


def proximal_vpp_policy(worker, op, demand, signal, scale, curvature_limit=100.):
    from vpp_proximal_refine70 import policy_model

    # Use the positive bill curvature to propose an HJB policy. Final columns
    # and the first-order gap are still evaluated at the original retail bill.
    hessian=op.bill_hessian(np.eye(op.n),demand)/op.dt
    eigenvalues,basis=np.linalg.eigh((hessian+hessian.T)/2)
    model_curvature=np.clip(eigenvalues,0.,curvature_limit/scale)
    positive=(basis*model_curvature)@basis.T
    with campaign_lock(STUDY/"household_derivatives.lock"):
        try:
            tolerance=1e-3 if REFRESH_DISPATCH else 2e-7
            response,residual=policy_model(worker,positive,demand,signal,scale,tolerance=tolerance)
        finally:
            if worker.proc.poll() is None:
                worker.release_policy()
    print("VPP PROXIMAL POLICY",residual,flush=True)
    return response


def core_case(share, pct, stage):
    case=core_path(share,pct)
    case.mkdir(parents=True,exist_ok=True)
    if stage==("benchmarks",):
        if REFRESH_DISPATCH and "bess" in cemig.case_methods(share, pct):
            with campaign_lock(case/"benchmarks.lock"):
                fit_benchmarks(case, core_path(share,pct,BASE_STUDY), share, pct)
        return
    with ExitStack() as locks:
        if stage!=("vpp",):
            locks.enter_context(campaign_lock(case/"households.lock"))
        if "vpp" in stage:
            locks.enter_context(campaign_lock(case/"vpp.lock"))
        solve_core_case(share,pct,stage)


def solve_core_case(share, pct, stage):
    target = core_path(share, pct)
    source_root = BASE_STUDY if REFRESH_DISPATCH else LEGACY_STUDY if COMMON_EXCHANGE else OLD
    source = core_path(share, pct, source_root)
    methods = cemig.case_methods(share, pct)
    active = tuple(m for m in methods if m in stage and not (target/m/"summary.csv").exists())
    vpp_only=stage==("vpp",)
    if not active and (vpp_only or (target/"baseline/summary.csv").exists()):
        return
    worker = start(target, share, pct,worker_name="vpp_households" if vpp_only else "households_production",
                   exchange_reference_power_kw=reference_power() if COMMON_EXCHANGE else None)
    try:
        # These methods depend only on aggregate net load and matched storage.
        if REFRESH_DISPATCH and not vpp_only and not (target/"baseline/summary.csv").exists():
            fit_baseline(target, worker, source/"mfg")
        for method in () if vpp_only or REFRESH_DISPATCH else ("baseline", "bess", "bmp"):
            if method in methods and not (target/method/"summary.csv").exists():
                old_cfg = np.loadtxt(source/"households_production/household_config.csv",delimiter=",")
                np.testing.assert_allclose(worker.config[:3],old_cfg[:3],atol=1e-12,rtol=0)
                shutil.copytree(source/method,target/method,dirs_exist_ok=True)
        if "mfg" in active:
            source_mfg = source/"mfg"
            warm = warm_point(source_mfg)
            seed = pilot.OUT/"paper_grid"/target.name/"mfg/checked.npz"
            override = entropy_seed(target,source_mfg,"pvowner",15)
            if share == P0 and seed.exists() and not COMMON_EXCHANGE:
                with np.load(seed) as prior:
                    override = (prior["price"].copy(),prior["q"].copy())
                if (seed.parent/"dispatch_warm.npz").is_file():
                    warm=warm_point(seed.parent)
            fit_mfg(target,worker,operator(target,worker.baseline,warm=warm),source_mfg,override,
                    prefer_secant=REFRESH_DISPATCH or COMMON_EXCHANGE and share>=.10)
        if "tou" in active:
            with np.load(target/"mfg/solution.npz") as current:
                anchor = current["q"]
            warm = warm_point(source/"tou") if REFRESH_DISPATCH else None
            fit_tou(target,worker,operator(target,worker.baseline,warm=warm or warm_point(target/"mfg")),anchor)
        if "vpp" in active:
            vpp_source=source
            if REFRESH_DISPATCH:
                endpoint = BASE_STUDY/"vpp_entropy_sensitivity/double"/target.name
                if share==P0 and (endpoint/"vpp/summary.csv").is_file() and float(
                    read_summary(endpoint/"vpp/summary.csv")["entropy"])==DISPATCH_ENTROPY:
                    vpp_source=endpoint
                old_workers = (vpp_source/"vpp_households", vpp_source/"households_production")
                old_worker = next(p for p in old_workers if (p/"exchange_weights.csv").is_file())
                for filename in ("population.csv", "initial_distributions.csv", "household_config.csv", "exchange_weights.csv"):
                    assert (worker.folder/filename).read_bytes() == (old_worker/filename).read_bytes(), filename
                proposal = entropy_seed(target,source/"vpp","pvowner",10,"vpp") if vpp_source==source else None
                initialize_vpp_master(target, vpp_source/"vpp",worker,
                                      proposal[0] if proposal is not None else None)
            fit_vpp(target,worker,vpp_source/"vpp",pct,reuse_pilot=not COMMON_EXCHANGE,
                    bounded_master=REFRESH_DISPATCH and (pct>=50 or share>=.10))
    finally:
        worker.close()
    print("CORE COMPLETE",share,pct,stage,flush=True)


def attachment_case(share, rate, tou_endpoint=None, dispatch_endpoints=None):
    case = attachment_path(share, rate)
    if (case/"mfg/summary.csv").exists() and (case/"tou/summary.csv").exists():
        return
    worker = start(case, share, rate, attachment=True,
                   exchange_reference_power_kw=reference_power() if COMMON_EXCHANGE else None)
    try:
        if not (case/"baseline/summary.csv").exists():
            if REFRESH_DISPATCH:
                fit_baseline(case,worker,core_path(share,25,BASE_STUDY)/"mfg")
            else:
                shutil.copytree(core_path(share, 25, OLD)/"baseline",case/"baseline",dirs_exist_ok=True)
        if rate == 0:
            for method in ("mfg","tou"):
                shutil.copytree(case/"baseline",case/method,dirs_exist_ok=True)
            return
        seed_study=BASE_ATTACHMENT if REFRESH_DISPATCH else LEGACY_ATTACHMENT if COMMON_EXCHANGE else OLD_ATTACHMENT
        previous=attachment_path(share,rate,seed_study)/"mfg"
        if not (previous/"solution.npz").exists():
            groups=(case.parent,attachment_path(share,rate,seed_study).parent)
            available=[p/"mfg" for group in groups for p in group.glob("attach*pct") if
                       (p/"mfg/solution.npz").exists()]
            previous=min(available,key=lambda p:abs(float(p.parent.name[6:-3])-rate),
                         default=core_path(share,25,OLD)/"mfg")
        op=operator(case,worker.baseline,warm=warm_point(previous))
        if not (case/"mfg/summary.csv").exists():
            override=entropy_seed(case,previous,"attach",25)
            fit_mfg(case,worker,op,previous,override,prefer_secant=REFRESH_DISPATCH)
        if not (case/"tou/summary.csv").exists():
            warm=warm_point(attachment_path(share,rate,seed_study)/"tou") if REFRESH_DISPATCH else None
            op.previous=warm or warm_point(case/"mfg")
            if tou_endpoint is None:
                with np.load(case/"mfg/solution.npz") as current:
                    fit_tou(case,worker,op,current["q"])
            else:
                base=np.zeros((1000,6))
                base[:,0]=np.loadtxt(worker.folder/"baseline_full.csv",delimiter=",")[:-1]
                full=base+rate/100*(tou_endpoint-base)
                q=average(full[:,0],np.arange(1000)*.024)
                signal=tariff()
                response=dict(full=full,q=q,local=float(.024*full[:,5].sum()),bellman=0.,mass=0.)
                if dispatch_endpoints is not None:
                    left,right=dispatch_endpoints
                    alpha=rate/100
                    # Dispatch constraints are affine in q. The endpoint
                    # mixture is an interior feasible warm point at this q.
                    op.previous={key:left[key]+alpha*(right[key]-left[key]) for key in ("v","b")}
                    assert max(abs(op.previous["b"]-op.rhs(q,worker.baseline)))<1e-10
                try:
                    dispatch=op.solve(q,worker.baseline)
                except (ValueError,RuntimeError):
                    with np.load(case/"mfg/solution.npz") as current:
                        anchor=current["q"]
                    fit_tou(case,worker,op,anchor)
                else:
                    export_tou(case,worker,op,signal,response,dispatch)
    finally:
        worker.close()
    print("ATTACHMENT COMPLETE",share,rate,flush=True)


def attachment_study(share):
    group=attachment_path(share,0).parent
    with campaign_lock(group/"attachment.lock"):
        if not (group/"thresholds.json").is_file():
            solve_attachment_thresholds(share)


def solve_attachment_thresholds(share):
    from scipy.optimize import brentq

    for rate in (0,100):
        attachment_case(share,rate)
    full=np.genfromtxt(attachment_path(share,100)/"tou/trajectory.csv",delimiter=",",names=True)
    tou_endpoint=np.column_stack([full[name] for name in
                                  ("Q","B_start","B_end","power","absolute_power","local_penalty")])
    endpoint=attachment_path(share,100)
    dispatch_endpoints=None
    if share<.10 and not (endpoint/"tou/infeasibility.json").exists():
        baseline=np.loadtxt(endpoint/"households_production/baseline.csv",delimiter=",")
        right=warm_point(endpoint/"tou")
        if right is None:
            with np.load(endpoint/"dispatch_warm_cache.npz") as point:
                right=dict(v=point["v"],b=point["b"])
        zero=attachment_path(share,0)
        op=operator(zero,baseline,warm=warm_point(core_path(share,25,OLD)/"mfg"))
        left_file=zero/"dispatch_warm_cache.npz"
        if left_file.exists():
            with np.load(left_file) as point:
                op.previous=dict(v=point["v"],b=point["b"])
        op.solve(baseline,baseline)
        dispatch_endpoints=(op.previous,right)
    for rate in RATES[1:-1]:
        attachment_case(share,rate,tou_endpoint,dispatch_endpoints)
    def load(rate,method):
        trajectory=np.genfromtxt(attachment_path(share,rate)/method/"trajectory.csv",delimiter=",",names=True)
        return average(trajectory["Q"],trajectory["hour"])
    base=np.genfromtxt(core_path(P0,25,OLD)/"baseline/trajectory.csv",delimiter=",",names=True)
    reference=score(average(base["Q"],base["hour"]))["score"]
    def error(rate):
        return score(load(rate,"mfg"))["score"]-reference
    brackets=[]
    for lo,hi in zip(RATES,RATES[1:]):
        if error(lo)<=0 or error(hi)>0:
            continue
        while hi-lo>.5:
            low_error,high_error=error(lo),error(hi)
            estimate=lo+(hi-lo)*low_error/(low_error-high_error)
            middle=float(np.clip(round(2*estimate)/2,lo+.5,hi-.5))
            attachment_case(share,middle,tou_endpoint,dispatch_endpoints)
            if error(middle)>0:
                lo=middle
            else:
                hi=middle
        brackets.append(dict(failing_percent=lo,passing_percent=hi))
    q0,q1=load(0,"tou"),load(100,"tou")
    def residual(a):
        return score(q0+a*(q1-q0))["score"]-reference
    coefs=np.polyfit([0,.5,1],[residual(a) for a in (0,.5,1)],2)
    roots=sorted(float(r.real) for r in np.roots(coefs) if abs(r.imag)<1e-12 and 0<r.real<1)
    edges=[0.,*roots,1.]
    intervals=[[100*lo,100*hi] for lo,hi in zip(edges,edges[1:]) if residual((lo+hi)/2)<=0]
    optimum=float(np.clip(-coefs[1]/(2*coefs[0]),0,1))
    errors=[float(max(abs(load(rate,"tou")-(q0+rate/100*(q1-q0))))) for rate in RATES]
    assert max(errors)<1e-10
    (attachment_path(share,0).parent/"thresholds.json").write_text(json.dumps(dict(
        pv_share=share,mfg_crossings=brackets,tou_passing_intervals_percent=intervals,
        tou_roots_percent=[100*r for r in roots],tou_maximum_affine_error=max(errors),
        optimal_attachment_percent=100*optimum,minimum_pct_reference=100*(reference+residual(optimum))/reference,
        verified_policy_rates=RATES,reference_score=reference),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","mfg","tou","vpp","attachment","core","price_taking","benchmarks"))
    parser.add_argument("--solar",type=float)
    parser.add_argument("--pct",type=int)
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare()
    elif args.stage=="attachment":
        for share in PV_SHARES[1:]:
            if args.solar is None or abs(100*share-args.solar)<1e-9:
                attachment_study(share)
    else:
        cases=[(P0,25)]+[key for key in CORE if key!=(P0,25)]
        for share,pct in cases:
            if args.solar is not None and abs(100*share-args.solar)>1e-9:
                continue
            if args.pct is not None and pct!=args.pct:
                continue
            methods={"core":("mfg","tou","vpp"),"price_taking":("mfg","tou")}
            core_case(share,pct,methods.get(args.stage,(args.stage,)))
