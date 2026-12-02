"""Full-paper recalibration using the independently tested Cemig price scale."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MFG_HOUSEHOLD_THREADS", "3")

import paper_weight70 as paper
from mfg_coupled_newton import equilibrium_coupled
from bess_common_cost import solve_case as solve_bess
from pv_growth import GrowthOperator
from run_all import export
from smooth_dispatch import SmoothOperator
from tou_feasibility_weight70 import certify
from vpp_bill_master import BillOperator

np = paper.np
ROOT = paper.ROOT
PRIOR_CEMIG = ROOT / "results/simulations/paper_cemig_price_20261129"
RESTORE_EXCHANGE_RATIO = os.environ.get("MFG_CEMIG_RESTORED_Q2") == "1"
EXCHANGE_MULTIPLIER = 2.604 if RESTORE_EXCHANGE_RATIO else 1.0
EXCHANGE_FACTOR = paper.FACTOR * EXCHANGE_MULTIPLIER
EXCHANGE_NUMERATOR = paper.SCALE * EXCHANGE_MULTIPLIER
STUDY = (ROOT / "results/simulations/paper_cemig_q2_restored_20261130"
         if RESTORE_EXCHANGE_RATIO else PRIOR_CEMIG)
ATTACHMENT = ROOT / ("results/simulations/new_pv_cemig_q2_restored_20261130"
                     if RESTORE_EXCHANGE_RATIO else "results/simulations/new_pv_cemig_price_20261129")
PILOT = ROOT / "results/simulations/cemig_price_sensitivity_20261128"
CEMIG = np.array([.74827, 1.15142, 1.73379])
WINDOW_STARTS = np.array([0., 5 + 40/60, 7., 17., 18., 21., 22.])
POSTS = np.array([0, 1, 0, 1, 2, 1, 0])
REFERENCE_SHARE = paper.REFERENCE_SHARE
DENSE = list(range(5, 101, 5))


def path_for(share, pct):
    group = STUDY / ("reference" if share == REFERENCE_SHARE else f"growth/pv{100*share:g}pct")
    return group / f"pvowner{pct}pct"


def source_for(share, pct, method):
    source = paper.location(share, pct, method)
    if not (source / "summary.csv").exists() and share == REFERENCE_SHARE:
        return paper.STUDY / f"cost_recovery_5pct/pvowner{pct}pct" / method
    return source


def exchange_scale(share, pct):
    return paper.gamma_config(share, pct) * EXCHANGE_MULTIPLIER


def mapping():
    with np.load(paper.REFERENCE / "pvowner25pct/mfg/solution.npz") as prior:
        reference = prior["price"]
    factor = float(np.ptp(CEMIG) / np.ptp(reference))
    return factor, float(CEMIG[0] - factor * reference.min())


FACTOR, OFFSET = mapping()


def retail_price(dispatch_price):
    return OFFSET + FACTOR * dispatch_price


class RetailPrice:
    """Rescale the payment rule and its derivatives, keeping the dispatch objective."""

    def solve(self, q, baseline, sensitivity=True):
        result = super().solve(q, baseline, sensitivity=sensitivity)
        result["price"] = retail_price(result["price"])
        result["signal"] = retail_price(result["signal"])
        result["bill"] = float(self.dt * result["price"] @ q)
        result["objective"] = FACTOR * result["objective"] + OFFSET * self.dt * q.sum()
        derivative = result["jacobian_action"]
        if derivative is not None:
            result["jacobian_action"] = lambda direction: FACTOR * derivative(direction)
        return result


class RetailReference(RetailPrice, SmoothOperator):
    pass


class RetailGrowth(RetailPrice, GrowthOperator):
    pass


class RetailVPP(RetailPrice, BillOperator):
    def bill_hessian(self, directions, q):
        return FACTOR * super().bill_hessian(directions, q)


def tariff(edges):
    ref = path_for(REFERENCE_SHARE, 25) / "mfg/solution.npz"
    with np.load(ref) as initial:
        q, price = initial["baseline"], initial["price"]
    reference = paper.core.average_saved(CEMIG[POSTS], WINDOW_STARTS, edges)
    shift = float((price - reference) @ q / q.sum())
    shifted = reference + shift
    assert abs((price - shifted) @ q) < 1e-10
    return shifted


def paper_cases(dense=False):
    cases = list(paper.cases())
    if dense:
        cases = list(dict.fromkeys(cases + [(REFERENCE_SHARE, p) for p in DENSE]))
    return cases


def case_methods(share, pct):
    if paper.full_case(share, pct) or (share == REFERENCE_SHARE and pct in DENSE):
        return ("baseline", "mfg", "tou", "vpp", "bess", "bmp")
    return ("baseline", "mfg", "tou") if paper.tou_case(share, pct) else ("baseline", "mfg")


def initialize():
    STUDY.mkdir(parents=True, exist_ok=True)
    ref = STUDY / "reference"
    ref.mkdir(exist_ok=True)
    record = dict(price_factor=FACTOR, price_offset_brl_per_kwh=OFFSET,
        exchange_multiplier=EXCHANGE_MULTIPLIER, exchange_numerator=EXCHANGE_NUMERATOR,
        exchange_weight_factor=EXCHANGE_FACTOR, wear_brl_kwh=.003,
        cemig_b1_green_rates=CEMIG.tolist(), tou_window_starts_hours=WINDOW_STARTS.tolist(),
        tou_matching_rule="Same no-battery net bill under the newly solved reference MFG at 25%",
        comparison="Same regional dispatch, energy and power, initial laws, household penalties and physical BESS objective")
    (STUDY / "design.json").write_text(json.dumps(record, indent=2))
    shutil.copyfile(paper.REFERENCE / "initial_distributions.csv", ref / "initial_distributions.csv")
    for share in paper.SOLARS:
        if share != REFERENCE_SHARE:
            group = path_for(share, 25).parent
            group.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paper.case_dir(share, 25).parent / "initial_distributions.csv", group / "initial_distributions.csv")
    if RESTORE_EXCHANGE_RATIO:
        return
    for pct in (25, 100):
        dest, original = path_for(REFERENCE_SHARE, pct), PILOT / f"pvowner{pct}pct"
        dest.mkdir(exist_ok=True)
        for part in ("mfg", "tou"):
            candidate = original / part
            assert (candidate / "summary.csv").exists()
            if not (dest / part / "summary.csv").exists():
                shutil.copytree(candidate, dest / part, dirs_exist_ok=True)
        worker = dest / "households_production"
        worker.mkdir(exist_ok=True)
        for filename in ("baseline.csv", "baseline_full.csv", "household_config.csv"):
            shutil.copyfile(original / "households_production" / filename, worker / filename)
        ident = json.loads((dest / "mfg/summary.json").read_text())["worker_response_id"]
        for name in ("request", "response", "full_response", "checks"):
            filename = f"{name}_{ident}.csv.gz"
            shutil.copyfile(original / "households_production" / filename, worker / filename)
    print("Certified 25% and 100% pilot cases imported with original oracles.", flush=True)


def warm_point(path):
    for name in ("dispatch_warm.npz", "coupled_checkpoint.npz", "newton_checkpoint.npz", "potential_checkpoint.npz"):
        file = path / name
        if file.exists():
            with np.load(file) as point:
                state = ("v", "b") if "v" in point else ("dispatch_v", "dispatch_b")
                return dict(v=point[state[0]].copy(), b=point[state[1]].copy())
    return None


def start_worker(case, share, pct):
    return paper.Worker(case / "households_production", pct/100, np.linspace(0, 24, 289),
        pv_share=share, initial_distribution=case.parent / "initial_distributions.csv",
        exchange_scale=exchange_scale(share, pct))


def make_operator(case, share, baseline):
    cls = RetailReference if share == REFERENCE_SHARE else RetailGrowth
    op = cls(n=288)
    op.cache_path = case / "dispatch_warm_cache.npz"
    op.retain_sensitivity = False
    op.newton_iteration_limit = 500
    op.native_iteration_limit = 1500
    ref = np.loadtxt(paper.OUT / "pvowner10pct/households_production/baseline.csv", delimiter=",")
    op.op.reference += op.op.weights[:, None] * op.S * (baseline-ref)
    return op


def fit_mfg(share, pct, worker, op, case):
    target = case / "mfg"
    target.mkdir(exist_ok=True)
    source = source_for(share, pct, "mfg")
    with np.load(source / "solution.npz") as previous:
        price = OFFSET + FACTOR * previous["price"]
        q = previous["q"]
        assert max(abs(worker.baseline-previous["baseline"])) < 1e-10
    if not (target / "coupled_checkpoint.npz").exists():
        neighbor_paths = [(abs(other-pct), other, path_for(share, other)/"mfg/solution.npz")
                          for s, other in paper_cases(dense=True) if s == share and other != pct
                          and (path_for(share, other)/"mfg/summary.csv").exists()]
        if neighbor_paths and not RESTORE_EXCHANGE_RATIO:
            _, other, solved = min(neighbor_paths)
            with np.load(solved) as revised, np.load(source_for(share, other, "mfg")/"solution.npz") as original:
                price += (revised["price"] - retail_price(original["price"])) * min(1., pct/other)
        op.previous = warm_point(source)
        if op.previous is not None:
            np.savez_compressed(target / "coupled_checkpoint.npz", price=price, q=q,
                                dispatch_v=op.previous["v"], dispatch_b=op.previous["b"])
    response, state, check = equilibrium_coupled(worker, op, target, price, maxiter=60)
    E, P = worker.config[:2]
    export(case, "mfg", response, state, op, state["price"], E, P, check)
    np.savez_compressed(target / "dispatch_warm.npz", **op.previous)


def fit_tou(worker, op, case):
    price = tariff(op.edges)
    response = worker.response(price)
    op.previous = warm_point(case / "mfg")
    load = op.op.household_load(response["q"], worker.baseline)
    floor = op.op.fixed.sum(axis=0) + op.op.lower.sum(axis=0)
    if np.min(load.sum(axis=0) - floor) < -1e-7:
        certify(case, response, price, op)
        return
    try:
        state = op.solve(response["q"], worker.baseline)
    except (RuntimeError, ValueError):
        from australia_adoption import physical_problem
        reachable, _ = physical_problem(op.op, load)
        if not reachable["feasible"]:
            certify(case, response, price, op)
            return
        # Both endpoint demands are feasible. Recover the smooth solve by
        # walking along intermediate loads from the certified MFG dispatch.
        op.previous = warm_point(case / "mfg")
        with np.load(case / "mfg/solution.npz") as equilibrium:
            first = equilibrium["q"]
        for weight in np.linspace(.05, 1., 20):
            state = op.solve(first + weight*(response["q"]-first), worker.baseline)
    export(case, "tou", response, state, op, price, *worker.config[:2])


def individual_methods(share, pct):
    case = path_for(share, pct)
    case.mkdir(parents=True, exist_ok=True)
    requirements = [m for m in ("mfg", "tou") if m in case_methods(share, pct)]
    if all((case / m / "summary.csv").exists() for m in requirements):
        return
    worker = start_worker(case, share, pct)
    try:
        assert abs(worker.config[3] - exchange_scale(share, pct)) < 1e-12
        op = make_operator(case, share, worker.baseline)
        if not (case / "mfg/summary.csv").exists():
            fit_mfg(share, pct, worker, op, case)
        if "tou" in requirements and not (case / "tou/summary.csv").exists():
            fit_tou(worker, op, case)
    finally:
        worker.close()


def fit_baseline(share, pct):
    case = path_for(share, pct)
    if (case / "baseline/summary.csv").exists():
        return
    folder = case / "households_production"
    baseline = np.loadtxt(folder / "baseline.csv", delimiter=",")
    full = np.zeros((1000, 6))
    full[:, 0] = np.loadtxt(folder / "baseline_full.csv", delimiter=",")[:-1]
    op = make_operator(case, share, baseline)
    op.previous = warm_point(case / "mfg")
    result = op.solve(baseline, baseline)
    response = dict(q=baseline, full=full, local=0., bellman=0., mass=0.)
    export(case, "baseline", response, result, op, result["price"], 0., 0.)


def fit_vpp(share, pct):
    from vpp_hull import main as solve_vpp

    case = path_for(share, pct)
    target = case / "vpp"
    if (target / "adoption_certificate.json").exists():
        return
    if RESTORE_EXCHANGE_RATIO and share == REFERENCE_SHARE and pct in (90, 95, 100):
        tested = ROOT / f"tmp/vpp_q2_restored/pvowner{pct}pct/vpp"
        certificate = tested / "adoption_certificate.json"
        if certificate.exists():
            checked = json.loads(certificate.read_text())
            with np.load(tested / "solution.npz") as solved:
                baseline = np.loadtxt(case / "households_production/baseline.csv", delimiter=",")
                derivative = json.loads((tested / "bill_derivative_check.json").read_text())
                assert checked["passed"] and checked["first_order_gap"] < 1e-8
                assert abs(checked["preference_scale"] - exchange_scale(share, pct)) < 1e-12
                assert np.max(abs(baseline - solved["baseline"])) < 1e-12
                assert derivative["passed"] and derivative["solution_sha256"] == hashlib.sha256(
                    (tested / "solution.npz").read_bytes()).hexdigest()
            shutil.copytree(tested, target, dirs_exist_ok=True)
            return
    probe = case / "vpp_probe_households"
    source = source_for(share, pct, "vpp")
    if not probe.exists():
        with np.load(source / "solution.npz") as prior:
            if not RESTORE_EXCHANGE_RATIO and "policy_signals" in prior and "weights" in prior:
                old = prior["policy_signals"][:, np.argmax(prior["weights"])]
            else:
                old = prior["signal"]
        candidates = [retail_price(old)] if RESTORE_EXCHANGE_RATIO else [old, retail_price(old)]
        neighbors = [(abs(other-pct), other, path_for(share, other))
                     for s, other in paper_cases(dense=True) if s == share and other != pct
                     and (path_for(share, other)/"vpp/adoption_certificate.json").exists()]
        if neighbors and not RESTORE_EXCHANGE_RATIO:
            def signal_offset(folder):
                with (np.load(folder/"vpp/solution.npz") as vpp,
                      np.load(folder/"mfg/solution.npz") as mfg):
                    return vpp["signal"]-mfg["price"]

            with np.load(case/"mfg/solution.npz") as current:
                current_price = current["price"]
            _, other, path = min(neighbors)
            candidates[0] = current_price + signal_offset(path)*min(1., pct/other)
            below = min((row for row in neighbors if row[1] < pct), default=None)
            above = min((row for row in neighbors if row[1] > pct), default=None)
            if below is not None and above is not None:
                weight = (pct-below[1])/(above[1]-below[1])
                offset = (1-weight)*signal_offset(below[2]) + weight*signal_offset(above[2])
                candidates.append(current_price + offset)
        worker = start_worker(case, share, pct)
        try:
            responses = [worker.response(price) for price in candidates]
            probe.mkdir()
            for response in responses:
                for prefix in ("request", "response", "full_response", "checks"):
                    filename = f"{prefix}_{response['id']}.csv.gz"
                    shutil.copyfile(worker.folder / filename, probe / filename)
        finally:
            worker.close()
    previous = sys.argv
    try:
        sys.argv = ["vpp_hull.py", "--solar", format(100*share, ".16g"),
                    "--pct", str(pct), "--case-dir", str(case)]
        def operator_factory(n):
            operator = RetailVPP(n=n)
            operator.cache_path = case / "vpp_warm_cache.npz"
            return operator
        def proximal():
            from vpp_proximal_refine70 import main as polish
            polish(folder=case, study=STUDY, operator_factory=operator_factory,
                   ownership=pct, share=share, iterations=40, exchange_scale=exchange_scale(share, pct),
                   certified_finalize=lambda: solve_vpp(operator_factory=operator_factory,
                       use_neighbor_seeding=False, max_iterations=6))
        history = target/"hull_history.csv"
        gaps = []
        if history.exists():
            with history.open(newline="") as stream:
                gaps = [float(row["gap"]) for row in csv.DictReader(stream)]
        iterations = len(gaps)
        short_hull = share == .1 or (share == REFERENCE_SHARE and pct >= 80)
        hull_budget = 32 if short_hull else 200
        slow_gap = short_hull and iterations >= 20 and min(gaps[-8:]) >= min(gaps[:-8])
        use_proximal = (share == .1 and pct == 10) or iterations >= hull_budget or slow_gap
        seed_options = {}
        seed_checkpoint = source / "hull_checkpoint.npz"
        if RESTORE_EXCHANGE_RATIO and not iterations and seed_checkpoint.exists():
            with np.load(seed_checkpoint) as checkpoint:
                seed_options = dict(initial_policy_dir=probe, initial_dispatch=dict(
                    v=checkpoint["dispatch_v"].copy(), b=checkpoint["dispatch_b"].copy()))
        if (target/"hull_checkpoint.npz").exists() and use_proximal:
            proximal()
        else:
            try:
                solve_vpp(operator_factory=operator_factory, use_neighbor_seeding=False,
                          max_iterations=hull_budget - iterations if short_hull else None, **seed_options)
            except RuntimeError as error:
                if "did not meet the original gap tolerance" not in str(error):
                    raise
                proximal()
    finally:
        sys.argv = previous


def fit_benchmarks(share, pct):
    case = path_for(share, pct)
    if RESTORE_EXCHANGE_RATIO:
        old_group = "reference" if share == REFERENCE_SHARE else f"growth/pv{100*share:g}pct"
        prior = PRIOR_CEMIG / old_group / case.name
        proof = json.loads((prior / "benchmarks_refreshed.json").read_text())
        assert proof["passed"]
        for name in ("baseline_full.csv", "household_config.csv"):
            previous = np.loadtxt(prior / "households_production" / name, delimiter=",")
            current = np.loadtxt(case / "households_production" / name, delimiter=",")
            if name == "household_config.csv":
                previous, current = previous[:3], current[:3]
            np.testing.assert_allclose(current, previous, atol=1e-12, rtol=0)
        for method in ("bess", "bmp"):
            assert hashlib.sha256((prior / method / "trajectory.csv").read_bytes()).hexdigest() == (
                proof[method + "_trajectory_sha256"])
            shutil.copytree(prior / method, case / method, dirs_exist_ok=True)
        shutil.copyfile(prior / "bmp_qp_diagnostics.json", case / "bmp_qp_diagnostics.json")
        shutil.copyfile(prior / "bmp_qp.csv", case / "bmp_qp.csv")
        return str(prior.relative_to(ROOT))
    target = case / "bess"
    target.mkdir(exist_ok=True)
    checkpoint = target / "checkpoint.npz"
    if not checkpoint.exists():
        with np.load(source_for(share, pct, "bess") / "solution.npz") as previous:
            np.savez_compressed(checkpoint, u=previous["u"])
    solve_bess(pct, solar=100*share, case_dir=case, lp_comparison=False, report_price=retail_price)
    certificate_path = target/"certificate.json"
    certificate = json.loads(certificate_path.read_text())
    if not certificate.get("report_price_transformed"):
        for filename, field in (("trajectory.csv", "market_price"), ("dispatch.csv", "price")):
            path = target/filename
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                row[field] = retail_price(float(row[field]))
            paper.savecsv(path, rows)
        path = target/"solution.npz"
        with np.load(path) as prior:
            data = dict(prior)
        data["price"] = retail_price(data["price"])
        np.savez_compressed(path, **data)
        certificate["report_price_transformed"] = True
        certificate_path.write_text(json.dumps(certificate, indent=2))
    if (case / "bmp/summary.csv").exists():
        return
    folder = case / "households_production"
    baseline = np.loadtxt(folder / "baseline.csv", delimiter=",")
    full = np.loadtxt(folder / "baseline_full.csv", delimiter=",")[:-1]
    capacity, power, _, _ = np.loadtxt(folder / "household_config.csv", delimiter=",")
    np.savetxt(case / "baseline_input.csv", np.c_[np.arange(1000)*.024, full], delimiter=",")
    subprocess.run([sys.executable, str(Path(__file__).with_name("solve_bmp_fixed_grid.py")),
                    str(case), str(capacity), str(power)], cwd=ROOT, check=True)
    data = paper.loadcsv(case / "bmp_qp.csv")
    p = data["power"]
    local = .08*(p/power)**2 + .003*abs(p)
    full = np.c_[data["Q"], data["B_start"], data["B_end"], p, abs(p), local]
    q = paper.core.average_saved(data["Q"], data["hour"], np.linspace(0, 24, 289))
    op = make_operator(case, share, baseline)
    op.previous = warm_point(case / "mfg")
    dispatch = op.solve(q, baseline)
    response = dict(q=q, full=full, local=float(.024*local.sum()), bellman=0., mass=0.)
    export(case, "bmp", response, dispatch, op, np.zeros(288), capacity, power)


def coordinated_methods(share, pct):
    individual_methods(share, pct)
    fit_baseline(share, pct)
    if "vpp" in case_methods(share, pct):
        fit_vpp(share, pct)
        benchmark_source = fit_benchmarks(share, pct)
        certificates = {}
        for method in ("bess", "bmp"):
            certificates[method + "_trajectory_sha256"] = hashlib.sha256(
                (path_for(share, pct) / method / "trajectory.csv").read_bytes()).hexdigest()
        if benchmark_source:
            certificates["reused_from"] = benchmark_source
        (path_for(share, pct) / "benchmarks_refreshed.json").write_text(
            json.dumps(dict(passed=True, **certificates), indent=2))
    (path_for(share, pct) / "weight70_complete.json").write_text(json.dumps(dict(passed=True,
        pv_share=share, battery_ownership=pct, exchange_scale=exchange_scale(share, pct))))


def attachment_cases(share):
    import new_pv_battery_threshold as attachment

    old_experiment = attachment.EXPERIMENT
    attachment.EXPERIMENT = ATTACHMENT
    attachment.CHI = exchange_scale(REFERENCE_SHARE, 25)
    attachment.FACTOR = EXCHANGE_FACTOR
    attachment.tou_tariff = tariff
    attachment.GrowthOperator = RetailGrowth

    def location(solar, ownership, method):
        revised = path_for(solar, ownership) / method
        return revised if (revised / "summary.csv").exists() else source_for(solar, ownership, method)

    def coupled(worker, operator, method, dest, *, initial_signal, **unused):
        prior = old_experiment / dest.relative_to(ATTACHMENT)
        seed = np.asarray(initial_signal)
        if (prior / "solution.npz").exists() and not (dest / "coupled_checkpoint.npz").exists():
            dest.mkdir(parents=True, exist_ok=True)
            with np.load(prior / "solution.npz") as original:
                seed = OFFSET + FACTOR * original["price"]
                demand = original["q"]
            point = warm_point(prior) if RESTORE_EXCHANGE_RATIO else None
            if point is None:
                point = operator.previous
            if point is not None:
                np.savez_compressed(dest / "coupled_checkpoint.npz", price=seed, q=demand,
                                    dispatch_v=point["v"], dispatch_b=point["b"])
        elif not np.all(np.isfinite(seed)):
            raise ValueError("Attachment initializer has invalid prices")
        return equilibrium_coupled(worker, operator, dest, seed, maxiter=60)

    attachment.location = location
    attachment.equilibrium = coupled
    attachment.initialize()
    try:
        original_cases = old_experiment / f"pv{100*share:g}pct"
        original_rates = {float(p.name[6:-3]) for p in original_cases.glob("attach*pct")
                          if (p / "complete.json").exists()}
        for rate in sorted(original_rates | set(attachment.POLICY_RATES)):
            attachment.solve(share, rate)
        attachment.refine(share)
    finally:
        for worker in attachment._WORKERS.values():
            worker.close()


def run_queue(stage, tasks, workers):
    logs = STUDY / "logs"
    logs.mkdir(exist_ok=True)
    outcomes = {}
    def task(key):
        share, pct = key
        path = logs / f"{stage}_pv{100*share:g}_battery{pct}.log"
        with path.open("a", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", __file__, stage,
                "--solar", format(100*share, ".16g"), "--pct", str(pct)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        return key, result.returncode
    with ThreadPoolExecutor(max_workers=workers) as queue:
        futures = [queue.submit(task, key) for key in tasks]
        for done in as_completed(futures):
            (share, pct), code = done.result()
            outcomes[f"{100*share:g}/{pct}"] = code
            (STUDY / f"{stage}_status.json").write_text(json.dumps(outcomes, indent=2))
            print(stage, share, pct, code, len(outcomes), "/", len(tasks), flush=True)
    if any(outcomes.values()):
        raise RuntimeError(f"{stage} failures: {outcomes}")


@contextmanager
def solve_slot():
    # Sparse dispatch Hessians, native linear solvers and Julia household
    # response arrays may all be live at the same time in a single case.
    # The lock is per campaign and released automatically if a process exits.
    with (STUDY/"dispatch_memory.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            print("Waiting for dispatch memory slot", flush=True)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(3)
            try:
                print("Dispatch memory slot acquired", flush=True)
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["initialize", "individual", "coordinated", "attachment"])
    parser.add_argument("--solar", type=float)
    parser.add_argument("--pct", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    # Only one case holds the memory slot. Its Julia stencil may use the rest
    # of the available CPU capacity without overlapping a second dispatch.
    threads = max(1, min(6, (os.cpu_count() or 2) - 2))
    os.environ["MFG_HOUSEHOLD_THREADS"] = os.environ.get("MFG_CEMIG_THREADS", str(threads))
    if args.stage == "initialize":
        initialize()
    elif args.solar is not None:
        share = next(s for s in paper.SOLARS if abs(100*s-args.solar) < 1e-10)
        with solve_slot():
            if args.stage == "attachment":
                attachment_cases(share)
            else:
                action = individual_methods if args.stage == "individual" else coordinated_methods
                action(share, args.pct)
    elif args.stage == "attachment":
        for share in (.05, .075, .10):
            with solve_slot():
                attachment_cases(share)
    else:
        cases = paper_cases(dense=True)
        priority = [(REFERENCE_SHARE, p) for p in ((25, 100, 10, 50, 75, 5, 15)
                    if args.stage == "coordinated" else (10, 50, 75, 5, 15))]
        run_queue(args.stage, priority + [k for k in cases if k not in priority], args.workers)


if __name__ == "__main__":
    main()
