"""Read-only-source experiments on sharp full-ownership VPP demand ramps."""
import os
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(name, "1")
os.environ.setdefault("MFG_HOUSEHOLD_THREADS", "2")
from run_fixed_gamma_sweep import ROOT, REFERENCE, REFERENCE_SHARE, STUDY as FIXED, digest
from vpp_bill_master import BillOperator
from campaign import Worker, savecsv
from reporting import average, terms
import numpy as np
import argparse
import json
import shutil
import gc

OUT = ROOT / "results/diagnostics/vpp_ramps_20261111"
CASES = {
    "current_vpp100": (REFERENCE / "pvowner100pct", "vpp"),
    "current_vpp75": (REFERENCE / "pvowner75pct", "vpp"),
    "current_mfg100": (REFERENCE / "pvowner100pct", "mfg"),
    "fixed_vpp100": (FIXED / "pvowner100pct", "vpp"),
    "fixed_vpp75": (FIXED / "pvowner75pct", "vpp"),
}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_case(name):
    folder, method = CASES[name]
    sol = dict(np.load(folder / method / "solution.npz"))
    raw = next(__import__("csv").DictReader((folder / method / "summary.csv").open()))
    summary = {k: v if k in ["method", "converged"] else float(v) for k, v in raw.items()}
    baseline = np.loadtxt(folder / "households_production/baseline.csv", delimiter=",")
    return folder, method, sol, summary, baseline


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {}
    for folder, method in CASES.values():
        for name in ["solution.npz", "summary.csv", "summary.json"]:
            path = folder / method / name
            protected[str(path.relative_to(ROOT))] = digest(path)
    for path in [ROOT / "paper/main.tex", ROOT / "poster2/main.tex", ROOT / "poster2/main.pdf"]:
        protected[str(path.relative_to(ROOT))] = digest(path)
    manifest = OUT / "protected_hashes.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == protected
    else:
        save_json(manifest, protected)
    sources = OUT / "source_snapshot"
    sources.mkdir(exist_ok=True)
    for path in [__file__, ROOT / "model_extensions/ons_operator_production/smooth_dispatch.py",
                 ROOT / "model_extensions/ons_operator_production/refine_vpp_ramp_case.py",
                 ROOT / "model_extensions/ons_operator_production/analyze_vpp_ramps.py",
                 ROOT / "model_extensions/ons_operator_production/household_worker.jl",
                 ROOT / "model_extensions/ons_operator_production/vpp_bill_master.py"]:
        path = __import__("pathlib").Path(path)
        version = sources / digest(path)[:16]
        version.mkdir(exist_ok=True)
        shutil.copy2(path, version / path.name)


def inspection():
    metrics, jumps = [], []
    arrays = {}
    for name in CASES:
        folder, method, sol, summary, baseline = load_case(name)
        q = sol["q"]
        a = np.genfromtxt(folder / method / "trajectory.csv", delimiter=",", names=True)
        power = average(a["power"], a["hour"])
        arrays[name] = dict(q=q, price=sol["price"], signal=sol["signal"], power=power)
        delta = np.diff(q)
        metrics.append(dict(case=name, **terms(q, baseline),
                            objective=summary["collective_bill_objective"],
                            common_cost=summary["common_cost"],
                            signal_min=float(min(sol["signal"])), signal_max=float(max(sol["signal"])),
                            price_min=float(min(sol["price"])), price_max=float(max(sol["price"]))))
        for j in np.argsort(abs(delta))[-12:][::-1]:
            i = int(j + 1)
            jumps.append(dict(case=name, interval=i, hour=i/12, jump_kw=float(delta[j]),
                              q_before=float(q[j]), q_after=float(q[i]),
                              baseline_jump=float(baseline[i]-baseline[j]),
                              power_before=float(power[j]), power_after=float(power[i]),
                              price_before=float(sol["price"][j]), price_after=float(sol["price"][i]),
                              signal_before=float(sol["signal"][j]), signal_after=float(sol["signal"][i])))
    savecsv(OUT / "metrics.csv", metrics)
    savecsv(OUT / "largest_jumps.csv", jumps)
    save_json(OUT / "inspection.json", dict(metrics=metrics, largest_jumps=jumps))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), layout="constrained")
    time = np.arange(288)/12
    for col, key in enumerate(["current_vpp100", "fixed_vpp100"]):
        v = arrays[key]; m = arrays["current_mfg100"]
        axes[0, col].plot(time, v["q"], label="VPP", color="#0072b2")
        axes[0, col].plot(time, m["q"], label="Current MFG", color="#d55e00", ls="--")
        axes[0, col].set(title=key.replace("_", " "), ylabel="Net demand (kW/household)")
        axes[1, col].plot(time, v["power"], color="#0072b2")
        axes[1, col].plot(time, m["power"], color="#d55e00", ls="--")
        axes[1, col].set(ylabel="Battery power (kW/household)")
        axes[2, col].plot(time, v["price"], label="VPP settlement price", color="#0072b2")
        axes[2, col].plot(time, m["price"], label="MFG settlement price", color="#d55e00", ls="--")
        axes[2, col].set(ylabel="Settlement price (R$/kWh)")
        axes[3, col].plot(time, v["signal"], label="VPP bill gradient", color="#0072b2")
        axes[3, col].plot(time, v["price"], label="VPP settlement price", color="#777777", ls="--")
        axes[3, col].set(ylabel="Marginal signal (R$/kWh)", xlabel="Hour")
    for ax in axes.flat:
        ax.set(xlim=(17.5, 22.5)); ax.grid(alpha=.2)
    for row in [0, 2, 3]: axes[row, 0].legend(fontsize=8)
    fig.suptitle("Full battery ownership: VPP demand, power and price-impact incentive")
    for ext in ["png", "svg"]: fig.savefig(OUT / f"ramp_mechanism.{ext}", dpi=170)
    plt.close(fig)
    for item in jumps:
        if item["case"] == "current_vpp100": print("LARGEST CURRENT VPP JUMP", item, flush=True)


def initialize(name, tolerance=1e-6):
    folder, method, sol, summary, baseline = load_case(name)
    op = BillOperator(n=288)
    op.retain_sensitivity = True
    op.centrality_tolerance = tolerance
    op.balance_tolerance = 1e-13
    op.newton_iteration_limit = 160
    checkpoint = folder / method / "hull_checkpoint.npz"
    if not checkpoint.exists(): checkpoint = folder / method / "potential_checkpoint.npz"
    if checkpoint.exists():
        cp = dict(np.load(checkpoint))
        if "dispatch_v" in cp: op.previous = dict(v=cp["dispatch_v"], b=cp["dispatch_b"])
        elif "v" in cp: op.previous = dict(v=cp["v"], b=cp["b"])
    return op, sol, summary, baseline


def constraint_trace(op, q):
    """Largest curvature contributions and physical slack at sharp intervals."""
    inv, solve = op.cost_factor
    dual = solve(op.D@q)
    dz = inv * np.asarray(op.A.T@dual).ravel()
    v = op.previous["v"]
    _, _, h = op.objective(v, op.barrier)
    fvars = op.keep[op.free]
    lookup = {}
    for kind, idx in [("hydro", op.op.h), ("thermal", op.op.g), ("wind", op.op.w),
                      ("solar", op.op.s), ("reserve", op.op.reserve), ("flow", op.op.flow)]:
        for unit in range(len(idx)):
            for t, full_index in enumerate(idx[unit]): lookup[int(full_index)] = (kind, unit, t)
    largest = np.argsort(abs(np.diff(q)))[-4:][::-1]+1
    rows = []
    for t in largest:
        e = np.zeros(op.n); e[int(t)] = 1.
        response = inv * np.asarray(op.A.T@solve(op.D@e)).ravel()
        contribution = h*dz*response/op.dt
        # This energy decomposition sums to the price-impact signal at t.
        assert abs(sum(contribution) - (op.D[:, int(t)].T@dual).item()/op.dt) < 1e-6
        for index in np.argsort(abs(contribution))[-10:][::-1]:
            j = int(index)
            if j < len(fvars):
                kind, unit, interval = lookup[int(fvars[j])]
                detail = dict(kind=kind, unit=unit, hour=interval/12,
                              coordinate=float(v[j]), distance_to_bound=float(min(v[j], 1-v[j])))
            elif j < op.nv:
                detail = dict(kind="water_energy", unit=j-len(fvars), hour=-1.,
                              coordinate=float(v[j]), distance_to_bound=float(min(v[j], 1-v[j])))
            else:
                s = j-op.nv; urow = int(op.urows[s])
                detail = dict(kind=str(op.op.labels[urow]), unit=urow, hour=-1.,
                              coordinate=float(v[j]), physical_slack=float(v[j]*op.uscale[s]))
            rows.append(dict(ramp_hour=float(t/12), signed_curvature_contribution=float(contribution[j]), **detail))
    return rows


def strict(name):
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    if (dest / "strict.json").exists(): return
    op, sol, summary, baseline = initialize(name, 1e-6)
    q = sol["q"]
    production = op.solve(q, baseline)
    op.centrality_tolerance = 1e-8
    op.newton_iteration_limit = 12
    tightening = dict(target_relative_correction=1e-8, attained=True)
    try:
        strict = op.solve(q, baseline)
    except RuntimeError as error:
        # Report a floating-point floor honestly; retain its final iterate for
        # independent sensitivity comparisons, without changing the model.
        frame = error.__traceback__
        while frame.tb_next is not None: frame = frame.tb_next
        state = frame.tb_frame.f_locals
        assert "relative_step" in state and "v" in state, str(error)
        tightening.update(attained=False, reason=str(error),
                          final_relative_correction=float(state["relative_step"]))
        op.previous = dict(v=state["v"].copy(), b=state["b"].copy())
        del frame, state
        op.centrality_tolerance = 1e-6
        strict = op.solve(q, baseline)
    op.newton_iteration_limit = 160
    changes = dict(price_max_abs=float(max(abs(strict["price"]-sol["price"]))),
                   signal_max_abs=float(max(abs(strict["signal"]-sol["signal"]))),
                   bill_abs=float(abs(strict["bill"]-op.dt*sol["price"]@q)))
    np.savez_compressed(dest / "strict_dispatch.npz", v=op.previous["v"], b=op.previous["b"],
                        price=strict["price"], signal=strict["signal"], q=q)
    traces = constraint_trace(op, q)
    save_json(dest / "curvature_trace.json", traces)
    checks = []
    for i in (np.argsort(abs(np.diff(q)))[-2:]+1):
        direction = np.zeros(op.n); direction[int(i)] = 1.; direction[int(i)-1] = -1.
        analytic = float(op.dt*strict["signal"]@direction)
        for eps in [1e-4, 2e-5, 4e-6]:
            plus = op.solve(q+eps*direction, baseline)["bill"]
            minus = op.solve(q-eps*direction, baseline)["bill"]
            fd = (plus-minus)/(2*eps)
            checks.append(dict(ramp_hour=float(i/12), epsilon=eps, analytic=analytic,
                               finite_difference=float(fd), absolute_error=float(abs(fd-analytic))))
    result = dict(case=name, production_centrality=production["relative_newton_correction"],
                  strict_centrality=strict["relative_newton_correction"],
                  strict_balance=strict["balance_error"], strict_stationarity=strict["stationarity"],
                  tolerance_tightening=tightening,
                  saved_result_changes=changes, localized_derivative_checks=checks)
    save_json(dest / "strict.json", result)
    print("STRICT VALIDATION", result, flush=True)


def policy_mix(name):
    """Random assignment of complete VPP/MFG policies is a feasible intervention."""
    dest = OUT / name; dest.mkdir(exist_ok=True)
    if (dest / "policy_mixture.csv").exists(): return
    op, sol, summary, baseline = initialize(name)
    strict_cp = dict(np.load(dest / "strict_dispatch.npz"))
    op.previous = dict(v=strict_cp["v"], b=strict_cp["b"])
    _, _, mfg, msummary, _ = load_case("current_mfg100")
    gamma_ratio = 4. if name.startswith("fixed") else 1.
    mlocal = msummary["throughput_cost"] + gamma_ratio*(msummary["local_penalty"]-msummary["throughput_cost"])
    rows = []
    original_q = sol["q"]
    for alpha in [0., .05, .2, 1.]:
        q = (1-alpha)*original_q + alpha*mfg["q"]
        local = (1-alpha)*summary["local_penalty"] + alpha*mlocal
        d = op.solve(q, baseline)
        row = dict(mfg_policy_fraction=alpha, bill=d["bill"], local_cost=local,
                   objective=d["bill"]+local, **terms(q, baseline))
        if rows: row["objective_change"] = row["objective"]-rows[0]["objective"]
        else: row["objective_change"] = 0.
        rows.append(row)
        savecsv(dest / "policy_mixture_progress.csv", rows)
        print("FEASIBLE SMOOTHING", name, row, flush=True)
    savecsv(dest / "policy_mixture.csv", rows)


def geometry():
    dest = OUT / "current_vpp100"
    if (dest / "geometry.json").exists(): return
    op, sol, summary, baseline = initialize("current_vpp100")
    cp = np.load(dest / "strict_dispatch.npz")
    op.previous = dict(v=cp["v"], b=cp["b"])
    q = sol["q"]
    d = op.solve(q, baseline)
    bill_hessian = op.bill_hessian(np.eye(288), q)
    price_hessian = op.dt*d["jacobian_action"](np.eye(288))
    bill_eigenvalues = np.linalg.eigvalsh(bill_hessian)
    potential_eigenvalues = np.linalg.eigvalsh((price_hessian+price_hessian.T)/2)
    np.savez_compressed(dest / "objective_curvature.npz", bill_hessian=bill_hessian,
                        potential_hessian=price_hessian, q=q, price=d["price"], signal=d["signal"])
    inv, solve = op.cost_factor
    dz = inv*np.asarray(op.A.T@solve(op.D@q)).ravel()
    v = op.previous["v"]
    _, _, h = op.objective(v, op.barrier)
    physical = np.r_[op.width**2*op.quad, np.zeros(op.ns)]
    entropy = np.zeros_like(h)
    ids = np.flatnonzero(op.active_entropy)
    x = op.lo+op.width*v[:op.nv]
    entropy[ids] = op.entropy*op.entweight[ids]*op.width[ids]**2*(1/x[ids]+1/(op.entcap[ids]-x[ids]))
    barrier = h-physical-entropy
    rows = []
    for i in [223, 224, 247, 248, 251, 252, 253]:
        e = np.zeros(288); e[i] = 1.
        response = inv*np.asarray(op.A.T@solve(op.D@e)).ravel()
        components = {label: float(component@(dz*response)/op.dt)
                      for label, component in [("physical_curvature", physical), ("entropy_curvature", entropy),
                                               ("barrier_curvature", barrier)]}
        r = np.vstack([d["hydro"], d["thermal"]])
        cap_change = float(np.sum(op.op.caps[:, i]-op.op.caps[:, i-1]))
        rows.append(dict(hour=i/12, q=float(q[i]), price=float(d["price"][i]), signal=float(d["signal"][i]),
                         price_impact_wedge=float(d["signal"][i]-d["price"][i]),
                         bill_own_curvature=float(bill_hessian[i,i]),
                         potential_own_curvature=float(price_hessian[i,i]),
                         total_capacity_change_gw=cap_change, **components))
    result = dict(bill_hessian_min_eigenvalue=float(bill_eigenvalues[0]),
                  bill_hessian_max_eigenvalue=float(bill_eigenvalues[-1]),
                  bill_negative_eigenvalues=int(sum(bill_eigenvalues < -1e-8)),
                  potential_hessian_min_eigenvalue=float(potential_eigenvalues[0]),
                  potential_hessian_max_eigenvalue=float(potential_eigenvalues[-1]),
                  intervals=rows)
    save_json(dest / "geometry.json", result)
    print("OBJECTIVE GEOMETRY", result, flush=True)


def replay(name, nb, nd, intervals):
    """Fixed-signal response audit; not a newly solved equilibrium."""
    key = f"replay_nb{nb}_nd{nd}_nt{intervals}"
    dest = OUT / name / key
    if (dest / "result.json").exists(): return
    folder, method, sol, summary, baseline = load_case(name)
    signal = np.load(OUT / name / "strict_dispatch.npz")["signal"] if method == "vpp" else sol["price"]
    gamma = float(np.loadtxt(folder / "households_production/household_config.csv", delimiter=",")[3])
    worker = None
    try:
        worker = Worker(dest, 1., np.linspace(0, 24, 289), nb=nb, nd=nd, nt=intervals+1,
                        pv_share=REFERENCE_SHARE, initial_distribution=REFERENCE / "initial_distributions.csv",
                        exchange_scale=gamma)
        result = worker.response(signal)
        base = worker.baseline
        dq = result["q"]-sol["q"]
        dp = (result["q"]-base)-(sol["q"]-baseline)
        gap = summary["local_penalty"]-result["local"]+(1/12)*signal@(sol["q"]-result["q"])
        saved = dict(case=name, fixed_signal_only=True, nb=nb, nd=nd, household_intervals=intervals,
                     gamma_scale=gamma, q_rmse=float(np.sqrt(np.mean(dq*dq))),
                     q_max_abs_difference=float(max(abs(dq))), local=result["local"],
                     bellman=result["bellman"], mass=result["mass"], soc=result["soc"],
                     elapsed_seconds=result["seconds"],
                     same_discrete_model=(nb == 141 and nd == 141 and intervals == 1000),
                     saved_vs_replay_linearized_cost_difference=float(gap),
                     battery_power_rmse=float(np.sqrt(np.mean(dp*dp))),
                     battery_power_max_abs_difference=float(max(abs(dp))),
                     **terms(result["q"], base))
        np.savez_compressed(dest / "response.npz", q=result["q"], full=result["full"],
                            signal=signal, baseline=base)
        save_json(dest / "result.json", saved)
        print("FIXED SIGNAL REPLAY", saved, flush=True)
    finally:
        if worker: worker.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inspect", "strict", "mix", "replay", "household_audit", "geometry"])
    parser.add_argument("--case", choices=list(CASES), default="current_vpp100")
    parser.add_argument("--nb", type=int, default=141)
    parser.add_argument("--nd", type=int, default=141)
    parser.add_argument("--intervals", type=int, default=1000)
    args = parser.parse_args()
    prepare()
    if args.stage == "inspect": inspection()
    elif args.stage == "strict": strict(args.case)
    elif args.stage == "mix": policy_mix(args.case)
    elif args.stage == "geometry": geometry()
    elif args.stage == "household_audit":
        for name, nb, nd, intervals in [
                ("current_vpp100", 141, 141, 1000),
                ("current_vpp100", 141, 141, 1440),
                ("current_vpp100", 141, 141, 2000),
                ("current_vpp100", 201, 201, 1000),
                ("current_vpp100", 201, 201, 2000),
                ("current_mfg100", 141, 141, 1000),
                ("current_mfg100", 201, 201, 2000)]:
            replay(name, nb, nd, intervals)
            gc.collect()
    else: replay(args.case, args.nb, args.nd, args.intervals)


if __name__ == "__main__": main()
