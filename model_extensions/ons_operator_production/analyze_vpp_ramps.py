"""Validate and summarize the VPP ramp investigation without changing paper data."""
from diagnose_vpp_ramps import *
from refine_vpp_ramp_case import FOLDER, STUDY
import csv


def rows(path):
    return list(csv.DictReader(path.open()))


def validate(folder, method):
    a = np.genfromtxt(folder / method / "trajectory.csv", delimiter=",", names=True)
    summary = rows(folder / method / "summary.csv")[0]
    sol = dict(np.load(folder / method / "solution.npz"))
    n = len(a); dt = 24/n
    baseline = np.loadtxt(folder / "households_production/baseline_full.csv", delimiter=",")[:-1]
    E, P, _, gamma = np.loadtxt(folder / "households_production/household_config.csv", delimiter=",")
    assert n == len(baseline)
    assert max(abs(a["hour"]-np.arange(n)*dt)) < 1e-10
    assert max(abs(a["Q"]-baseline-a["power"])) < 1e-9
    assert max(abs(a["B_end"]-a["B_start"]-dt*a["power"])) < 1e-8
    assert min(a["B_start"]) > -1e-8 and max(a["B_end"]) < E+1e-8
    assert max(abs(a["power"])) < P+1e-8
    assert min(a["absolute_power"]-abs(a["power"])) > -1e-8
    assert abs(dt*.003*sum(a["absolute_power"])-float(summary["throughput_cost"])) < 1e-9
    assert abs(dt*sum(a["local_penalty"])-float(summary["local_penalty"])) < 1e-8
    assert abs(dt*a["market_price"]@a["Q"]+float(summary["local_penalty"])-float(summary["collective_bill_objective"])) < 1e-8
    assert max(abs(average(a["Q"], a["hour"])-sol["q"])) < 1e-9
    assert float(summary["first_order_gap"]) < 1e-8
    assert float(summary["bellman_error"]) < 1e-8 and float(summary["mass_error"]) < 1e-8
    op = __import__("campaign").core.Operator(n=288, blocks=800, regional=True, ramp_mode="hourly_average")
    reference = np.loadtxt(REFERENCE / "pvowner100pct/households_production/baseline.csv", delimiter=",")
    load = op.household_load(sol["q"], reference)
    supply = sol["hydro"]+op.fixed+sol["wind"]+sol["solar"]+op.incidence@sol["flow"]
    for k in range(4): supply[k] += sol["thermal"][op.plant_regions == k].sum(axis=0)
    balance = float(max(abs(supply-load).ravel()))
    assert balance < 1e-8
    resource = np.vstack([sol["hydro"], sol["thermal"]])
    assert np.min(resource-op.lower) > -1e-8 and np.max(resource-op.caps) < 1e-8
    hourly = resource@op.hour_average.T
    caps = op.caps@op.hour_average.T
    change = np.diff(np.c_[op.initial, hourly], axis=1)
    previous = np.c_[np.maximum(op.initial, caps[:, 0]), caps[:, :-1]]
    assert np.max(change-op.up[:, None]) < 1e-8
    assert np.max(-change-np.maximum(op.down[:, None], previous-caps)) < 1e-8
    reserve = float(np.min(np.minimum(op.caps-resource, op.up[:, None]*op.cfg["reserve_response_hours"]).sum(axis=0)-op.rho*load.sum(axis=0)))
    assert reserve > 0
    assert np.max(abs(sol["flow"])-op.flow_caps[:, None]) < 1e-8
    assert min(sol["reservoir"].ravel()) > -1e-8
    assert max(abs(sol["reservoir"]-(op.S0[:, None]-np.cumsum(sol["hydro"], axis=1)*op.dt)).ravel()) < 1e-8
    for key, cap in [("wind", op.wind), ("solar", op.solar)]:
        assert min(sol[key].ravel()) > -1e-8 and max((sol[key]-cap).ravel()) < 1e-8
    H = sol["hydro"]; energy = H.sum(axis=1)*op.dt
    physical = (np.sum(sol["thermal"]*np.array(op.data["thermal_cost_brl_mwh"])[:, None])*op.dt
                + np.sum(.5*op.kappa*H*H/op.hcap)*op.dt
                + np.sum(op.a*energy+.5*op.beta/op.Smax*energy**2))/(1000*(op.cfg["households"]/1e6))
    assert abs(physical-float(summary["physical_cost"])) < 1e-8
    return dict(method=method, household_intervals=n, gamma_scale=float(gamma),
                balance_error=balance, reserve_margin_gw=reserve, passed=True)


def main():
    prepare()
    original = {r["case"]: r for r in json.loads((OUT / "inspection.json").read_text())["metrics"]}
    refined = {m: json.loads((STUDY / f"{m}_result.json").read_text()) for m in ["vpp", "mfg"]}
    strict = json.loads((OUT / "current_vpp100/strict.json").read_text())
    geometry = json.loads((OUT / "current_vpp100/geometry.json").read_text())
    mixture = [{k: float(v) for k, v in r.items()} for r in rows(OUT / "current_vpp100/policy_mixture.csv")]
    replay = []
    for name in ["current_vpp100", "current_mfg100"]:
        for path in sorted((OUT / name).glob("replay_*/result.json")):
            replay.append(json.loads(path.read_text()))
    checks = []
    for folder, method in [(REFERENCE / "pvowner100pct", "vpp"), (REFERENCE / "pvowner100pct", "mfg"),
                           (FOLDER, "vpp"), (FOLDER, "mfg")]:
        check = validate(folder, method); check["source"] = str(folder.relative_to(ROOT)); checks.append(check)
    protected = json.loads((OUT / "protected_hashes.json").read_text())
    assert all(digest(ROOT / name) == fingerprint for name, fingerprint in protected.items())
    local_errors = [r["absolute_error"] for r in strict["localized_derivative_checks"] if r["epsilon"] == 4e-6]
    assert len(local_errors) == 2 and max(local_errors) < 1e-7
    current_vpp = original["current_vpp100"]; current_mfg = original["current_mfg100"]
    smooth_bill_increase = current_mfg["objective"]-current_vpp["objective"]
    validation = dict(passed=True, checks=checks, original_files_unchanged=True,
                      localized_derivative_max_error=max(local_errors),
                      current_max_ramp_ratio=current_vpp["maximum_absolute_ramp"]/current_mfg["maximum_absolute_ramp"],
                      refined_max_ramp_ratio=refined["vpp"]["maximum_absolute_ramp"]/refined["mfg"]["maximum_absolute_ramp"],
                      mfg_policy_vpp_objective_increase=smooth_bill_increase,
                      minimum_sampled_smoothing_objective_change=min(r["objective_change"] for r in mixture[1:]),
                      global_optimality_proven=False, operator_grid_refined=False)
    save_json(OUT / "validation.json", validation)
    save_json(OUT / "comparison.json", dict(current=original, refined=refined, replay=replay,
                                            strict=strict, geometry=geometry, feasible_mixtures=mixture))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    time = np.arange(288)/12
    for col, (folder, title) in enumerate([(REFERENCE / "pvowner100pct", "Production: 141 x 141 states, 1000 controls"),
                                           (FOLDER, "Refined: 201 x 201 states, 2000 controls")]):
        for method, color, style in [("vpp", "#0072b2", "-"), ("mfg", "#d55e00", "--")]:
            sol = np.load(folder / method / "solution.npz")
            axes[0, col].plot(time, sol["q"], color=color, ls=style, label=method.upper())
            axes[1, col].plot(time, sol["price"], color=color, ls=style)
        axes[0, col].set(title=title, ylabel="Net demand (kW/household)")
        axes[1, col].set(xlabel="Hour", ylabel="Settlement price (R$/kWh)")
    for ax in axes.flat: ax.set(xlim=(17.5, 22.5)); ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle("Full ownership: independently solved VPP and MFG on two household grids")
    for ext in ["png", "svg"]: fig.savefig(OUT / f"coupled_grid_comparison.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    alpha = [r["mfg_policy_fraction"] for r in mixture]
    axes[0].plot(alpha, [r["objective_change"]*100 for r in mixture], "o-", color="#0072b2")
    axes[0].set(ylabel="VPP objective increase (centavos/household/day)")
    axes[1].plot(alpha, [r["shape_ramp"] for r in mixture], "o-", color="#0072b2")
    axes[1].set(ylabel="Aggregate ramp component")
    for ax in axes: ax.set(xlabel="Fraction assigned the complete MFG policy"); ax.grid(alpha=.2)
    fig.suptitle("Feasible smoothing intervention, with regional prices re-solved at every point")
    for ext in ["png", "svg"]: fig.savefig(OUT / f"feasible_smoothing_tradeoff.{ext}", dpi=180)
    plt.close(fig)
    lines = ["# Full-ownership VPP ramp investigation", "",
             "Production and refined runs use the current full-ownership gamma, 3.63% PV adoption, "
             "the same initial demand laws, storage sizing, entropy 0.0125, barrier 5e-9 and five-minute operator. "
             "The coupled refinement changes household state grids from 141 x 141 to 201 x 201 and control intervals from 1000 to 2000.", "",
             "| Coupled solution | Ramp component | Maximum ramp (kW/hour/household) | Common cost (R$/household/day) | VPP bill-plus-local-penalty objective |",
             "|---|---:|---:|---:|---:|"]
    for label, row in [("Production VPP", current_vpp), ("Production MFG", current_mfg),
                        ("Refined VPP", refined["vpp"]), ("Refined MFG", refined["mfg"])]:
        objective = row.get("objective", row.get("collective_bill_objective"))
        lines.append(f'| {label} | {row["shape_ramp"]:.6f} | {row["maximum_absolute_ramp"]:.6f} | '
                     f'{row["common_cost"]:.6f} | {objective:.6f} |')
    lines += ["", "![Coupled grid comparison](coupled_grid_comparison.png)", "",
              "## Objective mechanism", "",
              "Let V(Q) be the smooth regional dispatch value and p(Q) its settlement price. "
              "The current code uses p = grad V / dt. MFG minimizes the convex potential V(Q) plus household local costs. "
              "VPP instead minimizes B(Q) = dt p(Q)^T Q plus the same local costs, so its marginal signal is "
              "p(Q) + J_p(Q)^T Q. The extra term rewards price impact across the billed load. "
              "Its derivative involves third derivatives of V, and the VPP bill need not be convex even when V is convex.", "",
              f'At the production VPP point, the bill Hessian minimum eigenvalue is {geometry["bill_hessian_min_eigenvalue"]:.6g}; '
              f'{geometry["bill_negative_eigenvalues"]} eigenvalues are below -1e-8. '
              f'The MFG potential Hessian minimum eigenvalue at the same point is {geometry["potential_hessian_min_eigenvalue"]:.6g}.', "",
              "The household cost contains an instantaneous grid-exchange quadratic and throughput cost. "
              "There is no aggregate demand-ramp cost or battery ramp-rate constraint. "
              "Operator generation ramp envelopes constrain hourly averages; they do not impose five-minute household-demand smoothness.", "",
              "## Feasible objective comparison", "",
              f'The smoother production MFG policy raises the VPP objective by {smooth_bill_increase:.8f} R$/household/day '
              "when evaluated under the same gamma and its own re-solved settlement prices. "
              "It has lower common physical-plus-throughput cost. Thus the VPP bill objective can prefer a sharper profile "
              "even when system cost and the ramp score prefer the MFG profile.", "",
              "The mixture intervention randomly assigns complete, feasible household policies; it does not filter the demand curve. "
              "Local costs are combined linearly and every mixture is repriced by the unchanged regional operator.", "",
              "![Feasible smoothing tradeoff](feasible_smoothing_tradeoff.png)", "",
              "## Numerical checks", "",
              f'- Replaying the production VPP signal yields the same fresh-HJB gap (about 6.4e-9) and changes maximum net demand by only '
              '0.000249 kW/household relative to the saved policy mixture.',
              f'- Localized bill-derivative checks at 20:40 and 21:00 agree to within {max(local_errors):.3g} in the directional derivative.',
              f'- Extra Newton iterations change the signal by {strict["saved_result_changes"]["signal_max_abs"]:.3g} R$/kWh and leave the bill unchanged. '
              'The requested relative correction of 1e-8 stalls near 1.1e-8 at floating-point precision; this target is not claimed as attained.',
              '- Fixed-signal household replays include 1440 aligned control intervals, 2000 intervals, 201 x 201 state grids and their combination. '
              'These are response-sensitivity checks, distinct from the fully re-solved refined equilibria above.',
              '- Independent reconstruction verifies aggregate accounting, storage bounds, Bellman and mass errors, regional balance, '
              'generation bounds, hourly ramp envelopes, reserves, flows, reservoirs and physical costs for both coupled grids.', "",
              "## Limits and model implications", "",
              "These tests check the recorded finite-grid solutions and selected feasible smoothing interventions. "
              "They do not establish a global minimum of the nonconvex VPP bill, nor convergence under operator-grid refinement. "
              "The operator remains at 288 five-minute intervals. The exact jump locations and sizes should not be interpreted as calibrated physical forecasts.", "",
              "If aggregate ramp smoothing is an intended VPP service, it needs an explicit aggregate ramp term or calibrated ramp constraint. "
              "Changing the household exchange gamma alone does not impose that service. "
              "The previous fixed-gamma penetration sweep also retained the full-ownership reversal.", "",
              "All diagnostic outputs are isolated here. Original simulation, paper and poster files remain unchanged.", "",
              "Reproduce: `python model_extensions/ons_operator_production/diagnose_vpp_ramps.py inspect`, "
              "then `strict`, `household_audit`, `geometry`, and `mix`; "
              "`python model_extensions/ons_operator_production/refine_vpp_ramp_case.py`; "
              "`python model_extensions/ons_operator_production/analyze_vpp_ramps.py`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == "__main__": main()
