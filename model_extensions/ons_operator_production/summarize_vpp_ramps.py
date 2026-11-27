"""Close out validated ramp diagnostics; exclude uncertified coupled refinement."""
from analyze_vpp_ramps import *


def main():
    prepare()
    inspection = json.loads((OUT / "inspection.json").read_text())
    metrics = {r["case"]: r for r in inspection["metrics"]}
    vpp, mfg = metrics["current_vpp100"], metrics["current_mfg100"]
    strict = json.loads((OUT / "current_vpp100/strict.json").read_text())
    geometry = json.loads((OUT / "current_vpp100/geometry.json").read_text())
    mixtures = [{k: float(v) for k, v in r.items()} for r in rows(OUT / "current_vpp100/policy_mixture.csv")]
    replays = [json.loads(path.read_text()) for name in ["current_vpp100", "current_mfg100"]
               for path in sorted((OUT / name).glob("replay_*/result.json"))]
    checks = [dict(source=name, **validate(*CASES[name])) for name in ["current_vpp100", "current_mfg100", "fixed_vpp100"]]
    for r in replays:
        assert max(r["bellman"], r["mass"], r["soc"]) < 1e-8
    for check in strict["localized_derivative_checks"]:
        if check["epsilon"] == 4e-6: assert check["absolute_error"] < 1e-7
    assert all(r["objective_change"] > 0 for r in mixtures[1:])
    assert abs(mixtures[0]["objective"]-vpp["objective"]) < 1e-8
    assert abs(mixtures[-1]["objective"]-mfg["objective"]) < 1e-8
    protected = json.loads((OUT / "protected_hashes.json").read_text())
    assert all(digest(ROOT / name) == fingerprint for name, fingerprint in protected.items())
    history = rows(FOLDER / "vpp/hull_history.csv")
    provisional = dict(last_iteration=int(float(history[-1]["iteration"])),
                       last_gap=float(history[-1]["gap"]), last_objective=float(history[-1]["objective"]),
                       certified=False, included_in_conclusion=False)
    validation = dict(passed=True, scope="completed production, replay, derivative and feasible-policy diagnostics",
                      source_files_unchanged=True, certified_source_checks=checks,
                      household_replays_checked=len(replays),
                      coupled_refinement_complete=False, provisional_coupled_refinement=provisional,
                      operator_grid_refined=False, global_optimality_proven=False)
    save_json(OUT / "validation.json", validation)
    save_json(OUT / "comparison.json", dict(metrics=metrics, strict=strict, geometry=geometry,
                                            feasible_mixtures=mixtures, household_replays=replays,
                                            provisional_coupled_refinement=provisional))
    savecsv(OUT / "household_grid_replays.csv", [
        {k: r[k] for k in ["case", "nb", "nd", "household_intervals", "q_max_abs_difference",
                           "shape_ramp", "maximum_absolute_ramp", "bellman", "mass", "soc"]}
        for r in replays])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    time = np.arange(288)/12
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    for method, color in [("vpp", "#0072b2"), ("mfg", "#d55e00")]:
        sol = np.load(REFERENCE / f"pvowner100pct/{method}/solution.npz")
        axes[0].plot(time, sol["q"], label=method.upper(), color=color)
        fine = np.load(OUT / f"current_{method}100/replay_nb201_nd201_nt2000/response.npz")
        axes[1].plot(time, fine["q"], label=f"{method.upper()}: 201 x 201, 2000 controls", color=color)
        axes[1].plot(time, sol["q"], color=color, ls="--", lw=.8, alpha=.5)
    axes[0].set(title="Certified production solutions", ylabel="Net demand (kW/household)")
    axes[1].set(title="Refined household response at fixed signals")
    for ax in axes: ax.set(xlim=(17.5, 22.5), xlabel="Hour"); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Full ownership: VPP ramps persist in household-grid response tests")
    for ext in ["png", "svg"]: fig.savefig(OUT / f"validated_ramp_comparison.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    alpha = [r["mfg_policy_fraction"] for r in mixtures]
    axes[0].plot(alpha, [100*r["objective_change"] for r in mixtures], "o-", color="#0072b2")
    axes[0].set(ylabel="VPP objective increase\n(centavos/household/day)")
    axes[1].plot(alpha, [r["shape_ramp"] for r in mixtures], "o-", color="#0072b2")
    axes[1].set(ylabel="Aggregate ramp component")
    for ax in axes: ax.set(xlabel="Fraction assigned the complete MFG policy"); ax.grid(alpha=.2)
    fig.suptitle("Feasible smoothing intervention, with regional prices re-solved at every point")
    for ext in ["png", "svg"]: fig.savefig(OUT / f"feasible_smoothing_tradeoff.{ext}", dpi=180)
    plt.close(fig)
    lines = ["# VPP sharp-ramp investigation", "",
             "The completed checks support an objective-driven explanation of the full-ownership VPP ramps. "
             "No bill-gradient or production-solver tolerance error was detected. "
             "This does not exclude every discretization or local-solution effect: the full coupled refined run did not obtain its required certificate and is excluded.", "",
             "## Why VPP differs from MFG", "",
             "The VPP minimizes the aggregate settlement bill plus household exchange and throughput costs. "
             "Writing p(Q) for the regional settlement price, its aggregate marginal signal is p(Q) + J_p(Q)^T Q. "
             "MFG households instead respond to p(Q), giving the convex dispatch-potential equilibrium. "
             "VPP therefore shifts battery operation according to how changing demand changes the bill on the entire billed load. "
             "In this calibration that incentive selects much stronger discharge in some evening intervals and much weaker discharge in adjacent intervals.", "",
             "There is no aggregate demand-ramp penalty or battery ramp-rate constraint in these objectives. "
             "The grid-exchange quadratic penalizes instantaneous exchange; it does not penalize changes between times. "
             "Generation ramp envelopes constrain hourly averages, so they do not enforce five-minute household-demand smoothness. "
             "At full ownership the fleet can make larger coordinated power changes. MFG is smoother in this calibration, although its objective also gives no general ramp-smoothing guarantee.", "",
             "| Production result at 100% battery ownership among PV owners | VPP | MFG |", "|---|---:|---:|",
             f'| Maximum ramp (kW/hour/household) | {vpp["maximum_absolute_ramp"]:.6f} | {mfg["maximum_absolute_ramp"]:.6f} |',
             f'| Aggregate ramp component | {vpp["shape_ramp"]:.6f} | {mfg["shape_ramp"]:.6f} |',
             f'| Bill plus local penalties (R$/household/day) | {vpp["objective"]:.6f} | {mfg["objective"]:.6f} |',
             f'| Common cost (R$/household/day) | {vpp["common_cost"]:.6f} | {mfg["common_cost"]:.6f} |', "",
             "The largest VPP demand drop is at 21:00: -0.051959 kW/household across five-minute averages. "
             "The underlying baseline changes by only -0.004619 kW; battery dispatch supplies most of the change. "
             "Settlement price changes from 1.158869 to 1.107406 R$/kWh at this jump. "
             "The additional price-impact term changes from about 0.2791 to 0.3422 R$/kWh.", "",
             "## Direct test of the objective", "",
             "Random assignment of complete feasible VPP and MFG household policies provides a smoothing intervention. "
             "This combines their expected local costs linearly and re-solves regional dispatch and settlement prices for every aggregate demand. "
             "It does not filter the plotted curve or invent an infeasible storage trajectory.", "",
             "| Fraction using MFG policy | Ramp component | Increase in VPP objective (R$/household/day) |",
             "|---:|---:|---:|"]
    lines += [f'| {100*r["mfg_policy_fraction"]:.0f}% | {r["shape_ramp"]:.6f} | {r["objective_change"]:.8f} |' for r in mixtures]
    lines += ["", "Every sampled smoothing mixture increases the VPP objective. "
              "The full MFG policy raises it by about 1.915 centavos/household/day while reducing common cost. "
              "Thus the sharper VPP profile is financially preferred to these smoother feasible alternatives under the implemented objective.", "",
              "![Feasible smoothing tradeoff](feasible_smoothing_tradeoff.png)", "",
              "## Numerical evidence", "",
              "- A fresh production-grid household response has an HJB gap of 6.43e-9 and differs from the saved policy mixture by at most 0.000249 kW/household. The sharp ramps remain.",
              "- Localized finite-difference checks of the bill derivative at 20:40 and 21:00 agree to within 2.3e-9 in the directional derivative at the smallest tested step.",
              "- Extra Newton iterations change the VPP signal by less than 1e-9 R$/kWh and leave the bill unchanged. "
              "A requested relative correction of 1e-8 stalls near 1.1e-8 at floating-point precision; the tighter target is not claimed as attained.",
              "- Household replays cover 1440 aligned control intervals, 2000 intervals, 201 x 201 state grids, and combined state/time refinement. Bellman, mass and storage checks pass.", "",
              "| Fixed-signal response | State grid | Time intervals | Maximum ramp (kW/hour/household) |",
              "|---|---:|---:|---:|"]
    lines += [f'| {r["case"]} | {r["nb"]} x {r["nd"]} | {r["household_intervals"]} | {r["maximum_absolute_ramp"]:.6f} |' for r in replays]
    lines += ["", "![Production and fixed-signal grid sensitivity](validated_ramp_comparison.png)", "",
              "The right panel shows fixed-signal household response tests, not newly solved equilibria. "
              "They rule against the original household resolution or nonaligned time coupling being necessary for the ramps; "
              "they do not establish convergence of a re-optimized equilibrium.", "",
              f'The VPP bill Hessian at the saved solution has eigenvalues from {geometry["bill_hessian_min_eigenvalue"]:.6g} '
              f'to {geometry["bill_hessian_max_eigenvalue"]:.6g}; all are positive there. '
              f'The dispatch-potential Hessian at the same point ranges from {geometry["potential_hessian_min_eigenvalue"]:.6g} '
              f'to {geometry["potential_hessian_max_eigenvalue"]:.6g}. '
              "The bill is much more stiffly curved in some directions. Its global convexity is not established. "
              "At the inspected evening jumps most of the extra signal comes from physical dispatch curvature, with an entropy contribution; the explicit barrier contribution is small.", "",
              "Independent reconstruction passes household accounting and storage bounds, regional balance, generation and renewable bounds, "
              "hourly ramps, reserves, flows, reservoirs, and physical-cost accounting for the original certified VPP/MFG and fixed-gamma VPP results.", "",
              "## Unfinished refinement and limits", "",
              f'The coupled 201 x 201 / 2000-interval VPP refinement was stopped without a certificate. '
              f'Its last saved iteration is {provisional["last_iteration"]}, with fresh-HJB gap {provisional["last_gap"]:.6g}, '
              "above the required 1e-8. No result from that run is included as validated evidence. "
              "The operator time grid was not refined. Production VPP certificates establish finite-grid stationarity, not global optimality.", "",
              "If ramp smoothing is an intended VPP service, an explicit aggregate ramp term or a calibrated ramp constraint would align the objective with that service. "
              "Increasing the instantaneous household exchange penalty is not equivalent. "
              "The prior fixed-gamma sweep already showed that the full-ownership recovery reversal persists when gamma is held fixed.", "",
              "All experiments are isolated in this diagnostic folder. Original simulation, paper and poster files are unchanged.", "",
              "Diagnostic entry points: `diagnose_vpp_ramps.py inspect`, `strict`, `household_audit`, `geometry`, `mix`. "
              "Validated closeout: `python model_extensions/ons_operator_production/summarize_vpp_ramps.py`. "
              "Uncertified coupled checkpoint: `refined_nb201_nd201_nt2000/pvowner100pct/vpp/hull_checkpoint.npz`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == "__main__": main()
