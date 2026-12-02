"""Validate recalibrated article results and collect the five-percent curves."""

import csv
import json
import sys

import cemig_recalibration as run
import analyze_paper_weight70 as audit
from reporting import average, terms

np = run.np
MAIN = run.STUDY
DENSE = MAIN / "cost_recovery_5pct"
MECHANISMS = MAIN / "mechanisms"


def location(solar, pct, method):
    return run.path_for(solar, pct) / method


def tou_shift():
    return float(run.tariff(np.linspace(0, 24, 289))[0] - run.CEMIG[0])


def validate_main(partial=False):
    audit.STUDY = MAIN
    audit.case_dir = run.path_for
    audit.location = location
    audit.original_location = run.source_for
    audit.gamma_config = run.exchange_scale
    audit.FACTOR = run.EXCHANGE_FACTOR
    audit.SCALE = run.EXCHANGE_NUMERATOR
    audit.tou_tariff = run.tariff
    audit.TOU_SHIFT = tou_shift()
    audit.tou_complete = lambda solar, pct: (location(solar, pct, "tou") / "summary.csv").exists()
    audit.case_complete = lambda solar, pct: (run.path_for(solar, pct) / "weight70_complete.json").exists()
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--partial"] if partial else [argv[0]]
        audit.main(price_transform=run.retail_price, previous_study=run.paper.STUDY)
    finally:
        sys.argv = argv
    reference=run.path_for(run.REFERENCE_SHARE,25)
    with np.load(reference/"mfg/solution.npz") as mfg:
        q=mfg["baseline"]
        tau=run.tariff(np.linspace(0,24,289))
        mfg_bill=float(mfg["price"]@q/12)
        tou_bill=float(tau@q/12)
        assert abs(mfg_bill-tou_bill)<1e-12
    report = dict(reference_pv_share=run.REFERENCE_SHARE, reference_battery_pct=25,
        reference_net_energy_kwh_per_household=float(q.sum()/12),
        mfg_reference_bill_brl=mfg_bill, tou_reference_bill_brl=tou_bill,
        energy_weighted_price_brl_kwh=mfg_bill*12/float(q.sum()),
        tou_rates_brl_kwh=(run.CEMIG + tou_shift()).tolist(),
        mfg_vpp_same_price_slope=run.FACTOR, mfg_vpp_same_price_intercept=run.OFFSET,
        bess_cost_basis="Physical dispatch cost and wear, aggregate energy and power matched")
    (MAIN/"matching_checks.json").write_text(json.dumps(report,indent=2))


def summary(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return next(csv.DictReader(stream))


def core_audit_current():
    """Reuse the earlier full audit when only the separate dense grid advanced."""
    artifacts = [MAIN / name for name in (
        "validation.json", "summary.json", "same_demand_lp.csv", "matching_checks.json",
    )]
    if not all(path.is_file() for path in artifacts):
        return False
    report = json.loads(artifacts[0].read_text())
    rows = json.loads(artifacts[1].read_text())
    matching = json.loads(artifacts[3].read_text())
    if not (report["publication_ready"] and report["all_optimizer_targets_met"]
            and report["total_records"] == len(rows)
            and abs(matching["tou_rates_brl_kwh"][0] - run.CEMIG[0] - tou_shift()) < 1e-12
            and matching["mfg_vpp_same_price_slope"] == run.FACTOR
            and matching["mfg_vpp_same_price_intercept"] == run.OFFSET):
        return False
    cutoff = min(path.stat().st_mtime_ns for path in artifacts)
    inputs = {MAIN / "design.json"}
    for row in rows:
        case = run.path_for(row["pv_share"], row["battery_ownership"])
        result = case / row["method"]
        inputs.update((case / "weight70_complete.json",
                       case / "households_production/household_config.csv"))
        inputs.update(path for path in result.glob("*") if path.is_file())
    return all(path.is_file() and path.stat().st_mtime_ns <= cutoff for path in inputs)


def validate_point(folder, method, baseline, config, op, ref, validated):
    dest = folder / method
    raw = summary(dest / "summary.csv")
    trajectory = run.paper.loadcsv(dest / "trajectory.csv")
    basefull, base = baseline
    q = average(trajectory["Q"], trajectory["hour"])
    assert len(trajectory) == 1000
    power = trajectory["power"]
    assert np.max(np.abs(trajectory["Q"] - power - basefull)) < 1e-9
    assert np.max(np.abs(trajectory["B_end"] - trajectory["B_start"] - .024*power)) < 1e-8
    for k, expected in (("capacity_kwh", config[0]), ("power_kw", config[1])):
        assert abs(float(raw[k]) - expected) < 1e-9
    assert np.max(np.abs(power)) <= config[1] + 1e-8
    assert np.min(trajectory["B_start"]) >= -1e-8 and np.max(trajectory["B_end"]) <= config[0] + 1e-8
    cost = float(raw["common_cost"])
    if method in ("mfg", "vpp", "bess"):
        cert_name = "certificate.json" if method == "bess" else "summary.json"
        cert = json.loads((dest / cert_name).read_text())
        if method == "bess":
            assert cert["passed"] and cert["linear_oracle_gap"] < 1e-8
        else:
            assert cert["converged"] and cert["fresh_hjb_gap"] < 1e-8
            if method == "mfg":
                assert cert["signal_residual"] < 1e-6
            else:
                vpp = json.loads((dest / "adoption_certificate.json").read_text())
                assert vpp["passed"] and all(row["passed"] for row in vpp["probe_checks"])
                assert abs(vpp["preference_scale"] - config[3]) < 1e-12
            with np.load(dest / "solution.npz") as sol:
                assert np.max(np.abs(sol["q"] - q)) < 1e-9
    if method == "tou":
        signal = run.paper.core.average_saved(run.tariff(op.edges), op.edges[:-1], np.arange(1001)*.024)
        assert np.max(np.abs(signal - trajectory["signal"])) < 1e-12
    if method == "bmp":
        qp = json.loads((folder / "bmp_qp_diagnostics.json").read_text())
        assert max(qp["primal_residual"], qp["dual_residual"], abs(qp["unscaled_primal_dual_gap"])) < 1e-8
    if np.isfinite(cost):
        assert float(raw["balance_error"]) < 1e-8
        assert float(raw["operator_stationarity"]) < 1e-8
        assert float(raw["reserve_margin_gw"]) > 0
        wear = .003*.024*np.sum(trajectory["absolute_power"])
        assert abs(cost - float(raw["physical_cost"]) - wear) < 1e-8
    else:
        assert method == "tou"
        assert json.loads((dest / "infeasibility.json").read_text())["passed"]
    if not validated:
        from australia_adoption import physical_problem
        feasibility, _ = physical_problem(op, op.household_load(q, ref))
        assert feasibility["feasible"] == bool(np.isfinite(cost))
    return dict(common_cost=float(cost) if np.isfinite(cost) else None,
                operator_feasible=bool(np.isfinite(cost)), **terms(q, base))


def validate_curves():
    rows = json.loads((MAIN / "summary.json").read_text())
    reference = {(r["battery_ownership"],r["method"]):r for r in rows if r["pv_share"] == run.REFERENCE_SHARE}
    baseline_stress = reference[25, "baseline"]["shape_stress"]
    denominator = baseline_stress - reference[100, "bmp"]["shape_stress"]
    assert denominator > 0
    op = run.paper.core.Operator(n=288, blocks=800, regional=True, ramp_mode="hourly_average")
    ref = np.loadtxt(run.paper.OUT / "pvowner10pct/households_production/baseline.csv", delimiter=",")
    methods = ["tou", "mfg", "vpp", "bess", "bmp"]
    results = []
    for pct in run.DENSE:
        folder = run.path_for(run.REFERENCE_SHARE, pct)
        assert (folder / "weight70_complete.json").exists()
        base = run.paper.loadcsv(folder / "baseline/trajectory.csv")
        baseline = base["Q"], average(base["Q"], base["hour"])
        config = np.loadtxt(folder / "households_production/household_config.csv", delimiter=",")
        assert abs(config[3] - run.exchange_scale(run.REFERENCE_SHARE, pct)) < 1e-12
        compared = {}
        for method in methods:
            checked = validate_point(folder, method, baseline, config, op, ref,
                                     validated=(pct, method) in reference)
            recovery = 100*(baseline_stress - checked["shape_stress"])/denominator
            if (pct, method) in reference:
                row = reference[pct, method]
                assert checked["common_cost"] == row["common_cost"]
                assert abs(recovery - row["recovery_full_percent"]) < 1e-9
                recovery = row["recovery_full_percent"]
            compared[method] = checked["common_cost"]
            results.append(dict(pv_share=run.REFERENCE_SHARE, battery_ownership=pct, penetration_percent=pct, method=method,
                marker_visible=pct in run.paper.PCTS, recovery_percent=recovery, **checked))
        assert compared["bess"] <= min(compared["mfg"], compared["vpp"]) + 1e-8
        print("Validated 5% grid point", pct, flush=True)
    DENSE.mkdir(exist_ok=True)
    (DENSE / "curve_summary.json").write_text(json.dumps(results, indent=2))
    run.paper.savecsv(DENSE / "curve_coordinates.csv", results)
    metadata = dict(passed=True, curve_points=len(results), original_marker_coordinates_unchanged=True,
                    ownership_grid=run.DENSE, calibrated_marker_anchor="Same revised study as the curve")
    (DENSE / "validation.json").write_text(json.dumps(metadata, indent=2))


def replay(paper_dir, **options):
    import prepare_paper_weight70_mechanisms as replay
    replay.REFERENCE = MAIN / "reference"
    replay.MECH = MECHANISMS
    replay.STUDY = MAIN
    replay.case_dir = run.path_for
    replay.TOU_SHIFT = tou_shift()
    replay.FACTOR = run.EXCHANGE_FACTOR
    replay.main(paper_dir=paper_dir, supplementary_dir=None, **options)


if __name__ == "__main__":
    partial = "--partial" in sys.argv
    if not partial and "--refresh-core" not in sys.argv and core_audit_current():
        print("Reusing the independent audit of the unchanged main scenario grid", flush=True)
    else:
        validate_main(partial)
    if not partial:
        validate_curves()
        import refresh_paper_feasibility70 as physical_screen
        physical_screen.STUDY = MAIN
        physical_screen.FACTOR = run.EXCHANGE_FACTOR
        physical_screen.main()
