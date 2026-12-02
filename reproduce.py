"""Verify the Cemig release and regenerate selected manuscript outputs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "results/simulations/paper_cemig_q2_restored_20261130"
ATTACHMENT = ROOT / "results/simulations/new_pv_cemig_q2_restored_20261130"
COSTS = ATTACHMENT / "analysis/policy_operating_costs.csv"
OVERLEAF = ROOT / "exports/overleaf/ducking_the_curve_cemig.zip"
CHECKS = ROOT / "checks"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_calibration():
    design = read_json(STUDY / "design.json")
    bill = read_json(STUDY / "matching_checks.json")
    assert design["exchange_numerator"] == 0.291648
    assert math.isclose(bill["tou_reference_bill_brl"], bill["mfg_reference_bill_brl"], abs_tol=1e-10)
    shifted_rates = [used - observed for used, observed in
                     zip(bill["tou_rates_brl_kwh"], design["cemig_b1_green_rates"], strict=True)]
    assert all(math.isclose(shift, shifted_rates[0], abs_tol=1e-12) for shift in shifted_rates)

    report = read_json(STUDY / "validation.json")
    rows = read_json(STUDY / "summary.json")
    assert report["publication_ready"] and report["all_optimizer_targets_met"]
    assert len({(r["pv_share"], r["battery_ownership"], r["method"]) for r in rows}) == len(rows) == 120
    assert report["optimizer_certificates"] == 59
    assert all(r["operator_feasible"] and r["optimizer_target_met"] for r in rows)
    points = read_json(STUDY / "cost_recovery_5pct/curve_summary.json")
    assert read_json(STUDY / "cost_recovery_5pct/validation.json")["passed"]
    assert {(r["method"], r["battery_ownership"]) for r in points} == {
        (m, p) for m in ("tou", "mfg", "vpp", "bess", "bmp") for p in range(5, 101, 5)}
    print("Cemig tariff, reference bill match, 120 main results and 100 ownership points verified.")


def verify_attachment():
    certificate = read_json(ATTACHMENT / "validation.json")
    rows = read_json(ATTACHMENT / "summary.json")
    assert certificate["passed"] and certificate["all_dispatches_feasible"]
    assert certificate["constant_household_preferences"] and certificate["legacy_pv_laws_fixed"]
    assert certificate["mfg_certificates"] == 26
    assert certificate["maximum_price_residual"] < 1e-6 and certificate["maximum_hjb_gap"] < 1e-8
    scores = {(r["pv_share"], r["attachment_percent"], r["method"]): r["score"] for r in rows}
    assert len(scores) == len(rows) == certificate["method_records"] == 58
    for pv, lower, upper in ((5, 78.5, 79.0), (7.5, 84.5, 85.0), (10, 90.5, 91.0)):
        brackets = read_json(ATTACHMENT / f"pv{pv:g}pct/thresholds.json")
        assert brackets["mfg_crossings"] == [{"failing_percent": lower, "passing_percent": upper}]
        assert scores[pv / 100, lower, "mfg"] > certificate["reference_score"] >= scores[pv / 100, upper, "mfg"]
    diagnostics = read_json(ATTACHMENT / "analysis/validation.json")
    assert diagnostics["passed"]
    for path, expected in diagnostics["input_sha256"].items():
        assert hashlib.sha256((ROOT / path.replace("\\", "/")).read_bytes()).hexdigest() == expected, path
    coords = read_csv(ATTACHMENT / "policy_plot_coordinates.csv")
    costs = read_csv(COSTS)
    keys = ("method", "pv_share", "new_pv_battery_percent")
    assert len(costs) == len(coords) == 56
    for cost, score in zip(costs, coords, strict=True):
        assert all(cost[key] == score[key] for key in keys)
        assert math.isclose(float(cost["common_cost"]),
                            float(cost["physical_cost"]) + float(cost["throughput_cost"]), abs_tol=1e-12)
    print("58 attachment results, 26 MFG certificates, all three brackets and 56 cost coordinates verified.")


def verify():
    for relative, expected in read_json(ROOT / "manifest.json")["sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("File differs from release: " + relative)
    verify_calibration()
    verify_attachment()
    with ZipFile(OVERLEAF) as archive:
        assert archive.testzip() is None
        for member in ("figures/calibration_tou_tariff.pdf", "figures/results_study/06_cost_recovery.pdf"):
            assert archive.read(member) == (ROOT / "paper" / member).read_bytes()
    print("Release hashes and standalone manuscript package verified.")


def paper():
    build = CHECKS / "paper_build"
    build.mkdir(parents=True, exist_ok=True)
    with ZipFile(OVERLEAF) as archive:
        archive.extractall(build)
    latex = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
    for command in (latex, ["bibtex", "main"], latex, latex):
        subprocess.run(command, cwd=build, check=True)
    print("Compiled manuscript:", build / "main.pdf")


def attachment_costs():
    output = CHECKS / "policy_operating_costs.csv"
    subprocess.run([sys.executable, str(ROOT / "paper/evaluate_attachment_costs.py"),
                    "--output", str(output)], cwd=ROOT, check=True)
    for original, fresh in zip(read_csv(COSTS), read_csv(output), strict=True):
        for key in ("method", "pv_share", "new_pv_battery_percent"):
            assert original[key] == fresh[key]
        for key in ("physical_cost", "throughput_cost", "common_cost"):
            assert math.isclose(float(original[key]), float(fresh[key]), abs_tol=2e-7, rel_tol=0)
    print("Recomputed operating costs agree with the release:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "figures", "attachment-costs", "paper"))
    args = parser.parse_args()
    if args.command == "verify":
        verify()
    elif args.command == "figures":
        subprocess.run([sys.executable, str(ROOT / "paper/render_comparison.py"),
                        "--output", str(CHECKS / "figures")], cwd=ROOT, check=True)
    elif args.command == "attachment-costs":
        attachment_costs()
    else:
        paper()


if __name__ == "__main__":
    main()
