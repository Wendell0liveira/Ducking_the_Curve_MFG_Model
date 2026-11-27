"""Isolated VPP ownership sweep with the 25%-ownership household gamma fixed."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MFG_HOUSEHOLD_THREADS", "2")

from paper_weight10 import (
    ROOT, HERE, STUDY as CURRENT, REFERENCE, REFERENCE_SHARE,
    Worker, np, configuration,
)
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

STUDY = ROOT / "results/simulations/fixed_gamma_penetration_20261111_anchor25"
ANCHOR = 25
PCTS = [10, 25, 50, 75, 100]
FIXED_SCALE = .016 / (REFERENCE_SHARE * ANCHOR / 100)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def case_dir(pct):
    return STUDY / f"pvowner{pct}pct"


def prepare():
    STUDY.mkdir(parents=True, exist_ok=True)
    assert json.loads((CURRENT / "validation.json").read_text())["passed"]
    anchor = list(csv.DictReader((REFERENCE / "pvowner25pct/household_coefficients.csv").open()))
    gammas = {r["type"]: float(r["gamma"]) for r in anchor if float(r["power_kw"]) > 0}
    assert all(abs(float(r["exchange_scale"]) - FIXED_SCALE) < 1e-12 for r in anchor)
    design = dict(
        experiment="fixed gamma VPP ownership diagnostic",
        method="vpp", reference_pv_share=REFERENCE_SHARE,
        battery_ownership_percent=PCTS, gamma_anchor_ownership_percent=ANCHOR,
        fixed_exchange_scale=FIXED_SCALE, fixed_gamma_by_type=gammas,
        gamma_policy="gamma_k = fixed_exchange_scale / P_k^2, independent of ownership",
        comparison="current paper gamma_k = 0.016 / (reference_PV_share * ownership * P_k^2)",
        recovery_reference="unchanged no-battery and full-ownership BMP at reference PV adoption",
        solver="unchanged complete-policy VPP hull, fresh-HJB gap <= 1e-8, repriced probes and bill derivative checks",
        global_optimality_claim=False,
        current_summary_sha256=digest(CURRENT / "summary.json"),
        initial_distribution_sha256=digest(REFERENCE / "initial_distributions.csv"),
        **configuration(),
    )
    signature = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    design["signature"] = signature
    path = STUDY / "design.json"
    if path.exists():
        assert json.loads(path.read_text())["signature"] == signature, "Existing run uses a different design"
    else:
        path.write_text(json.dumps(design, indent=2) + "\n")
    law = STUDY / "initial_distributions.csv"
    if law.exists():
        assert digest(law) == design["initial_distribution_sha256"]
    else:
        shutil.copy2(REFERENCE / "initial_distributions.csv", law)
    protected = [CURRENT / "summary.json", CURRENT / "validation.json",
                 ROOT / "paper/main.tex", ROOT / "paper/sections/07_penetration_results.tex",
                 ROOT / "paper/tables/bess_common_cost_comparison.tex",
                 ROOT / "poster2/main.tex", ROOT / "poster2/main.pdf"]
    protected += list((ROOT / "paper/figures/results_study").glob("*.pdf"))
    fingerprint_path = STUDY / "protected_hashes.json"
    if not fingerprint_path.exists():
        fingerprint_path.write_text(json.dumps({str(p.relative_to(ROOT)): digest(p)
                                                for p in protected}, indent=2) + "\n")
    sources = STUDY / "source_snapshot"
    for source in [Path(__file__), HERE / "analyze_fixed_gamma_sweep.py",
                   HERE / "paper_weight10.py", HERE / "campaign.py", HERE / "household_worker.jl",
                   HERE / "vpp_hull.py", HERE / "vpp_bill_master.py",
                   HERE / "smooth_dispatch.py", HERE / "settings.py",
                   HERE / "check_adoption_gradients.py", HERE / "reporting.py"]:
        dest = sources / source.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        version = sources / "versions" / digest(source)[:16] / source.name
        if not version.exists():
            version.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, version)
    return design


def write_coefficients(pct, design):
    rows = list(csv.DictReader((REFERENCE / f"pvowner{pct}pct/household_coefficients.csv").open()))
    for row in rows:
        row["exchange_scale"] = repr(FIXED_SCALE)
        row["gamma"] = repr(design["fixed_gamma_by_type"].get(row["type"], 0.))
        if float(row["power_kw"]) > 0:
            assert abs(float(row["gamma"]) * float(row["power_kw"])**2 - FIXED_SCALE) < 1e-12
    with (case_dir(pct) / "household_coefficients.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def solve_case(pct):
    design = prepare()
    folder = case_dir(pct)
    folder.mkdir(exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        saved = json.loads(complete.read_text())
        assert saved["passed"] and saved["design_signature"] == design["signature"]
        print("REUSED FIXED-GAMMA CASE", pct, flush=True)
        return
    source = REFERENCE / f"pvowner{pct}pct"
    if pct == ANCHOR:
        for name in ["baseline", "vpp"]:
            if not (folder / name).exists():
                shutil.copytree(source / name, folder / name)
        production = folder / "households_production"
        production.mkdir(exist_ok=True)
        for name in ["baseline.csv", "baseline_full.csv", "household_config.csv", "operator_edges.csv"]:
            shutil.copy2(source / "households_production" / name, production / name)
        write_coefficients(pct, design)
        certificate = json.loads((folder / "vpp/adoption_certificate.json").read_text())
        assert abs(certificate["preference_scale"] - FIXED_SCALE) < 1e-12
        reused = True
    else:
        if not (folder / "baseline").exists():
            shutil.copytree(source / "baseline", folder / "baseline")
        seeds_done = folder / "seeds_complete.json"
        if not seeds_done.exists():
            worker = None
            try:
                worker = Worker(folder / "households_production", pct / 100,
                                np.linspace(0, 24, 289), pv_share=REFERENCE_SHARE,
                                initial_distribution=STUDY / "initial_distributions.csv",
                                exchange_scale=FIXED_SCALE)
                expected = np.loadtxt(source / "households_production/household_config.csv", delimiter=",")
                assert max(abs(worker.config[:3] - expected[:3])) < 1e-12
                assert abs(worker.config[3] - FIXED_SCALE) < 1e-12
                baseline = np.loadtxt(source / "households_production/baseline.csv", delimiter=",")
                assert max(abs(worker.baseline - baseline)) < 1e-11
                seeds = [(source / "vpp/solution.npz", "signal", "same-ownership current VPP"),
                         (REFERENCE / "pvowner25pct/vpp/solution.npz", "signal", "anchor VPP"),
                         (source / "mfg/solution.npz", "price", "same-ownership current MFG")]
                neighbors = [p for p in PCTS if p != pct and p != ANCHOR
                             and (case_dir(p) / "complete.json").exists()]
                if neighbors:
                    nearest = min(neighbors, key=lambda p: (abs(p-pct), -p))
                    seeds.append((case_dir(nearest) / "vpp/solution.npz", "signal",
                                  f"certified fixed-gamma {nearest}% continuation"))
                records = []
                for path, field, label in seeds:
                    signal = np.load(path)[field]
                    response = worker.response(signal)
                    records.append(dict(source=str(path.relative_to(ROOT)), sha256=digest(path),
                                        role=label, response_id=response["id"],
                                        maximum_bellman_error=response["bellman"],
                                        seconds=response["seconds"]))
                    print("FIXED-GAMMA SEED", pct, label, "seconds", response["seconds"], flush=True)
                seeds_done.write_text(json.dumps(dict(passed=True, fixed_scale=FIXED_SCALE,
                                                       seeds=records), indent=2) + "\n")
            finally:
                if worker:
                    worker.close()
        write_coefficients(pct, design)
        certificate_path = folder / "vpp/adoption_certificate.json"
        if not certificate_path.exists():
            subprocess.run([sys.executable, "-u", str(HERE / "vpp_hull.py"),
                            "--solar", f"{100*REFERENCE_SHARE:.16g}", "--pct", str(pct),
                            "--case-dir", str(folder)], cwd=ROOT, check=True)
        certificate = json.loads(certificate_path.read_text())
        reused = False
    assert certificate["passed"] and certificate["first_order_gap"] <= 1e-8
    assert abs(certificate["preference_scale"] - FIXED_SCALE) < 1e-12
    assert all(probe["passed"] for probe in certificate["probe_checks"])
    complete.write_text(json.dumps(dict(passed=True, battery_ownership=pct,
                                         design_signature=design["signature"],
                                         reused_identical_anchor=reused,
                                         fixed_exchange_scale=FIXED_SCALE,
                                         finished_utc=utc()), indent=2) + "\n")
    print("CERTIFIED FIXED-GAMMA CASE", pct, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=PCTS)
    args = parser.parse_args()
    if args.case is not None:
        solve_case(args.case)
        return
    prepare()
    logs = STUDY / "logs"
    logs.mkdir(exist_ok=True)
    state = {str(p): "pending" for p in PCTS}
    started = time.time()
    # The two high-ownership cases directly test the observed recovery reversal.
    for pct in [25, 100, 75, 50, 10]:
        state[str(pct)] = "running"
        (STUDY / "status.json").write_text(json.dumps(dict(cases=state, updated=utc()), indent=2))
        print("START FIXED-GAMMA OWNERSHIP", pct, flush=True)
        with (logs / f"pvowner{pct}pct.log").open("a") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--case", str(pct)],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state[str(pct)] = "complete" if result.returncode == 0 else "failed"
        (STUDY / "status.json").write_text(json.dumps(dict(cases=state, updated=utc(),
                                                            elapsed_seconds=time.time()-started), indent=2))
        if result.returncode:
            raise RuntimeError(f"Ownership {pct}% failed; see {logs / f'pvowner{pct}pct.log'}")
        print("COMPLETE FIXED-GAMMA OWNERSHIP", pct, flush=True)
    subprocess.run([sys.executable, "-u", str(HERE / "analyze_fixed_gamma_sweep.py")],
                    cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
