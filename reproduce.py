"""Entry points for the manuscript's saved results and fresh numerical runs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "model_extensions/ons_operator_production"
STUDY = ROOT / "results/simulations/paper_q2_70pct_20261115"
ATTACHMENT = ROOT / "results/simulations/new_pv_battery_threshold_20261126"


def run_script(name, arguments=(), env=None):
    subprocess.run([sys.executable, str(CODE / name), *arguments], cwd=ROOT, check=True, env=env)


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for relative, expected in manifest["sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("File differs from release: " + relative)
    rows = json.loads((STUDY / "summary.json").read_text())
    assert len(rows) == 120
    assert len({(r["pv_share"], r["battery_ownership"], r["method"]) for r in rows}) == 120
    assert all(r["operator_feasible"] and r["optimizer_target_met"] for r in rows)
    with (STUDY / "summary.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 120
    reference = [r for r in rows if abs(r["pv_share"] - .0362836702330571) < 1e-12
                 and r["battery_ownership"] == 100]
    costs = {r["method"]: r["common_cost"] for r in reference}
    saving = 100 * (costs["baseline"] - costs["mfg"]) / (costs["baseline"] - costs["bess"])
    assert round(saving, 1) == 92.6
    print("Release hashes and 120 result records verified.")
    print(f"MFG share of BESS cost saving: {saving:.4f}%")
    dense=STUDY/'cost_recovery_5pct'
    if (dense/'validation.json').exists():
        points=json.loads((dense/'curve_summary.json').read_text())
        assert len(points)==100
        assert {(r['method'],r['battery_ownership']) for r in points} == {
            (m,p) for m in ('tou','mfg','vpp','bess','bmp') for p in range(5,101,5)}
        assert sum(r['marker_visible'] for r in points)==25
        for point in points:
            if point['marker_visible']:
                original=next(r for r in rows if r['pv_share']==point['pv_share'] and
                              r['battery_ownership']==point['battery_ownership'] and r['method']==point['method'])
                assert point['common_cost']==original['common_cost']
                assert point['recovery_percent']==original['recovery_full_percent']
        print('100 curve points and the unchanged 25 method markers verified.')
    attachment = json.loads((ATTACHMENT / 'summary.json').read_text())
    certificate = json.loads((ATTACHMENT / 'validation.json').read_text())
    assert len(attachment) == certificate['method_records'] == 52
    assert len({(r['pv_share'], r['attachment_percent'], r['method']) for r in attachment}) == 52
    assert all(r['dispatch_feasible'] for r in attachment)
    assert certificate['passed'] and certificate['all_dispatches_feasible']
    assert certificate['constant_household_preferences'] and certificate['legacy_pv_laws_fixed']
    assert certificate['mfg_certificates'] == 23
    assert certificate['maximum_price_residual'] <= 1e-6
    assert certificate['maximum_hjb_gap'] <= 1e-8
    for pv in (5, 7.5, 10):
        brackets = json.loads((ATTACHMENT / f'pv{pv:g}pct/thresholds.json').read_text())
        for bracket in brackets['mfg_crossings']:
            scores = {r['attachment_percent']: r['score'] for r in attachment
                      if abs(100*r['pv_share']-pv) < 1e-10 and r['method'] == 'mfg'}
            assert scores[bracket['failing_percent']] > certificate['reference_score']
            assert scores[bracket['passing_percent']] <= certificate['reference_score']
    diagnostics = json.loads((ATTACHMENT / 'analysis/validation.json').read_text())
    assert diagnostics['passed'] and diagnostics['input_files_unchanged']
    for relative, expected in diagnostics['input_sha256'].items():
        source = ROOT / relative.replace('\\', '/')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, relative
    print('52 new-PV attachment records, 23 MFG certificates and threshold brackets verified.')


def smoke():
    sys.path.insert(0, str(CODE))
    from paper_weight70 import Worker, REFERENCE, gamma_config, np, tou_tariff
    worker = Worker(ROOT / "checks/household_smoke", .25, np.linspace(0, 24, 289),
                    nb=11, nd=11, nt=25, pv_share=.0362836702330571,
                    initial_distribution=REFERENCE / "initial_distributions.csv",
                    exchange_scale=gamma_config(.0362836702330571, 25))
    try:
        response = worker.response(tou_tariff(np.linspace(0, 24, 289)))
        assert response["mass"] < 1e-10
        assert response["soc"] < 1e-8
        assert response["bellman"] < 1e-8
        print("Julia household solve, forward propagation and Python communication passed.")
    finally:
        worker.close()


def paper():
    for executable in ("pdflatex", "bibtex"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Install a LaTeX distribution and add {executable} to PATH.")
    build = ROOT / "checks/paper_build"
    build.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "exports/overleaf/ducking_the_curve_weight70.zip") as archive:
        archive.extractall(build)
    latex = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
    for command in (latex, ["bibtex", "main"], latex, latex):
        subprocess.run(command, cwd=build, check=True)
    print("Compiled manuscript:", build / "main.pdf")


def rerun(args):
    # Accepted numerical seeds initialize fresh solutions in a separate copy.
    sys.path.insert(0, str(CODE))
    from paper_weight70 import case_dir, cases
    selected = cases() if args.all else [(s, p) for s, p in cases()
                if abs(100 * s - args.solar) < 1e-8 and p == args.ownership]
    if not selected:
        raise ValueError("Choose a scenario in the supplied design.json.")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        raise ValueError("--name must be a single directory name.")
    destination = ROOT / "reruns" / args.name
    if destination.exists() and not args.resume:
        raise FileExistsError("Choose an unused --name for the fresh run.")
    if args.resume and not destination.exists():
        raise FileNotFoundError("No run exists with that --name; omit --resume to start it.")
    destination.parent.mkdir(exist_ok=True)
    selection_file = destination / "rerun_selection.json"
    if args.resume:
        if json.loads(selection_file.read_text()) != [list(pair) for pair in selected]:
            raise ValueError("Resume with the same scenario selection as the original run.")
    else:
        shutil.copytree(ROOT, destination,
                        ignore=shutil.ignore_patterns(".git", ".venv", "venv", "__pycache__", "reruns",
                                                      "checks"))
        for solar, ownership in selected:
            case = destination / case_dir(solar, ownership).relative_to(ROOT)
            for name in ["baseline", "mfg", "tou", "vpp", "bess", "bmp",
                         "benchmark_refresh", "vpp_solver"]:
                path = case / name
                if path.exists():
                    assert path.resolve().is_relative_to(destination.resolve())
                    shutil.rmtree(path)
            for name in ["weight70_complete.json", "benchmarks_refreshed.json"]:
                (case / name).unlink(missing_ok=True)
        selection_file.write_text(json.dumps(selected, indent=2))
    code = destination / "model_extensions/ons_operator_production"
    # Direct sequential calls bypass the production Windows file locks.
    script = ("import sys,json;sys.path.insert(0,sys.argv[1]);"
              "from run_paper_weight70 import _solve_case;"
              "from refresh_paper_benchmarks70 import _solve_case as benchmarks;"
              "from paper_weight70 import full_case;"
              "\nfor s,p in json.loads(sys.argv[2]):\n"
              " _solve_case(s,p,refresh_baseline=True)\n"
              " if full_case(s,p): benchmarks(s,p)\n")
    subprocess.run([sys.executable, "-c", script, str(code), json.dumps(selected)],
                   cwd=destination, check=True)
    print(f"Fresh solutions for {len(selected)} scenario(s) written to {destination}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["verify", "smoke", "paper"]:
        commands.add_parser(name)
    figures=commands.add_parser('figures')
    figures.add_argument('--curves',type=Path,help='Use curves from a separate fresh-curve output directory.')
    audit = commands.add_parser("validate")
    audit.add_argument("--resolve-lp", action="store_true",
                       help="Also resolve all 30 reference linear programs.")
    commands.add_parser('attachment-validate', help='Audit saved Section 7.3 outputs without new equilibria.')
    commands.add_parser('attachment-diagnostics', help='Rebuild Section 7.3 diagnostics without new equilibria.')
    curves=commands.add_parser('curves')
    curves.add_argument('--workers',type=int,default=1)
    curves.add_argument('--name',help='Recompute additional curve points in a separate reruns/name directory.')
    curves.add_argument('--audit',action='store_true',help='Recheck the extra curve trajectories and certificates.')
    fresh = commands.add_parser("rerun")
    selection = fresh.add_mutually_exclusive_group(required=True)
    selection.add_argument("--solar", type=float)
    selection.add_argument("--all", action="store_true", help="Solve all 27 ownership/PV scenarios.")
    fresh.add_argument("--ownership", type=int)
    fresh.add_argument("--name", default="fresh-case")
    fresh.add_argument("--resume", action="store_true", help="Continue an interrupted run with the same name and selection.")
    args = parser.parse_args()
    if args.command == "rerun" and not args.all and args.ownership is None:
        parser.error("--ownership is required with --solar")
    os.chdir(ROOT)
    if args.command == "verify":
        verify()
    elif args.command == "smoke":
        smoke()
    elif args.command == "paper":
        paper()
    elif args.command == "validate":
        run_script("analyze_paper_weight70.py", [] if args.resolve_lp else ["--partial"])
    elif args.command == 'attachment-validate':
        run_script('publish_new_pv_battery_threshold.py', ['--partial'])
    elif args.command == 'attachment-diagnostics':
        run_script('analyze_new_pv_attachment.py')
    elif args.command == 'curves':
        arguments=['--workers',str(args.workers)]
        if args.name:
            if Path(args.name).name!=args.name or args.name in ('.','..'):
                parser.error('--name must be a single directory name')
            arguments+=['--directory',str(ROOT/'reruns'/args.name)]
        if args.audit:arguments+=['--audit']
        run_script('cost_recovery_5pct.py',arguments)
    elif args.command == "figures":
        (ROOT / "exports/overleaf").mkdir(parents=True, exist_ok=True)
        run_script("prepare_paper_weight70_mechanisms.py")
        environment=os.environ.copy()
        if args.curves:environment['MFG_COST_RECOVERY_CURVES']=str(args.curves.resolve())
        run_script("publish_paper_weight70.py",env=environment)
    elif args.command == "rerun":
        rerun(args)


if __name__ == "__main__":
    main()
