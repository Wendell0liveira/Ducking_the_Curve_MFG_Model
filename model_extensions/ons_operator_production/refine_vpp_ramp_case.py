"""Isolated coupled re-solves at 201x201 household states and 2000 controls."""
from diagnose_vpp_ramps import *
import sys
import run_all
import vpp_hull
from mfg_newton import equilibrium_newton

NB_REF = 201
ND_REF = 201
NT_REF = 2000
STUDY = OUT / "refined_nb201_nd201_nt2000"
FOLDER = STUDY / "pvowner100pct"


def setup():
    prepare()
    STUDY.mkdir(exist_ok=True)
    FOLDER.mkdir(exist_ok=True)
    law = REFERENCE / "initial_distributions.csv"
    shutil.copy2(law, STUDY / law.name)
    design = dict(diagnostic_only=True, battery_ownership_percent=100, pv_share=REFERENCE_SHARE,
                  Nb=NB_REF, Nd=ND_REF, household_intervals=NT_REF, operator_intervals=288,
                  gamma="unchanged current full-ownership gamma", entropy=.0125, barrier=5e-9,
                  coupling="unchanged energy-preserving averages and adjoints",
                  source_solution_sha256=digest(REFERENCE / "pvowner100pct/vpp/solution.npz"))
    save_json(STUDY / "design.json", design)
    production = FOLDER / "households_production"
    if not production.exists():
        source = OUT / "current_vpp100/replay_nb201_nd201_nt2000"
        assert json.loads((source / "result.json").read_text())["bellman"] < 1e-8
        shutil.copytree(source, production)
        msource = OUT / "current_mfg100/replay_nb201_nd201_nt2000"
        assert json.loads((msource / "result.json").read_text())["bellman"] < 1e-8
        assert digest(source / "household_config.csv") == digest(msource / "household_config.csv")
        assert digest(source / "baseline.csv") == digest(msource / "baseline.csv")
        for prefix in ["request", "response", "full_response", "checks"]:
            shutil.copy2(msource / f"{prefix}_1.csv.gz", production / f"{prefix}_2.csv.gz")
        shutil.copy2(REFERENCE / "pvowner100pct/household_coefficients.csv", FOLDER / "household_coefficients.csv")
        save_json(STUDY / "seeds.json", dict(fresh_refined_hjb=True,
                  sources=[str(source.relative_to(ROOT)), str(msource.relative_to(ROOT))]))
    # The production exporter already derives time and accounting from the full
    # response; adapt its interval averaging and state-grid metadata locally.
    run_all.full_price = lambda values, edges: run_all.core.average_saved(
        values, edges[:-1], np.linspace(0, 24, NT_REF+1))
    run_all.NB = NB_REF
    run_all.ND = ND_REF


def solve_vpp():
    def refined_worker(*args, **kwargs):
        return Worker(*args, nb=NB_REF, nd=ND_REF, nt=NT_REF+1, **kwargs)
    vpp_hull.Worker = refined_worker
    sys.argv = ["vpp_hull.py", "--solar", str(100*REFERENCE_SHARE), "--pct", "100",
                "--case-dir", str(FOLDER)]
    vpp_hull.main()
    path = FOLDER / "vpp/adoption_certificate.json"
    cert = json.loads(path.read_text())
    assert cert["passed"] and cert["first_order_gap"] < 1e-8
    cert.update(control_steps=NT_REF, Nb=NB_REF, Nd=ND_REF, diagnostic_refined_grid=True)
    save_json(path, cert)
    summarize("vpp")


def solve_mfg():
    if (FOLDER / "mfg/summary.csv").exists():
        summarize("mfg")
        return
    worker = None
    try:
        gamma = float(np.loadtxt(FOLDER / "households_production/household_config.csv", delimiter=",")[3])
        op = BillOperator(n=288)
        op.centrality_tolerance = 1e-6
        op.balance_tolerance = 1e-13
        op.retain_sensitivity = True
        worker = Worker(FOLDER / "households_production", 1., op.edges,
                        nb=NB_REF, nd=ND_REF, nt=NT_REF+1, pv_share=REFERENCE_SHARE,
                        initial_distribution=STUDY / "initial_distributions.csv", exchange_scale=gamma)
        reference = np.loadtxt(REFERENCE / "pvowner100pct/households_production/baseline.csv", delimiter=",")
        op.op.reference += op.op.weights[:, None]*op.S*(worker.baseline-reference)
        seed = np.load(REFERENCE / "pvowner100pct/mfg/solution.npz")["price"]
        r, d, cert = equilibrium_newton(worker, op, FOLDER / "mfg", seed)
        run_all.export(FOLDER, "mfg", r, d, op, d["price"], *worker.config[:2], cert)
        summarize("mfg")
    finally:
        if worker: worker.close()


def summarize(method):
    sol = np.load(FOLDER / method / "solution.npz")
    baseline = np.loadtxt(FOLDER / "households_production/baseline.csv", delimiter=",")
    summary = next(__import__("csv").DictReader((FOLDER / method / "summary.csv").open()))
    result = dict(method=method, Nb=NB_REF, Nd=ND_REF, household_intervals=NT_REF,
                  **terms(sol["q"], baseline),
                  first_order_gap=float(summary["first_order_gap"]),
                  collective_bill_objective=float(summary["collective_bill_objective"]),
                  common_cost=float(summary["common_cost"]),
                  bellman_error=float(summary["bellman_error"]), mass_error=float(summary["mass_error"]))
    assert result["first_order_gap"] < 1e-8 and result["bellman_error"] < 1e-8
    save_json(STUDY / f"{method}_result.json", result)
    print("REFINED COUPLED RESULT", result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["vpp", "mfg", "both"], default="both")
    parser.add_argument("--skip-optional-newton", action="store_true")
    args = parser.parse_args()
    setup()
    if args.skip_optional_newton:
        import vpp_newton_column
        vpp_newton_column.propose = lambda *args, **kwargs: None
        print("Skipped optional Newton policy proposals; unchanged objective and fresh-oracle acceptance checks", flush=True)
    if args.method in ["vpp", "both"]: solve_vpp()
    if args.method in ["mfg", "both"]: solve_mfg()


if __name__ == "__main__": main()
