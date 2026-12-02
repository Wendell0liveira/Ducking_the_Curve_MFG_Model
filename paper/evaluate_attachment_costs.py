"""Price the saved new-PV demand paths on the paper's common operating-cost basis."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_extensions/ons_operator_production"))
from reporting import average
from smooth_dispatch import SmoothOperator, np

STUDIES = ROOT / "results/simulations"
CURRENT = STUDIES / "paper_cemig_q2_restored_20261130"
GROWTH = STUDIES / "new_pv_cemig_q2_restored_20261130"


def stored_cost(folder):
    with (folder / "summary.csv").open() as stream:
        row = next(csv.DictReader(stream))
    physical, wear = float(row["physical_cost"]), float(row["throughput_cost"])
    assert np.isclose(physical + wear, float(row["common_cost"]), atol=1e-12, rtol=0)
    return physical, wear


def evaluate(output):
    design = json.loads((GROWTH / "design.json").read_text())
    assert json.loads((GROWTH / "validation.json").read_text())["passed"]
    reference = CURRENT / "reference/pvowner25pct"
    baseline = np.loadtxt(reference / "households_production/baseline.csv", delimiter=",")
    wear_rate = json.loads((CURRENT / "design.json").read_text())["wear_brl_kwh"]
    with (GROWTH / "policy_plot_coordinates.csv").open() as stream:
        points = list(csv.DictReader(stream))
    rows = []
    op = SmoothOperator(n=design["operator_intervals"], entropy=design["entropy"],
                        barrier=design["barrier"])
    op.retain_sensitivity = False
    op.native_iteration_limit = 1500
    op.newton_iteration_limit = 500
    with TemporaryDirectory() as temporary:
        op.cache_path = Path(temporary) / "dispatch.npz"
        for point in points:
            method = point["method"]
            folder = (ROOT / Path(point["source"].replace("\\", "/"))).parent
            if method == "mfg" or (folder / "dispatch.csv").exists():
                physical, wear = stored_cost(folder)
            else:
                assert json.loads((folder / "attachment_feasibility.json").read_text())["feasible"]
                trajectory = np.genfromtxt(folder / "trajectory.csv", delimiter=",", names=True)
                q = average(trajectory["Q"], trajectory["hour"])
                with np.load(folder / "response.npz") as response:
                    np.testing.assert_allclose(q, response["q"], atol=1e-9, rtol=0)
                with np.load(folder.parent / "mfg/coupled_checkpoint.npz") as warm:
                    op.previous = dict(v=warm["dispatch_v"], b=warm["dispatch_b"])
                dispatch = op.solve(q, baseline, sensitivity=False)
                assert dispatch["balance_error"] < 1e-8 and dispatch["stationarity"] < 1e-8
                assert dispatch["reserve_margin_gw"] > -1e-8
                physical = dispatch["physical_cost"]
                wear = wear_rate * 24 * trajectory["absolute_power"].mean()
            print(method, point["pv_share"], point["new_pv_battery_percent"], physical + wear, flush=True)
            rows.append(dict(method=method, pv_share=point["pv_share"],
                             new_pv_battery_percent=point["new_pv_battery_percent"],
                             physical_cost=physical, throughput_cost=wear, common_cost=physical + wear))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=GROWTH / "analysis/policy_operating_costs.csv")
    evaluate(parser.parse_args().output)
