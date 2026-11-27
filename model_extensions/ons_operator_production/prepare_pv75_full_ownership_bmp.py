"""Compute the full-ownership BMP normalization for the 7.5% PV table."""
from pathlib import Path
import json
import subprocess
import sys

from paper_weight70 import STUDY, OUT, case_dir, core, loadcsv, np
from reporting import average, terms


def main():
    case = case_dir(.075, 100)
    destination = STUDY / "normalization/pv7.5pct_ownership100"
    destination.mkdir(parents=True, exist_ok=True)
    baseline = np.loadtxt(case / "households_production/baseline_full.csv", delimiter=",")[:-1]
    energy, power, *_ = np.loadtxt(case / "households_production/household_config.csv", delimiter=",")
    hours = np.arange(1000) * .024
    np.savetxt(destination / "baseline_input.csv", np.c_[hours, baseline], delimiter=",")
    subprocess.run([sys.executable, str(Path(__file__).with_name("solve_bmp_fixed_grid.py")),
                    str(destination), str(energy), str(power)], check=True)
    trajectory = loadcsv(destination / "bmp_qp.csv")
    baseline_mean = average(baseline, hours)
    exchange = average(trajectory["Q"], trajectory["hour"])
    operator = core.Operator(n=288, blocks=800, regional=True, ramp_mode="hourly_average")
    reference = np.loadtxt(OUT / "pvowner10pct/households_production/baseline.csv", delimiter=",")
    dispatch = operator.solve(operator.household_load(exchange, reference))
    operator.check(dispatch)
    report = dict(pv_share=.075, battery_ownership=100,
                  baseline_shape_stress=terms(baseline_mean, baseline_mean)["shape_stress"],
                  bmp_shape_stress=terms(exchange, baseline_mean)["shape_stress"],
                  regional_dispatch_feasible=True)
    (destination / "shape_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
