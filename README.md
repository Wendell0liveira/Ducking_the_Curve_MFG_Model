# Ducking the Curve

Research code, model inputs and numerical results for Wendell Oliveira's
*Ducking the Curve: A Mean Field Game Model for Household Battery Incentives*.

Start with [the manuscript](paper/main.pdf) or the
[standalone Overleaf package](exports/overleaf/ducking_the_curve_cemig.zip).

## Cemig calibration

The fixed time-of-use tariff uses price differences from Cemig's B1
residential Tarifa Branca under the green flag. A common shift matches the
reference net bill under MFG. The simulated off-peak, intermediate and peak
prices are R$0.945, R$1.348 and R$1.931 per kWh. MFG and VPP use the same
retail mapping of the dispatch price. Calibration and bill-matching checks
are supplied with the main study.

At 5%, 7.5% and 10% household PV penetration, the first passing MFG battery
attachment rates are 79%, 85% and 91% of new installations. At each threshold,
the tested value half a percentage point lower misses the no-storage
reference shape score. At 10% PV with batteries on every new installation,
daily operating cost falls 16.3% under MFG and 16.4% under ToU relative to
the current fleet without storage. The repository includes this
[supplementary cost comparison](paper/figures/results_study/08_new_pv_cost.pdf).

## Reproducing the release

| Command | Output |
| --- | --- |
| `python reproduce.py verify` | Checks release hashes, the tariff and bill match, saved numerical evidence, attachment brackets and cost coordinates. Uses the standard library. |
| `python reproduce.py figures` | Redraws the tariff, matched household operation, current-PV demand and prices, cost–recovery plot and new-PV operating-cost figure in `checks/figures/`. |
| `python reproduce.py attachment-costs` | Evaluates the saved ToU demand paths with the regional dispatch solver and checks the cost coordinates against the paper. Writes `checks/policy_operating_costs.csv`. |
| `python reproduce.py paper` | Compiles the standalone Overleaf package in `checks/paper_build/`. Requires pdfLaTeX and BibTeX. |

For the figure and dispatch commands, use Python 3.12 and install the pinned
Python packages with `python -m pip install -r requirements-lock.txt`.
The figure and cost commands use saved household trajectories and do not
require Julia or a fresh equilibrium run. The Julia source, project and
manifest document the household model used to generate those trajectories.

## Data and code

- [Main Cemig results](results/simulations/paper_cemig_q2_restored_20261130) include 120 method records, tariff checks, reference dispatch comparisons and the dense ownership curves.
- [New-PV experiment](results/simulations/new_pv_cemig_q2_restored_20261130) includes 58 method records, 26 MFG certificates and the failing/passing threshold brackets at each PV share.
- [Cost coordinates](results/simulations/new_pv_cemig_q2_restored_20261130/analysis/policy_operating_costs.csv) give physical dispatch cost and battery wear in R$ per household per day for all 56 plotted points. [The cost evaluator](paper/evaluate_attachment_costs.py) uses the same dispatch formulation for the saved ToU and MFG demand paths.
- [Data sources](DATA_SOURCES.md) identifies the processed inputs and [verification notes](VERIFICATION.md) record the checks on this release.

The previous calibration and its full-run instructions are recorded in
[the previous release](https://github.com/Wendell0liveira/Ducking_the_Curve_MFG_Model/tree/34e71ae2e0f55e33140321b47cf303c34ca73c5e).
