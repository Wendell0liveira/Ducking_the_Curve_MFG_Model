# Data and numerical provenance

Section 6 of the manuscript describes the calibration sources. The simulations
use the processed inputs below.

| Input | Included location | Role |
|---|---|---|
| PPH/PROCEL daily shape | `data/raw/pph/pph_2019_powerbi_main_demand_curve.csv` | Residential demand profile |
| PVGIS solar profile | `data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv` | Deterministic PV output per installed kWp |
| ONS operator calibration | `model_extensions/grid_operator_calibration/data/parameters.json` and `model_extensions/ons_fine_dispatch/data/regional.json` | Thermal fleet, reservoirs, interchanges and regional operating envelopes |
| Cemig B1 Tarifa Branca, green flag | Main study `design.json` and `matching_checks.json` | Observed rate differences, model hours, bill-matching shift and simulated rates |
| Household distributions and calibration | Main study `reference/initial_distributions.csv`, `growth/pv*pct/initial_distributions.csv` and `src/calibration.jl` | Demand and PV populations, volatility and battery sizing |

The [Cemig tariff schedule](https://www.cemig.com.br/valores-e-tarifas/tarifas-vigentes/)
provides the differences among rates. The fitted shift matches the ToU and MFG
net bills on the same no-battery profile at 3.63% PV adoption and 25% battery
ownership among PV owners. The underlying household exchange numerator is
0.291648. Low Carbon London, ANEEL and ONS raw records are represented by
processed inputs and fitted parameters.

The new-PV results contain the cohort compositions, demand paths, dispatch
feasibility checks, attachment brackets and score diagnostics.
`analysis/policy_operating_costs.csv` adds the physical dispatch cost and
battery wear for the scenarios shared by the load-shape and cost figures.
The comparison uses the current 3.63% PV fleet without storage as its reference.
The ToU cost evaluator dispatches the regional system against the saved
household trajectories and uses each case's battery throughput to compute wear.
