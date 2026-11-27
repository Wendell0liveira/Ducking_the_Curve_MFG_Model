# Data and numerical provenance

The reproduction starts from processed model inputs. Re-estimating the
empirical calibration from all underlying raw records is a separate step.
Institutional source references and calibration choices are documented
in Section 6 and Appendix C of the manuscript.

| Input | Included location | Role |
|---|---|---|
| PPH/PROCEL daily shape | data/raw/pph/pph_2019_powerbi_main_demand_curve.csv | Fixed residential demand profile |
| PVGIS solar profile | data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv | Fixed deterministic PV generation |
| Operator calibration | model_extensions/grid_operator_calibration/data/parameters.json | Thermal fleet and common dispatch parameters |
| Regional ONS calibration | model_extensions/ons_fine_dispatch/data/regional.json | Four subsystems, reservoirs, interchanges and operating envelopes |
| Initial joint distributions | Study reference/initial_distributions.csv and growth/pv*pct/initial_distributions.csv | Demand/type populations at each PV share |
| Calibration constants | src/calibration.jl | Demand level, volatility, household types and battery parameters |

Low Carbon London observations support the demand-volatility calibration.
The fitted parameter and comparison figure are included. The raw household
meter records are represented by the calibrated model. The raw ANEEL
registries and ONS download archives are likewise represented here by the
processed inputs consumed by the simulations.

The accepted campaign uses quadratic numerator 0.112 and a fixed ToU uplift
of 0.4364980492201643 R$/kWh. The latter matches the net bill on the same
no-battery exchange profile under ToU and the reference MFG price at 25%
battery ownership, including export credits. Tariff levels, grids,
regularization, shape normalization and scenario coverage are recorded in
the study's design.json, tou_tariff_calibration.json and validation.json.

Python packages are pinned in requirements.txt. Julia packages are
recorded in Project.toml and Manifest.toml. Solver outcomes can differ
slightly across platforms or numerical-library versions. Compare physical
constraints, residuals, stationarity gaps and reported outcomes using the
documented tolerances.

The 7.5% full-ownership table reports the available ToU and MFG cases.
Their recovery uses the BMP shape benchmark stored under the active study
normalization/pv7.5pct_ownership100 folder. Recompute this benchmark with
python model_extensions/ons_operator_production/prepare_pv75_full_ownership_bmp.py.
The saved QP diagnostics and regional feasibility check accompany it.
