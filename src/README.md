# Household and storage model

`MFGEnergyFlexibility.jl` loads the calibration, household costs, semi-Lagrangian HJB solver, coupling maps, fixed-point routines, and centralized storage controls. The [paper pipeline](../docs/reproducibility.md) calls this module through `model_extensions/ons_operator_production/household_worker.jl`.
