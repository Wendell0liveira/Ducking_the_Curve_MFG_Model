# Numerical output

The release uses the 0.025 R$/kWh entropy campaign.

| Directory under `simulations/` | Contents |
|---|---|
| `paper_cemig_ten_types_common_entropy0025/` | Core scenarios and dense ownership sweep. Includes method summaries, trajectories, solution arrays, certificates, matched-household replay paths, and regional LP checks. |
| `new_pv_cemig_ten_types_common_entropy0025/` | New-PV attachment scenarios, uptake brackets, and ToU shape tests. |
| `paper_cemig_ten_types_common/`, `new_pv_cemig_ten_types_common/` | Starting trajectories, dispatch points, and VPP policy initialization from the lower-entropy campaign. |
| Other retained subdirectories | Frozen calibration inputs, a reference price used for the Cemig transform, and the saved inputs used by the Tarifa Hora Certa figures. |

See [reproduction instructions](../docs/reproducibility.md) and [data sources](../data/README.md).
