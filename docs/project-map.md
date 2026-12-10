# Repository map

- `paper/` contains the manuscript, bibliography and released figures and tables.
- `src/` implements the household HJB solver, calibration, coupling and metrics.
- `model_extensions/ons_operator_production/` runs the paper's scenario, validation and publication pipelines.
- `model_extensions/ons_fine_dispatch/` implements the regional dispatch benchmark. Its inputs and the operator parameters are included as calibrated JSON.
- `data/` documents and stores model-ready inputs. `results/` holds the published trajectories, certificates, and solver starting points.
- `poster/`, `poster2/` and `tarifa_hora_certa/` contain editable outreach materials and compiled PDFs. `presentation/` contains the presentation PDF.
