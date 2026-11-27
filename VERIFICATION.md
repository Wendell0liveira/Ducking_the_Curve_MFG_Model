# Clean-environment verification

Tested on November 22, 2026 on Windows x86_64, using a relocated repository
copy, Python 3.12.6 in a new virtual environment with system packages disabled,
and Julia 1.12.6 with an initially empty package depot. PYTHONPATH was cleared.
Python dependencies were installed from public package distributions. The
complete tested Python environment is pinned in requirements-lock.txt.
The Julia manifest was synchronized without changing package versions.

The following checks passed:

- Python dependency installation, import isolation and `pip check`.
- Julia package installation and the actual household-solver smoke test,
  including Bellman consistency, probability conservation and battery balance.
- Independent auditing of all 120 supplied method records, all 59 optimizer
  certificates, 59 physical reconstructions and 16 BMP primal-dual checks.
- Fresh solutions of all 30 reference dispatch LP comparisons through
  `python reproduce.py validate --resolve-lp`.
- A fresh full-grid reference case at 25% battery ownership: no-storage
  dispatch, MFG, ToU, VPP, BESS and BMP. The household grid was 141 by 141,
  with 1,000 household intervals and 288 operator intervals. The maximum
  absolute common-cost difference from the supplied case was 3.96e-7.
  The MFG price residual was 2.06e-8, the VPP oracle gap was 6.62e-10,
  the BESS oracle gap was 1.70e-11 and the BMP primal-dual gap was 4.54e-12.
- Resuming that case and independently auditing the results with its fresh
  solutions substituted for the supplied ones.
- Regenerating the principal figures, tables and standalone Overleaf package.
  The tables regenerated from supplied results matched the supplied tables.
  Changed solutions also triggered fresh household-policy replays while
  retaining the identical seeded demand paths.
- Compiling the standalone manuscript with the installed MiKTeX distribution:
  43 pages, with no undefined references or citations. Household-operation
  and PV-growth pages were rendered and visually inspected.

The numerical evidence and software versions are recorded in
reproducibility/clean_environment_20261122.json.

## Five-percentage-point cost/recovery curves

The refined figure uses 20 computed ownership levels (5% through 100%) for
each of ToU, MFG, VPP, BESS and BMP. The original 25 method-marker coordinates
and the no-storage star are unchanged. The extension adds 73 method results;
all 75 method records in its 15 additional ownership folders were checked
(including two supplied MFG records reused at 5% and 15%).

The added cases retain the 0.7 exchange-weight factor, fixed adjusted ToU
tariff and full production grids. Maximum MFG price residual: 8.08e-7;
maximum VPP oracle gap: 9.61e-9; maximum BESS oracle gap: 2.60e-9.
Reconstructed physical costs agree within 8.89e-16 R$/household/day;
maximum regional balance error is 3.02e-12. All thresholds remain those
used for the original results.

The rendered Matplotlib artists were checked directly: both panels contain
five 20-point lines, exactly 25 original method markers and one baseline
star, with no intermediate markers. The evidence is in the study's
cost_recovery_5pct/validation.json and plot_artist_validation.json. The paper
and standalone Overleaf package were rebuilt with the refined figure.

The exported copy also passed `python reproduce.py curves --audit` and
`python reproduce.py figures` in the isolated Python environment with
an empty PYTHONPATH. The regenerated Overleaf archive includes all
100 certified curve coordinates. This integration check is recorded
in reproducibility/cost_recovery_5pct_20261122.json.

## New-PV battery attachment revision

The November 27 release refresh includes the current Section 7.3 experiment,
its saved numerical outputs and diagnostic figures, and the revised manuscript.
These additions postdate the November 22 clean-environment campaign above.
They have not been rerun in that clean environment. Their production checks
are recorded in results/simulations/new_pv_battery_threshold_20261126/validation.json:
52 dispatch-feasible method records and 23 positive-storage MFG certificates,
with fixed household preferences and the legacy PV fleet unchanged.
analysis/validation.json records the independent score reconstruction and
analytical ToU checks against the saved trajectories.

`python reproduce.py verify` covers the new records, threshold brackets and
diagnostic input hashes. `attachment-validate` reconstructs feasibility and
certificates from saved outputs; `attachment-diagnostics` regenerates the
additional analysis without new equilibrium solves.

On November 27, `verify` and `attachment-validate` passed in this refreshed
export. The latter used the existing pinned Python environment from the
November 22 check, with PYTHONPATH cleared; it did not repeat environment
installation or solve new equilibria. All 52 saved method records passed,
including 23 MFG certificates. Maximum price residual: 8.67e-7 R$/kWh;
maximum HJB gap: 1.40e-14 R$/household/day. The record is
reproducibility/new_pv_attachment_20261127.json.

## Scope

All original core results were audited, and one complete full-grid scenario was
solved again in the clean environment. The entire 27-scenario campaign was
not recomputed for this check. `python reproduce.py rerun --all --name full-paper`
provides that sequential run; append `--resume` to continue an interrupted run.
Linux and macOS execution have not been tested. LaTeX used the installed
toolchain, with a separate writable cache.

Fresh runs use supplied numerical warm starts. VPP and BESS certificates
establish their stated stationarity conditions, without asserting global
optimality. Numerical outputs can differ slightly because of roundoff and
stopping tolerances; plots and ZIP archives also contain changing metadata.
Use `verify` before regeneration to check release bytes, and `validate`
after regeneration to check numerical correctness.

The archived source_hashes.json and final_source_audit.json describe the
original production campaign. The root manifest.json records this release,
including packaging adaptations: portable Julia launchers with an explicit
project, a fresh-baseline option, optional manuscript archiving, and automatic
refreshing of household replays. Model coefficients, objectives and solver
tolerances remain those used for the paper.
