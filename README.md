# Ducking the Curve

Research code, processed model inputs and numerical results for *Ducking the
Curve: A Mean Field Game Model for Household Battery Incentives in Brazil's
Solar Transition*, by Wendell Oliveira.

Repository: https://github.com/Wendell0liveira/Ducking_the_Curve_MFG_Model

Start with paper/main.pdf. The published study has 120 method records at
PV adoption of 3.63%, 5%, 7.5% and 10%. Its reference result is that MFG
recovers 92.6% of the centralized BESS operating-cost saving at calibrated
PV adoption when every PV household owns a battery.
Section 7.3 adds 52 method records and 23 positive-storage MFG certificates
for batteries attached only to new PV installations. Its minimum passing
MFG attachment shares are 78.5%, 84.5% and 90% at total PV adoption of
5%, 7.5% and 10%, relative to today's 3.63% PV baseline without batteries.
The cost/recovery figure supplements these core records with 73 additional
method results, giving curves at every 5% battery-ownership increment while
retaining the original 25 visible method markers.

## Installation

Use Python 3.12 and Julia 1.12.6. Create a Python virtual environment.

    python -m venv .venv

Activate with .venv\Scripts\activate on Windows or
source .venv/bin/activate on Linux/macOS, then run

    python -m pip install -r requirements-lock.txt
    python -m pip check
    julia --startup-file=no --project=. -e "using Pkg; Pkg.instantiate(;allow_autoprecomp=false)"

Julia must be on PATH. Alternatively set the JULIA environment variable
to its executable (PowerShell: `$env:JULIA = 'C:/path/to/julia.exe'`;
Linux/macOS: `export JULIA=/path/to/julia`). Workers explicitly select this
repository's Julia project. requirements-lock.txt also pins transitive Python
dependencies; requirements.txt lists the direct dependencies.
The first Julia setup can take several minutes; packages compile when first used.
Numerical equations, coefficients and solver tolerances
are copied from the production source.

## Checking the supplied results

    python reproduce.py verify

This uses the Python standard library. It checks every released file
against manifest.json, the 120 unique core result records, their feasibility
and optimizer flags, and the headline cost-saving calculation. It also checks
the 52 new-PV attachment records, certificate limits, threshold brackets and
the inputs used in the shape-score diagnostics.

    python reproduce.py smoke

This runs the actual Julia household solver and forward propagation on
a small grid, checking Bellman consistency, probability and battery balance.
It checks the installation. Paper results use the full 141 by 141 state
grid, 1,000 household intervals and 288 operator intervals.

    python reproduce.py validate

This runs the production numerical auditor on saved trajectories,
certificates and dispatch inputs. It independently reconstructs physical
feasibility and costs for all accepted cases. It writes partial_validation.json,
whose checked_records must be 120 and optimizer_certificates must be 59.
The auditor names this a partial report because it skips resolving the LPs.
To also resolve all 30 reference linear-program comparisons, run

    python reproduce.py validate --resolve-lp

This additional calculation can take substantial time. It writes refreshed
reports in the study directory. Run verify first, since regenerating files
can change their recorded hashes.

## Regenerating figures and tables

    python reproduce.py figures

This regenerates the principal Results figures and tables from saved
trajectories, including the same matched household paths, and creates
exports/overleaf/ducking_the_curve_weight70.zip. Supporting calibration
figures are supplied with the manuscript. For PDF compilation, extract that
archive and run pdflatex main, bibtex main, pdflatex main, pdflatex main, or run

    python reproduce.py paper

The command builds the standalone package in checks/paper_build/main.pdf.
A LaTeX distribution with pdflatex and bibtex on PATH and the packages listed
in paper/main.tex is needed. Package installation needs internet access;
the simulation and saved-result checks run locally after installation.
After fresh solutions, this command also recomputes household-policy replays
whose source solutions changed. It preserves the seeded demand paths and
rebuilds the VPP mixture files from the accepted solution.

## Fresh numerical solutions

    python reproduce.py rerun --solar 3.62836702330571 --ownership 25 --name reference25

The command creates an isolated copy under reruns/reference25, removes the
selected case's cached method solutions, solves MFG, ToU and VPP, and refreshes
BESS and BMP where the scenario includes those methods. The initialization
uses supplied numerical seeds. Each optimizer performs fresh household or
dispatch evaluations and applies its production stopping criteria.
Full-grid runs are computationally expensive. Runtime depends on hardware
and the case. Repeating the command with a new name creates another run.
To continue an interrupted run, repeat its command with --resume.

To rerun the complete published scenario union in one isolated directory:

    python reproduce.py rerun --all --name full-paper
    python reruns/full-paper/reproduce.py validate --resolve-lp
    python reruns/full-paper/reproduce.py curves --name fresh-curves
    python reruns/full-paper/reproduce.py figures --curves reruns/fresh-curves
    python reruns/full-paper/reproduce.py paper

The full campaign solves all 27 ownership/PV scenarios sequentially. Existing
seed trajectories initialize the optimizers; no-storage dispatches are solved
again too. BESS and BMP are solved again for each all-method case.
Accepted scientific results remain in the release directory; fresh outputs
are written under reruns/. Do not run verify on regenerated files expecting
their bytes to match the release: solver roundoff, plot metadata and ZIP
timestamps can differ. Use validate to assess regenerated numerical results.

Use --solar 5, 7.5 or 10 for higher PV adoption. The combinations in
results/simulations/paper_q2_70pct_20261115/design.json define the available
cases and methods. For example, --solar 10 --ownership 25 is an all-method
comparison. Inspect each fresh case's convergence certificates before
comparing its trajectories with the supplied results. VPP and BESS
certificates establish stationarity under their stated objectives.

## Five-percentage-point cost/recovery curves

The curve calculations are stored separately in
results/simulations/paper_q2_70pct_20261115/cost_recovery_5pct/.
curve_coordinates.csv contains all 100 method/ownership coordinates and
identifies the 25 visible method markers. Their coordinates are unchanged
from the core results; the no-battery star is also unchanged.

    python reproduce.py curves --audit

This independently checks the additional household trajectories, regional
dispatches, costs and optimizer certificates, then redraws the curve plot.
To recompute the extra cases in an empty output directory, use

    python reproduce.py curves --name fresh-curves

The fresh results and their plot are written under reruns/fresh-curves/.
To build the paper with those freshly computed curves, run
`python reproduce.py figures --curves reruns/fresh-curves`, then
`python reproduce.py paper`.
Repeating that command resumes its unfinished cases. The default is one
full-grid case at a time to limit memory use; --workers 2 permits two on
machines with sufficient RAM. The original core solutions initialize the
new optimizations. Interpolation supplies initial guesses only; the plotted
coordinates are certified numerical results. The common no-storage dispatch
and the full-ownership BMP recovery denominator are the supplied reference
values, shared with the main study.

## Section 7.3: batteries with new PV installations

The separate study is in
results/simulations/new_pv_battery_threshold_20261126/. Existing PV remains
without batteries. Only the fraction of new systems receiving batteries
changes, with fixed household preferences, battery sizing and operator inputs.

    python reproduce.py attachment-validate

This independently checks the saved cohort laws, household certificates,
dispatch feasibility and scores. It does not solve new MFG equilibria.

    python reproduce.py attachment-diagnostics

This regenerates the five-minute profiles, shape decomposition, analytical
ToU optima, equilibrium-price and battery-flow comparisons from saved outputs.
The analysis/ directory includes NUMERICAL_FINDINGS.md, machine-readable
tables and six vector PDF figures. Run verify before regeneration; generated
files can have different metadata and hashes.

The full new-installation solver and publisher are
model_extensions/ons_operator_production/new_pv_battery_threshold.py and
publish_new_pv_battery_threshold.py. The solver resumes completed cases;
running it on the supplied study does not constitute a fresh campaign.
Battery-sizing sensitivities were not run and are not included as results.

## Code and data map

- src/ contains household dynamics, costs, HJB minimization and related Julia routines.
- model_extensions/ons_operator_production/ contains the regional dispatch,
  MFG and VPP solvers, centralized benchmarks, auditing and plotting.
- model_extensions/ons_fine_dispatch/ contains the comparison LP and regional inputs.
- data/ contains the processed demand and PV profiles used by the household model.
- results/simulations/paper_q2_70pct_20261115/ contains the accepted results,
  case inputs, response evaluations, complete-policy mixtures and certificates.
- results/simulations/new_pv_battery_threshold_20261126/ contains the separate
  Section 7.3 experiment, attachment thresholds and diagnostic outputs.
- Other result directories supply numerical seeds and reference inputs required
  by the production entry points. Their directory dates record provenance.
- supplementary/ retains the simulation-design description, additional
  cost/recovery coordinates and private-incentive analysis removed during
  manuscript shortening.
- manifest.json records the exported file hashes and publication constants.

The model consumes the supplied processed inputs directly. ANEEL, ONS,
PPH/PROCEL, PVGIS and Low Carbon London provide the calibration evidence
described and cited in the manuscript. DATA_SOURCES.md describes the
processed inputs and calibration evidence.

See VERIFICATION.md for the clean-environment checks actually performed and
their limits. The supported entry point for the manuscript is reproduce.py;
the extension directories also retain historical exploration scripts.

## Manuscript repository link

The URL is configured in paper/repository.tex and included in the manuscript.
Until the package is pushed, its availability statement says "prepared for
public release". Once the materials are publicly accessible, change that
phrase to "available" in paper/sections/code_availability.tex and rebuild.
Keep Manifest.toml and the supplied result and input files in the uploaded
version so the checks remain usable.
