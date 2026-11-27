"""Update current-run documentation after the numerical publication gate passes."""
from pathlib import Path
import csv,json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'

def main():
    decision=json.loads((OUT/'adoption.json').read_text())
    assert decision['numerical_validation']['passed']
    checks=decision['vpp_final_checks']
    status=['# Completed common 1/200 sweep','',
        'Adopted in the manuscript on 2 November 2026. All six mechanisms use the same frozen operator coefficients at 10%, 25%, 50%, 75% and 100% battery ownership among PV owners.',
        '', '| Ownership | Independent VPP gap upper bound | Minimum probe objective change |',
        '|---|---:|---:|']
    for r in checks:
        status.append(f"| {r['penetration']}% | {float(r['gap_upper']):.12e} | {float(r['minimum_probe_change']):.12e} |")
    status += ['',
        'All gaps meet the unchanged 1e-8 R$/population-household target. Both additional fresh-HJB perturbations pass at each level. MFG and BESS satisfy the actual 1e-6 R$/kWh price-residual tolerance at every level. These are finite-grid stationarity checks, not a global VPP optimum certificate.',
        '', 'The 50% case uses household-demand disaggregation, safeguarded Newton candidate generation, and further complete-policy weight corrections with fresh responses to the weighted mean signal. Its final objective is below the last feasible mixture objective. Inner records are in `pvowner50pct/vpp_newton_tracking` and `pvowner50pct/vpp_refinement_master`; the main VPP history retains the earlier feasible incumbents and the accepted corrections.',
        '', 'Historical failed attempts remain available for provenance. `source_hashes.json` and `source_snapshot/` describe the original attempt; `final_source_hashes.json` and `source_snapshot_final/` describe the completed numerical implementation. `validation.json` records the checks performed before publication; `adoption.json` and `paper_publication.json` record the subsequent manuscript update.',
        '', 'The theory section and theory appendix are byte-for-byte unchanged. The pre-adoption paper is preserved in `archives/before_smoothing200_adoption_20261102/paper/`.']
    (OUT/'STATUS.md').write_text('\n'.join(status)+'\n',encoding='utf-8')

    guide=ROOT/'docs/operator-rerun.md';s=guide.read_text(encoding='utf-8')
    s=s.replace('The commands below reproduce the **earlier smooth-operator equilibria**.',
        'The commands below reproduce the manuscript\'s **smooth-operator equilibria**, now using the common 1/200 coefficients.')
    s=s.replace('The original LP and affine notebooks remain historical benchmarks, not current results.',
        'The original LP supplies the separate MFG smoothing benchmark; affine notebooks remain historical.')
    begin=s.index('Selected configuration:');end=s.index('## Completed MFG smoothing sensitivity',begin)
    s=s[:begin]+'''Selected manuscript configuration: common entropy width 0.000625 R$/kWh,
barrier floor 5e-9 R$/kWh, water-kink width 1e-5 kWh/household, and reservoir
weight 5e-11 R$/household. These are 1/200 of the former coefficients.
Use `model_extensions/penetration_sweep/run_sweep.jl` for the manuscript sweep.
It now continues difficult VPP cases with active-set weight corrections and,
when needed, household-demand disaggregation and safeguarded Newton candidate
generation followed by complete-policy corrections.
Every path retains the same fresh-HJB 1e-8 policy-gap stopping test and two
independent perturbation probes. MFG and BESS use actual 1e-6 price residuals.
The older `scripts/run_operator_experiments.jl` driver is a historical
particle-based comparison and is not the manuscript reproduction entry point.

'''+s[end:]
    begin=s.index('This is a separate sensitivity experiment.')
    s=s[:begin]+'''The completed common-operator sweep is
`results/simulations/operator_penetration_smoothing200_20261101/`.
All five VPP cases pass the original stationarity tolerance and independent
fresh-HJB/probe checks; all six mechanisms use 1/200 in the paper. The matched
synchronization, private-incentive and nonowner-bill comparisons are in
`results/simulations/mechanism_comparisons_smoothing200_20261102/`.
The earlier failed attempts are retained but superseded by `STATUS.md`,
`vpp_final_checks.csv`, `validation.json` and `adoption.json` in the completed sweep.

To independently recheck the saved final trajectories and rebuild comparison assets:

```powershell
julia --startup-file=no --threads=4 model_extensions/mfg_smoothing_equilibria/finish_candidate.jl results/simulations/operator_penetration_smoothing200_20261101
python model_extensions/mechanism_comparisons/analyze.py results/simulations/operator_penetration_smoothing200_20261101 results/simulations/mechanism_comparisons_smoothing200_20261102
```

The original paper and configuration are preserved under
`archives/before_smoothing200_adoption_20261102/`. The theoretical section and
theory appendix are unchanged.
'''
    guide.write_text(s,encoding='utf-8')

    readme=ROOT/'model_extensions/mfg_smoothing_equilibria/README.md';s=readme.read_text(encoding='utf-8')
    begin=s.index('The manuscript now includes');end=s.index('From the project root',begin)
    s=s[:begin]+'''The manuscript now uses 1/200 consistently for all six main mechanisms at all five ownership levels. The completed VPP refinement passes the original 1e-8 fresh-HJB gap tolerance throughout; independent final checks and both perturbation probes pass. The common run is `results/simulations/operator_penetration_smoothing200_20261101/`; the regenerated mechanism illustrations are in `results/simulations/mechanism_comparisons_smoothing200_20261102/`. The theory section and theory appendix are unchanged. The shared production setting in `data/processed/operator/regularization.csv` matches the frozen common-run inputs.

The solver refinement is implemented in `vpp_resume.py`, `vpp_track.py`, `vpp_tracking_newton.py` and `vpp_refinement_master.py`, with certified export through `export_vpp.py`. They accept `--output` for another prepared sweep. `model_extensions/penetration_sweep/run_sweep.jl` invokes these refinements automatically when its initial VPP column solve does not pass. At 50%, the saved tracking seed used for Newton candidate generation is `vpp_tracking/newton_seed.npz`; all trial and certification histories are retained. This changes the numerical algorithm, not the VPP objective or stopping threshold.

'''+s[end:]
    s=s.replace('the current setting, 1/5,','the former setting, 1/5,',1)
    readme.write_text(s,encoding='utf-8')
    readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8')
    s=s.replace('The active implementation is in `src/` and `scripts/run_operator_experiments.jl`.',
        'The manuscript implementation is in `src/` and `model_extensions/penetration_sweep/`.')
    marker='commands are documented in `docs/operator-rerun.md`.'
    s=s.replace(marker,marker+' The current paper uses common 1/200 smoothing for all six mechanisms at all five ownership levels, with independently checked VPP stationarity. Results are in `results/simulations/operator_penetration_smoothing200_20261101/`.')
    readme.write_text(s,encoding='utf-8')
    print('Adoption documentation synchronized with passed numerical checks.')

if __name__=='__main__':main()
