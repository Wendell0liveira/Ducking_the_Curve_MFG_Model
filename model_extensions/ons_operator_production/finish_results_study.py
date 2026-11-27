"""Reproduce and preserve the active three-subsection, seven-figure results."""
from results_study import *


def main():
    if (ROOT/'results/simulations/paper_q2_70pct_20261115/validation.json').exists():
        subprocess.run([sys.executable,str(HERE/'finish_paper_weight70.py'),*sys.argv[1:]],cwd=ROOT,check=True)
        return
    if (ROOT/'results/simulations/paper_q2_10pct_20261110/validation.json').exists():
        subprocess.run([sys.executable,str(HERE/'finish_paper_weight10.py'),*sys.argv[1:]],cwd=ROOT,check=True)
        return
    parser=argparse.ArgumentParser();parser.add_argument('--publish-only',action='store_true');args=parser.parse_args()
    if args.publish_only:
        assert json.loads((STUDY/'validation.json').read_text())['passed']
        assert json.loads((STUDY/'status.json').read_text())['complete']
    scripts=['publish_results_study.py'] if args.publish_only else [
        'run_results_study.py','analyze_results_study.py','publish_results_study.py']
    for script in scripts:
        subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,check=True)
    source=STUDY/'source_snapshot';source.mkdir(exist_ok=True)
    sources=list(HERE.glob('*.py'))+[HERE/'household_worker.jl']+list((ROOT/'src').glob('*.jl'))
    sources += [ROOT/'Project.toml',ROOT/'Manifest.toml',
                ROOT/'requirements-operator.txt',
                ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
                ROOT/'model_extensions/mfg_smoothing_equilibria/household_jvp.jl',
                ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',
                ROOT/'model_extensions/ons_fine_dispatch/data/regional.json',
                ROOT/'model_extensions/grid_operator_calibration/data/parameters.json',
                OLD/'inputs/initial_distributions.csv',
                ROOT/'data/raw/pph/pph_2019_powerbi_main_demand_curve.csv',
                ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
    hashes={}
    for path in sources:
        relative=path.relative_to(ROOT);dest=source/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (STUDY/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    (STUDY/'README.md').write_text('''# Three-subsection Results study

The main Results section has exactly seven figures:

1. One medium-PV household operating under its MFG settlement price:
   price, grid exchange, battery power and state of charge.
2. The same household, PV and demand realization across ToU, frozen
   baseline price, MFG and one assigned complete VPP policy.
3. Conditional mean grid exchange for small-, medium- and large-PV
   battery owners. Type-weighted means reproduce the saved population.
4. Net demand at current PV adoption across methods and ownership levels.
5. Corresponding operator marginal prices; ToU's tariff and the VPP
   optimization signal are distinct quantities, as the caption states.
6. Recovery versus common operating cost at current PV adoption.
7. PV growth at 3.63%, 5%, 7.5% and 10%, plotting MFG demand at 5%, 15%,
   25%, 50% and 100% conditional battery ownership against the no-battery
   baseline. A 75% case is also checked to bracket nonnegative exchange.

The PV-growth results table compares ToU, MFG, VPP, BESS and BMP at
25% battery ownership. Its recovery benchmark is BMP at that share, with
a separate denominator for each PV share. The current-PV trade-off
retains its original full-ownership benchmark. Both percentages are
explained in the manuscript. The table includes common cost, cost
savings, recovery and the absolute five-minute maximum ramp.

The new 7.5% cases and all missing 5%/15% ownership MFG cases are solved
directly on the original grids and with the original tolerances. The
operator, PV availability, generation floors and curtailment treatment
are unchanged. The user-requested ownership extension relaxes the former
25% cap. Existing certified cases remain read-only inputs. The comparison
table stays at 25%; additional MFG shares are an ownership sensitivity.
ownership_diagnostics.csv records minimum exchange and exported energy.
before_ownership_extension.zip preserves the preceding capped publication.

From the project root:

```powershell
python model_extensions/ons_operator_production/finish_results_study.py
python model_extensions/ons_operator_production/build_paper.py
```

The runner also accepts --phase table or --phase plots. Scientific
results are in growth/, summary.json and summary.csv. Physical checks,
optimizer certificates and manuscript-source preservation are recorded
in validation.json, agent_validation.json and publication.json.
before_paper.zip preserves the preceding manuscript. source_snapshot/
and source_hashes.json retain the completed study's inputs and code.
The flattened Overleaf source and bibliography are synchronized.
''')
    print('Results study source snapshot and reproduction instructions saved.')


if __name__=='__main__':main()
