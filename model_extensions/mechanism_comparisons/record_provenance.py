"""Record the completed experiment and verify the scope of manuscript edits."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/mechanism_comparisons_20261025'
SAVED=ROOT/'results/simulations/operator_penetration_beta0_20261014'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources=list((ROOT/'src').glob('*.jl'))+[ROOT/'src/regularized_dispatch.py',ROOT/'src/operator_dispatch.py',
    ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',ROOT/'model_extensions/penetration_sweep/run_sweep.jl']
sources+=list(Path(__file__).parent.glob('*.py'))+list(Path(__file__).parent.glob('*.jl'))
inputs=[ROOT/'data/raw/pph/pph_2019_powerbi_main_demand_curve.csv',
        ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
inputs+=list((SAVED/'inputs').glob('*'))
for pct in [10,25,50,75,100]:
    d=SAVED/f'pvowner{pct}pct'
    inputs+=[d/'household_coefficients.csv']
    for case in ['baseline','mfg','vpp','tou']:
        inputs+=[d/case/'trajectory.csv',d/case/'summary.csv']
    if pct in [25,100]:
        inputs+=[d/'vpp_solver/policy_signals.csv',d/'vpp_solver/policy_weights.csv']
snap=json.loads((ROOT/'archives/before_mechanism_simulations_20261025/paper-before.json').read_text(encoding='utf-8-sig'))
allowed={'paper/sections/07_results.tex','paper/sections/appendix_simulation_design.tex','paper/references.bib'}
changed=[];unchanged_theory=[]
for item in snap:
    relative=item['path'].replace('\\','/');p=ROOT/relative
    if p.suffix in ['.tex','.bib']:
        if sha(p)!=item['sha256'].lower():
            assert relative in allowed,relative
            changed.append(relative)
        if 'theor' in relative:
            assert sha(p)==item['sha256'].lower()
            unchanged_theory.append(relative)
complete=list(OUT.glob('pvowner*/*/*/summary.csv'))
assert len(complete)==42,len(complete)
validation=json.loads((OUT/'validation.json').read_text())
report={'date':'2026-10-25','household_solves':len(complete),
        'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sources},
        'input_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in inputs if p.is_file()},
        'changed_existing_manuscript_sources':changed,'unchanged_theory_sources':unchanged_theory,
        'new_results_source':'paper/sections/07_mechanism_results.tex',
        'figure_sha256':{p.name:sha(p) for p in (ROOT/'paper/figures/mechanism_comparisons').glob('*.pdf')},
        'validation':validation,'paper_pdf_sha256':sha(ROOT/'paper/main.pdf')}
(OUT/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['household_solves','changed_existing_manuscript_sources','unchanged_theory_sources','paper_pdf_sha256']},indent=2))
