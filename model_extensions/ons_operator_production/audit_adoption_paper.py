"""Record the final manuscript, numerical certificates and immutable inputs."""
from pathlib import Path
import hashlib,json,zipfile,datetime

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'results/simulations/adoption_comparison_20261108'
PAPER=ROOT/'paper'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    validation=json.loads((STUDY/'validation.json').read_text())
    assert validation['passed'] and validation['total_cases']==90
    assert json.loads((STUDY/'status.json').read_text())['state']=='all_twenty_cases_complete'
    before=json.loads((STUDY/'before_hashes.json').read_text())
    protected=['01_introduction.tex','03_models.tex','03_operator_dispatch.tex',
        '04_theoretical_guarantees.tex','05_numerical_methods.tex','06_calibration.tex',
        'appendix_theory.tex','08_conclusion.tex']
    for name in protected:
        path=PAPER/'sections'/name
        assert digest(path)==before[str(path.relative_to(ROOT))],name
    changed_sections={'07_results.tex','07_penetration_results.tex','07_pv_growth_results.tex',
        'appendix_simulation_design.tex','appendix_results_validation.tex'}
    untouched_sections={name:sha for name,sha in before.items()
        if name.replace('\\','/').startswith('paper/sections/')
        and Path(name).name not in changed_sections}
    assert all(digest(ROOT/name)==sha for name,sha in untouched_sections.items())
    old_figures={name:sha for name,sha in before.items()
        if name.replace('\\','/').startswith('paper/figures/')}
    assert all(digest(ROOT/name)==sha for name,sha in old_figures.items())
    unchanged={name:sha for name,sha in before.items() if name.replace('\\','/').startswith('results/')}
    assert all(digest(ROOT/name)==sha for name,sha in unchanged.items())
    pdf=ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf'
    assert pdf.is_file() and digest(pdf)==digest(PAPER/'main.pdf')
    text=(PAPER/'sections/07_results.tex').read_text()
    inputs=['07_operation_results','07_penetration_results','07_pv_growth_results']
    assert all('\\input{sections/'+name+'}' in text for name in inputs)
    assert sum((PAPER/'sections'/f'{name}.tex').read_text().count('\\begin{figure}') for name in inputs)==3
    assert '\\input{sections/07_mechanism_results}' in (PAPER/'sections/appendix_additional_results.tex').read_text()
    qa=json.loads((ROOT/'tmp/pdfs/regional_operator_final/inspection.json').read_text())
    assert qa['all_pages_rendered']
    files=list((ROOT/'model_extensions/ons_operator_production').glob('*.py'))
    files+=list((ROOT/'model_extensions/ons_operator_production').glob('*.jl'))
    files+=[ROOT/'model_extensions/ons_fine_dispatch/dispatch.py']
    files+=list((ROOT/'src').glob('*.jl'))
    files+=list((PAPER/'sections').glob('*.tex'))+[PAPER/'main.tex',PAPER/'references.bib']
    files+=list((PAPER/'figures/three_results').glob('*.pdf'))
    with zipfile.ZipFile(STUDY/'final_sources.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in files:archive.write(path,path.relative_to(ROOT))
    manifest={str(path.relative_to(ROOT)):digest(path) for path in files}
    (STUDY/'final_source_hashes.json').write_text(json.dumps(manifest,indent=2))
    result=dict(passed=True,completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pdf=str(pdf),pdf_sha256=digest(pdf),pages=qa['pages'],new_cases=20,total_records=90,
        main_result_figures=3,extra_plots='Supporting Simulation Results appendix',
        protected_sections_unchanged=protected,previous_simulation_files_unchanged=len(unchanged),
        other_sections_unchanged=len(untouched_sections),existing_figures_unchanged=len(old_figures),
        conclusion_unchanged=True,all_pages_rendered=True)
    (STUDY/'paper_completion.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
