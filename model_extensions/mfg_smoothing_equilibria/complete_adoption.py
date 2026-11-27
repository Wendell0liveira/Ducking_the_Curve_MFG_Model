"""Complete the authorized publication only after the final VPP certificate exists."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
MECH=ROOT/'results/simulations/mechanism_comparisons_smoothing200_20261102'
PYTHON=Path('C:/Python312/python.exe')
JULIA=Path('C:/Users/wende/.julia/juliaup/julia-1.12.6+0.x64.w64.mingw32/bin/julia.exe')
PDF_PYTHON=Path('C:/Users/wende/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
LATEX=Path('C:/Program Files/MiKTeX/miktex/bin/x64/pdflatex.exe')

def run(*args,cwd=ROOT):
    print('RUN',*[str(a) for a in args],flush=True)
    subprocess.run([str(a) for a in args],cwd=cwd,check=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');ap.add_argument('--after-checks',action='store_true');args=ap.parse_args()
    certificate=OUT/'pvowner50pct/vpp_refinement_master/summary.json'
    if args.wait:
        deadline=time.monotonic()+12*3600
        while not certificate.exists():
            if time.monotonic()>deadline:raise TimeoutError('No VPP certificate; manuscript has not been changed')
            time.sleep(5)
    c=json.loads(certificate.read_text())
    assert c['converged'] and -1e-9<=c['gap'] and c['gap_upper']<=1e-8
    assert not (OUT/'adoption.json').exists(),'Already adopted; do not repeat source substitutions'
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    here=Path(__file__).parent
    if not args.after_checks:
        run(PYTHON,here/'export_vpp.py','--penetrations','50','--source','refined')
        run(JULIA,'--startup-file=no','--threads=4',here/'finish_candidate.jl',OUT,'50')
    run(PYTHON,here/'prepare_final_validation.py')
    run(PYTHON,ROOT/'model_extensions/penetration_sweep/plot_results.py',OUT)
    run(PYTHON,ROOT/'scripts/plot_penetration_cost_recovery.py',OUT)
    run(PYTHON,ROOT/'model_extensions/mechanism_comparisons/analyze.py',OUT,MECH)
    run(PYTHON,here/'adopt_smoothing200.py')
    run(PYTHON,here/'finalize_adoption_docs.py')
    run(PDF_PYTHON,here/'report_tight.py')
    for _ in range(2):run(LATEX,'-interaction=nonstopmode','-halt-on-error','main.tex',cwd=ROOT/'paper')
    print('NUMERICAL PUBLICATION AND PDF BUILDS COMPLETE; final visual inspection remains.',flush=True)

if __name__=='__main__':main()
