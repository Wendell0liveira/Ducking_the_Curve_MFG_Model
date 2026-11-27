"""Sequential, logged completion of the regional paper campaign."""
from pathlib import Path
import subprocess,sys,time,json,shutil
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
from settings import EXPERIMENT
OUT=ROOT/'results/simulations'/EXPERIMENT

def main():
    if (ROOT/'results/simulations/paper_q2_70pct_20261115/validation.json').exists():
        subprocess.run([sys.executable,str(HERE/'finish_paper_weight70.py'),*[a for a in sys.argv[1:] if a!='--wait75']],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(HERE/'build_paper.py')],cwd=ROOT,check=True)
        return
    if (ROOT/'results/simulations/paper_q2_10pct_20261110/validation.json').exists():
        subprocess.run([sys.executable,str(HERE/'finish_paper_weight10.py'),*[a for a in sys.argv[1:] if a!='--wait75']],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(HERE/'build_paper.py')],cwd=ROOT,check=True)
        return
    # A separately monitored policy correction is finishing the 75% case.
    if '--wait75' in sys.argv:
        start=time.monotonic()
        while not (OUT/'pvowner75pct/vpp/summary.csv').exists():
            if time.monotonic()-start>10800:raise RuntimeError('75% VPP correction did not finish')
            time.sleep(5)
    logs=OUT/'completion_logs';logs.mkdir(exist_ok=True)
    for stage in ['run_all','probes','analyze','run_mechanisms','check_final_derivative',
                  'run_pv_growth','analyze_pv_growth','freeze','bess_common_cost',
                  'run_adoption_comparison','check_adoption_gradients',
                  'analyze_adoption_comparison','publish_three_results']:
        print('START STAGE',stage,flush=True)
        (OUT/'completion_status.json').write_text(json.dumps(dict(stage=stage,state='running'),indent=2))
        with (logs/(stage+'.log')).open('w') as f:
            result=subprocess.run([sys.executable,str(HERE/(stage+'.py'))],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            (OUT/'completion_status.json').write_text(json.dumps(dict(stage=stage,state='failed',returncode=result.returncode),indent=2))
            raise RuntimeError('Stage failed: '+stage+'; see '+str(logs/(stage+'.log')))
        print('FINISHED STAGE',stage,flush=True)
    subprocess.run([sys.executable,str(HERE/'build_paper.py')],cwd=ROOT,check=True)
    dest=ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf'
    (OUT/'completion_status.json').write_text(json.dumps(dict(stage='pdf_built',state='awaiting_visual_review',pdf=str(dest)),indent=2))
    print('PDF BUILT',dest,flush=True)

if __name__=='__main__':main()
