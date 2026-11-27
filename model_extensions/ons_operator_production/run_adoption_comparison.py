"""Resume missing VPP and common-cost BESS cases; leave existing data intact."""
from pathlib import Path
import json,subprocess,sys,hashlib,zipfile,datetime
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
from pv_growth import GROWTH
OUT=ROOT/'results/simulations/adoption_comparison_20261108'

def snapshot():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'before_hashes.json'
    if manifest.exists():return
    files=list((ROOT/'paper').rglob('*.tex'))+list((ROOT/'paper/figures').rglob('*.pdf'))
    for solar in [5,10]:
        for pct in [10,25,50,75,100]:
            for method in ['baseline','tou','mfg','bmp']:
                files+=list((GROWTH/f'pv{solar}pct'/f'pvowner{pct}pct'/method).glob('*'))
    manifest.write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},indent=2))
    with zipfile.ZipFile(OUT/'before_paper.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT/'paper').rglob('*'):
            if p.is_file() and p.suffix in ['.tex','.pdf','.bib']:z.write(p,p.relative_to(ROOT))
        z.write(ROOT/'exports/overleaf/main.tex','exports/overleaf/main.tex')
    (OUT/'design.json').write_text(json.dumps(dict(pv_shares=[.05,.1],battery_ownership=[10,25,50,75,100],new_methods=['vpp','bess'],operator_steps=288,control_steps=1000,reporting_minutes=5,entropy=.0125,barrier=5e-9,reference='Fixed original household no-battery exchange and national background',preferences='Same reference-adoption coefficients at each battery fraction',policy='Conditional adoption scenario inspired by battery support; no subsidy-cost or adoption-response model'),indent=2))

def main():
    snapshot();logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for solar in [5,10]:
        for pct in ([10,25,50,75,100] if solar==5 else [100,75,50,25,10]):
            for method,script in [('vpp','vpp_hull.py'),('bess','bess_common_cost.py')]:
                label=f'pv{solar}_battery{pct}_{method}'
                case=GROWTH/f'pv{solar}pct'/f'pvowner{pct}pct'/method
                certificate=case/('adoption_certificate.json' if method=='vpp' else 'certificate.json')
                if certificate.exists() and json.loads(certificate.read_text()).get('passed'):
                    print('REUSED',label,flush=True);continue
                status=dict(case=label,state='running',updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
                (OUT/'status.json').write_text(json.dumps(status,indent=2))
                print('START',label,flush=True)
                with (logs/(label+'.log')).open('a') as log:
                    if method=='bess' and not (case/'joint_lp_initializer.npz').exists():
                        subprocess.run([sys.executable,str(HERE/'seed_bess_joint_lp.py'),
                            '--solar',str(solar),'--pct',str(pct)],cwd=ROOT,
                            stdout=log,stderr=subprocess.STDOUT,check=True)
                    result=subprocess.run([sys.executable,str(HERE/script),'--solar',str(solar),'--pct',str(pct)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    status.update(state='failed',returncode=result.returncode);(OUT/'status.json').write_text(json.dumps(status,indent=2))
                    raise RuntimeError(label+' failed; see '+str(logs/(label+'.log')))
                print('COMPLETE',label,flush=True)
    (OUT/'status.json').write_text(json.dumps(dict(state='all_twenty_cases_complete'),indent=2))

if __name__=='__main__':main()
