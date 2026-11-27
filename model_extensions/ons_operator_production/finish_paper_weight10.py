"""Complete, validate and publish the 10%-weight paper campaign."""
from paper_weight10 import *
import time,datetime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true')
    parser.add_argument('--publish-only',action='store_true');args=parser.parse_args()
    if args.wait:
        while not all((case_dir(s,p)/'weight10_complete.json').exists() for s,p in cases()):
            path=STUDY/'status.json'
            if path.exists():
                try:status=json.loads(path.read_text())
                except (OSError,json.JSONDecodeError):
                    time.sleep(1);continue
                # A monitored retry can supersede a failed process status.
                # Publication still waits for every certified case marker.
            time.sleep(5)
    stages=['publish_paper_weight10'] if args.publish_only else (
        ([] if args.wait else ['run_paper_weight10'])+
        ['prepare_paper_weight10_mechanisms','analyze_paper_weight10','publish_paper_weight10'])
    logs=STUDY/'completion_logs';logs.mkdir(exist_ok=True)
    for stage in stages:
        status=dict(stage=stage,state='running',updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (STUDY/'completion_status.json').write_text(json.dumps(status,indent=2));print('START',stage,flush=True)
        with (logs/(stage+'.log')).open('a') as log:
            result=subprocess.run([sys.executable,'-u',str(HERE/(stage+'.py'))],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',returncode=result.returncode)
            (STUDY/'completion_status.json').write_text(json.dumps(status,indent=2))
            raise RuntimeError(stage+' failed; see '+str(logs/(stage+'.log')))
        print('COMPLETE',stage,flush=True)
    snapshot=STUDY/'source_snapshot';hashes={}
    sources=list(HERE.glob('*.py'))+list(HERE.glob('*.jl'))+list((ROOT/'src').glob('*.jl'))+[
        ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',ROOT/'model_extensions/ons_fine_dispatch/data/regional.json',
        ROOT/'model_extensions/grid_operator_calibration/data/parameters.json',
        ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',
        ROOT/'model_extensions/mfg_smoothing_equilibria/household_jvp.jl',
        ROOT/'model_extensions/mechanism_comparisons/run.jl',ROOT/'model_extensions/mechanism_comparisons/analyze.py',
        ROOT/'model_extensions/penetration_sweep/run_sweep.jl',ROOT/'Project.toml',ROOT/'Manifest.toml',ROOT/'requirements-operator.txt',
        ROOT/'data/raw/pph/pph_2019_powerbi_main_demand_curve.csv',
        ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
    for source in sources:
        relative=source.relative_to(ROOT);dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,dest);hashes[str(relative)]=hashlib.sha256(source.read_bytes()).hexdigest()
    (STUDY/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    (STUDY/'README.md').write_text('''# Active paper: ten-percent household exchange weight

The active operating study uses 0.1 times every original household q^2
coefficient: chi_f=0.016/(reference_PV_share*f), gamma_k=chi_f/P_k^2.
It contains 118 method records in the union of all published operating
scenarios: 27 MFG equilibria, 16 ToU cases, 16 VPP corrections, 16 BESS,
16 BMP and 27 no-battery baselines. MFG and VPP are recomputed and certified.
The BESS and BMP objectives contain no household q^2 term; their unchanged
benchmark trajectories are revalidated. Every method retains the original
physical operator, grids, battery sizing, demand laws, PV and tariff.

All seven main Results figures, their table, and the supporting operation,
private-incentive, bill, recovery, ramp and LP comparisons are regenerated.
The same illustrative household and demand path are retained. Complete VPP
policies are assigned for the day, without feedback averaging.

Of 118 method records, 117 admit feasible dispatch. Full-ownership ToU
at 10% PV is certified operator-infeasible: its household schedule is
retained, and dispatch costs and market prices are unavailable. Its LP
certificate and generation-floor witness are saved in that case folder.

Reproduce scientific results and publication:
python model_extensions/ons_operator_production/finish_paper_weight10.py
Then build and review:
python model_extensions/ons_operator_production/build_paper.py
python model_extensions/ons_operator_production/qa_pdf.py

Scenario logs, status, inputs, optimizer certificates, independent checks,
source snapshots and hashes remain here. before_paper.zip preserves the
publication before this revision; the historical original-weight simulations
remain intact in their original directories. --publish-only regenerates the
manuscript from already certified results. The Overleaf source is synchronized.
''')
    (STUDY/'completion_status.json').write_text(json.dumps(dict(stage='published',state='ready_for_pdf_build'),indent=2))


if __name__=='__main__':main()
