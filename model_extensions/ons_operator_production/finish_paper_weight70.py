"""Complete, validate and publish the 70%-weight paper campaign."""
from paper_weight70 import *
import time,datetime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true')
    parser.add_argument('--publish-only',action='store_true');args=parser.parse_args()
    if args.wait:
        while not all(case_complete(s,p) for s,p in cases()):
            path=STUDY/'status.json'
            if path.exists():
                try:status=json.loads(path.read_text())
                except (OSError,json.JSONDecodeError):
                    time.sleep(1);continue
                # A monitored retry can supersede a failed process status.
                # Publication still waits for every certified case marker.
            time.sleep(5)
    stages=['publish_paper_weight70'] if args.publish_only else (
        ([] if args.wait else ['run_paper_weight70'])+
        ['refresh_paper_benchmarks70','refresh_paper_feasibility70',
         'prepare_paper_weight70_mechanisms','analyze_paper_weight70','publish_paper_weight70'])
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
    readme='''# Active paper: seventy-percent household exchange weight

The active operating study uses 0.7 times every original household q^2
coefficient: chi_f=0.112/(reference_PV_share*f), gamma_k=chi_f/P_k^2.
It contains 120 method records in the union of all published operating
scenarios: 27 MFG equilibria, 18 ToU cases, 16 VPP corrections, 16 BESS,
16 BMP and 27 no-battery baselines. MFG and VPP are recomputed. Certification and any explicitly qualified
supporting attempts are recorded in validation.json and qualified_optimizers.json.
The BESS and BMP objectives contain no household q^2 term; they are freshly
solved and certified. Every method retains the physical operator, grids, battery sizing, demand laws and PV.
The ToU rates are 0.8864980492201643, 1.1364980492201642 and
1.4364980492201642 R$/kWh, calibrated once to the reference MFG
no-battery bill and held fixed across all adoption cases.

Every plotted optimizer case meets its certification target. Any qualified
supporting schedule is excluded from the paper figures and tables.

The main results include seven figures and two PV-growth comparison tables.
The Overleaf package contains the active manuscript and its referenced figures.
The same illustrative household and demand path are retained. Complete VPP
policies are assigned for the day, without feedback averaging.

Dispatch feasibility and any infeasibility witnesses are reported in
validation.json and infeasible_cases.json. All 25 additional high-PV
feasibility LPs and absorption diagnostics are also freshly solved.

Reproduce scientific results and publication:
python model_extensions/ons_operator_production/finish_paper_weight70.py
Then build and review:
python model_extensions/ons_operator_production/build_paper.py
python model_extensions/ons_operator_production/qa_pdf.py

Scenario logs, status, inputs, optimizer certificates, independent checks,
source snapshots and hashes remain here. before_paper.zip preserves the
publication before this revision; the historical original-weight simulations
remain intact in their original directories. --publish-only regenerates the
manuscript from already certified results. The Overleaf source is synchronized.
'''
    validation=json.loads((STUDY/'validation.json').read_text())
    if validation['all_optimizer_targets_met']:
        readme=readme.replace('Every plotted optimizer case meets its certification target. Any qualified\nsupporting schedule is excluded from the paper figures and tables.',
            f"All {validation['optimizer_certificates']} optimizer certificates, including all {validation['optimizer_counts']['vpp']} VPP cases, meet their original targets.\nNo supporting optimizer case remains unconverged.")
    (STUDY/'README.md').write_text(readme)
    (STUDY/'completion_status.json').write_text(json.dumps(dict(stage='published',state='ready_for_pdf_build'),indent=2))


if __name__=='__main__':main()
