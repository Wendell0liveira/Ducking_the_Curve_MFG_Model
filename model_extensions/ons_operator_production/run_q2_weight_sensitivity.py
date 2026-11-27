"""Reproduce the matched-agent q^2 sensitivity without changing paper results."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,shutil,subprocess,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
STUDY=ROOT/'results/simulations/q2_weight_sensitivity_20261110'
SAVED=ROOT/'results/simulations/ons_regional_operator_entropy0125_20261103'
MECH=ROOT/'results/simulations/mechanism_comparisons_entropy0125_20261103/pvowner25pct/medium_pv_battery'
JULIA='C:/Users/wende/.julia/juliaup/julia-1.12.6+0.x64.w64.mingw32/bin/julia.exe'
FACTORS=[1.,.25,.1,.01]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def existing(path):return path if path.exists() else path.with_suffix(path.suffix+'.gz')


def protected_files():
    files=[p for folder in ['paper','exports/overleaf'] for p in (ROOT/folder).rglob('*') if p.is_file()]
    files+=[ROOT/'output/pdf/ducking_the_curve_regional_operator.pdf']
    files += [p for method in ['mfg','tou'] for p in (SAVED/f'pvowner25pct/{method}').glob('*') if p.is_file()]
    files += [p for p in MECH.rglob('*') if p.is_file()]
    return files


def prepare():
    STUDY.mkdir(parents=True,exist_ok=True);inputs=STUDY/'inputs';inputs.mkdir(exist_ok=True)
    guard=STUDY/'protected_hashes.json'
    if not guard.exists():guard.write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in protected_files()},indent=2))
    demand=np.loadtxt(existing(MECH/'demand_paths.csv'),delimiter=',')
    metadata=json.loads((ROOT/'results/simulations/results_restructure_20261109/agent_validation.json').read_text())
    chosen=metadata['representative_path_index_zero_based'];assert chosen==98
    assert abs(demand[chosen,:-1].sum()*.024-metadata['daily_demand_kwh'])<1e-12
    np.savetxt(inputs/'demand_paths.csv',demand,delimiter=',')
    (inputs/'selected_path_zero_based.txt').write_text(str(chosen))
    shutil.copyfile(SAVED/'pvowner25pct/households_production/initial_distributions.csv',inputs/'initial_distributions.csv')
    arrays={m:np.genfromtxt(SAVED/f'pvowner25pct/{m}/trajectory.csv',delimiter=',',names=True) for m in ['mfg','tou']}
    assert np.max(abs(arrays['mfg']['hour']-arrays['tou']['hour']))<1e-12
    np.savetxt(inputs/'prices.csv',np.c_[arrays['mfg']['hour'],arrays['mfg']['signal'],arrays['tou']['signal']],
               delimiter=',',header='hour,mfg,tou',comments='')
    for method in ['mfg','tou']:
        reference=np.loadtxt(existing(MECH/method/'sample_power.csv'),delimiter=',')[chosen]
        np.savetxt(inputs/f'{method}_reference_power.csv',reference,delimiter=',')
    design=dict(weight_factors=FACTORS,original_gamma=.6500948459214299,
        selected_path_zero_based=chosen,energy_capacity_kwh=metadata['energy_capacity_kwh'],
        power_capacity_kw=metadata['power_capacity_kw'],daily_demand_kwh=metadata['daily_demand_kwh'],
        initial_storage_kwh=0.,terminal_value=0.,wear_coefficient=.003,quadratic_control_coefficient=0.,
        Nb=141,Nd=141,Nt=1001,price_mode='Fixed saved MFG and ToU signals; no equilibrium recomputation',
        demand_mode='Original stochastic HJB demand process; exact same realized path for physical replay',
        paper_update=False)
    (STUDY/'design.json').write_text(json.dumps(design,indent=2))
    sources=list((ROOT/'src').glob('*.jl'))+[HERE/'q2_weight_sensitivity.jl',Path(__file__),
        HERE/'plot_q2_weight_sensitivity.py',ROOT/'model_extensions/mechanism_comparisons/run.jl',
        ROOT/'model_extensions/penetration_sweep/run_sweep.jl',ROOT/'model_extensions/numerical_audit/adjoint_forward.jl']
    source=STUDY/'source_snapshot'
    for p in sources:
        dest=source/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)


def analyze():
    design=json.loads((STUDY/'design.json').read_text());rows=[];metrics=[]
    saved=np.genfromtxt(STUDY/'inputs/prices.csv',delimiter=',',names=True)
    for factor in FACTORS:
        cases={}
        for method in ['mfg','tou']:
            p=STUDY/f'cases/weight_{factor}/{method}/trajectory.csv'
            a=np.genfromtxt(p,delimiter=',',names=True);cases[method]=a
            assert len(a)==1000 and np.max(abs(a['price']-saved[method]))<1e-12
            assert np.max(abs(a['Q']-a['baseline']-a['power']))<1e-12
            assert np.max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-10
            assert min(a['B_start'])>-1e-10 and max(a['B_end'])<=design['energy_capacity_kwh']+1e-9
            assert max(abs(a['power']))<=design['power_capacity_kw']+1e-9
            if factor!=1.:
                original=np.genfromtxt(STUDY/f'cases/weight_1.0/{method}/trajectory.csv',delimiter=',',names=True)
                assert np.array_equal(a['demand'],original['demand']) and np.array_equal(a['solar'],original['solar'])
            rows.append(dict(weight_factor=factor,method=method,gamma=factor*design['original_gamma'],
                peak_soc_kwh=float(max(a['B_end'])),peak_abs_power_kw=float(max(abs(a['power']))),
                full_power_hours=float(.024*np.count_nonzero(abs(a['power'])>=design['power_capacity_kw']-1e-6)),
                bill=float(.024*(a['price']@a['Q'])),
                quadratic_penalty=float(.5*factor*design['original_gamma']*.024*(a['Q']@a['Q'])),
                wear=float(.003*.024*sum(abs(a['power'])))))
        d=cases['mfg']['power']-cases['tou']['power']
        metrics.append(dict(weight_factor=factor,gamma=factor*design['original_gamma'],
            power_difference_rms_kw=float(np.sqrt(np.mean(d*d))),power_difference_max_kw=float(max(abs(d))),
            soc_difference_max_kwh=float(max(abs(cases['mfg']['B_end']-cases['tou']['B_end'])))))
    checks=list(csv.DictReader((STUDY/'case_checks.csv').open()));assert len(checks)==8
    original_errors=[float(r['original_power_reproduction_error']) for r in checks if float(r['weight_factor'])==1]
    assert max(original_errors)<1e-10
    protected=json.loads((STUDY/'protected_hashes.json').read_text())
    assert all(digest(ROOT/name)==h for name,h in protected.items()),'A protected source or paper file changed'
    for name,data in [('summary',rows),('comparison',metrics)]:
        (STUDY/f'{name}.json').write_text(json.dumps(data,indent=2))
        with (STUDY/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    result=dict(passed=True,case_count=len(checks),maximum_original_reproduction_error=max(original_errors),
        unchanged_protected_files=len(protected),price_paths_unchanged=True,demand_paths_unchanged=True,
        physical_storage_checks_passed=True,new_equilibria_computed=False,paper_unchanged=True)
    (STUDY/'validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(validation=result,comparison=metrics),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    if not args.plot_only:
        prepare()
        subprocess.run([JULIA,'--startup-file=no','--threads=2',str(HERE/'q2_weight_sensitivity.jl'),str(SAVED),str(STUDY)],cwd=ROOT,check=True)
        analyze()
    else:assert json.loads((STUDY/'validation.json').read_text())['passed']
    subprocess.run([sys.executable,str(HERE/'plot_q2_weight_sensitivity.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
