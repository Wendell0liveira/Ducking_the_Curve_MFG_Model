"""Recompute VPP at 70% of the original exchange penalty, in an isolated study."""
import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('MFG_HOUSEHOLD_THREADS', '2')
from campaign import ROOT, HERE, JULIA, Worker, np, core, savecsv
from reporting import terms
from run_tou_intermediate_weight import validate, digest, first
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time

STUDY = ROOT / 'results/simulations/vpp_q2_70pct_20261115'
OLD = ROOT / 'results/simulations/ons_regional_operator_entropy0125_20261103'
NEW = ROOT / 'results/simulations/paper_q2_10pct_20261110/reference'
TOU = ROOT / 'results/simulations/tou_q2_70pct_20261115'
FACTOR = .7
PV = .0362836702330571
PCTS = [10, 25, 50, 75, 100]


def prepare():
    STUDY.mkdir(parents=True, exist_ok=True)
    design = dict(weight_factor=FACTOR, pv_share=PV, battery_ownership_percent=PCTS,
        household_intervals=1000, Nb=141, Nd=141, operator_intervals=288,
        entropy=.0125, barrier=5e-9, objective='Aggregate settlement bill + household local penalties',
        oracle_gap_tolerance=1e-8, global_optimality_claim=False,
        model='Unchanged full regional dispatch and complete-policy VPP hull', paper_update=False)
    path = STUDY / 'design.json'
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        path.write_text(json.dumps(design, indent=2))
    shutil.copy2(OLD / 'pvowner10pct/households_production/initial_distributions.csv',
                 STUDY / 'initial_distributions.csv')
    protected = [ROOT / 'paper/main.tex', ROOT / 'paper/main.pdf']
    for root in [OLD, NEW]:
        for p in PCTS:
            protected += [root / f'pvowner{p}pct/vpp/{name}' for name in ['summary.csv', 'solution.npz']]
    guard = STUDY / 'protected_hashes.json'
    if not guard.exists():
        guard.write_text(json.dumps({str(p.relative_to(ROOT)): digest(p) for p in protected}, indent=2))
    source = STUDY / 'source_snapshot'
    source.mkdir(exist_ok=True)
    for path in [__file__, HERE / 'vpp_hull.py', HERE / 'vpp_bill_master.py', HERE / 'smooth_dispatch.py',
                 HERE / 'campaign.py', HERE / 'household_worker.jl', HERE / 'vpp_intermediate_replay.jl']:
        path = __import__('pathlib').Path(path)
        shutil.copy2(path, source / path.name)


def solve_case(p):
    folder = STUDY / f'pvowner{p}pct'
    folder.mkdir(exist_ok=True)
    if (folder / 'validation.json').exists():
        assert json.loads((folder / 'validation.json').read_text())['passed']
        print('REUSED VPP 0.70 CASE', p, flush=True)
        return
    source = OLD / f'pvowner{p}pct'
    if not (folder / 'baseline').exists():
        shutil.copytree(source / 'baseline', folder / 'baseline')
    if not (folder / 'seeds_complete.json').exists():
        worker = None
        try:
            old_config = np.loadtxt(source / 'households_production/household_config.csv', delimiter=',')
            worker = Worker(folder / 'households_production', p/100, np.linspace(0, 24, 289),
                pv_share=PV, exchange_scale=FACTOR*old_config[3],
                initial_distribution=STUDY / 'initial_distributions.csv')
            np.testing.assert_allclose(worker.config[:3], old_config[:3], atol=1e-12, rtol=0)
            assert abs(worker.config[3] - FACTOR*old_config[3]) < 1e-12
            baseline = np.loadtxt(source / 'households_production/baseline.csv', delimiter=',')
            np.testing.assert_allclose(worker.baseline, baseline, atol=1e-12, rtol=0)
            seeds = [(source / 'vpp/solution.npz', 'signal', 'Original-weight VPP'),
                     (source / 'mfg/solution.npz', 'price', 'Original-weight MFG'),
                     (NEW / f'pvowner{p}pct/vpp/solution.npz', 'signal', 'Current-weight VPP')]
            completed = [q for q in PCTS if q != p and (STUDY / f'pvowner{q}pct/validation.json').exists()]
            if completed:
                q = min(completed, key=lambda q: abs(q-p))
                seeds.append((STUDY / f'pvowner{q}pct/vpp/solution.npz', 'signal', 'Certified 0.70 continuation'))
            records = []
            for path, field, label in seeds:
                signal = np.load(path)[field]
                r = worker.response(signal)
                records.append(dict(source=str(path.relative_to(ROOT)), sha256=digest(path),
                    role=label, response_id=r['id'], bellman_error=r['bellman']))
                print('VPP 0.70 SEED', p, label, r['seconds'], flush=True)
            savecsv(folder / 'household_coefficients.csv', [dict(row,
                gamma=float(row['gamma'])*FACTOR, exchange_scale=float(row['exchange_scale'])*FACTOR)
                for row in csv.DictReader((source / 'household_coefficients.csv').open())])
            (folder / 'seeds_complete.json').write_text(json.dumps(records, indent=2))
        finally:
            if worker:
                worker.close()
    if not (folder / 'vpp/adoption_certificate.json').exists():
        subprocess.run([sys.executable, '-u', str(HERE / 'vpp_hull.py'),
            '--solar', f'{100*PV:.16g}', '--pct', str(p), '--case-dir', str(folder)], cwd=ROOT, check=True)
    certificate = json.loads((folder / 'vpp/adoption_certificate.json').read_text())
    assert certificate['passed'] and certificate['first_order_gap'] <= 1e-8
    assert all(check['passed'] for check in certificate['probe_checks'])
    derivative = json.loads((folder / 'vpp/bill_derivative_check.json').read_text())
    assert derivative['passed']
    assert derivative['solution_sha256'] == digest(folder / 'vpp/solution.npz')
    check = validate(folder, 'vpp')
    config = np.loadtxt(folder / 'households_production/household_config.csv', delimiter=',')
    assert abs(config[3] - certificate['preference_scale']) < 1e-12
    with np.load(folder / 'vpp/solution.npz') as sol:
        assert abs(sol['weights'].sum()-1) < 1e-12 and min(sol['weights']) >= 0
    check.update(first_order_gap=certificate['first_order_gap'], bill_derivative_check=True,
                 repriced_probes_passed=True, weight_factor=FACTOR, global_optimality_claim=False)
    (folder / 'validation.json').write_text(json.dumps(check, indent=2))
    print('CERTIFIED VPP 0.70', p, first(folder / 'vpp/summary.csv')['common_cost'], flush=True)


def replay():
    target = STUDY / 'individual'
    if (target / 'checks.csv').exists():
        return
    target.mkdir(exist_ok=True)
    source = STUDY / 'pvowner25pct/vpp/solution.npz'
    with np.load(source) as sol:
        active = np.flatnonzero(sol['weights'] > 0)
        weights = sol['weights'][active]
        draws = np.random.default_rng(20261025).random(192)
        component = int(active[np.searchsorted(np.cumsum(weights), draws)[98]])
        signal = core.average_saved(sol['policy_signals'][:, component], np.arange(288)/12, np.linspace(0, 24, 1001))
        price = core.average_saved(sol['price'], np.arange(288)/12, np.linspace(0, 24, 1001))
        metadata = dict(selected_path_zero_based=98, complete_policy_component_one_based=component+1,
            component_weight=float(sol['weights'][component]), assignment_seed=20261025,
            source_sha256=digest(source), controls_averaged=False)
    original = ROOT / 'results/simulations/q2_weight_sensitivity_20261110/inputs'
    for name in ['demand_paths.csv', 'initial_distributions.csv']:
        shutil.copy2(original / name, target / name)
    np.savetxt(target / 'signals.csv', np.c_[np.arange(1000)*.024, signal, price],
        delimiter=',', header='hour,signal,settlement_price', comments='')
    (target / 'assignment.json').write_text(json.dumps(metadata, indent=2))
    subprocess.run([JULIA, '--startup-file=no', '--threads=2', str(HERE / 'vpp_intermediate_replay.jl'),
        str(OLD), str(target), str(FACTOR)], cwd=ROOT, check=True)


def analyze():
    report = []
    a = np.genfromtxt(OLD / 'pvowner100pct/baseline/trajectory.csv', delimiter=',', names=True)
    edges = np.linspace(0, 24, 289)
    baseline = core.average_saved(a['Q'], a['hour'], edges)
    a = np.genfromtxt(OLD / 'pvowner100pct/bmp/trajectory.csv', delimiter=',', names=True)
    bmp = core.average_saved(a['Q'], a['hour'], edges)
    initial_shape = terms(baseline, baseline)['shape_stress']
    denominator = initial_shape - terms(bmp, baseline)['shape_stress']
    basecost = float(first(OLD / 'pvowner100pct/baseline/summary.csv')['common_cost'])
    for factor, root in [(1., OLD), (FACTOR, STUDY), (.1, NEW)]:
        for p in PCTS:
            folder = root / f'pvowner{p}pct'
            summary = first(folder / 'vpp/summary.csv')
            a = np.genfromtxt(folder / 'vpp/trajectory.csv', delimiter=',', names=True)
            shape = terms(core.average_saved(a['Q'], a['hour'], edges), baseline)
            report.append(dict(weight_factor=factor, ownership_pct=p, common_cost=float(summary['common_cost']),
                recovery_percent=100*(initial_shape-shape['shape_stress'])/denominator, **shape))
    checks = first(STUDY / 'individual/checks.csv')
    assert abs(float(checks['gamma']) - FACTOR*.6500948459214299) < 1e-12
    assert all(float(checks[k]) < 1e-8 for k in ['bellman_error', 'mass_error', 'soc_error', 'replay_error'])
    guards = json.loads((STUDY / 'protected_hashes.json').read_text())
    assert all(digest(ROOT / path) == value for path, value in guards.items())
    savecsv(STUDY / 'comparison.csv', report)
    (STUDY / 'comparison.json').write_text(json.dumps(report, indent=2))
    (STUDY / 'validation.json').write_text(json.dumps(dict(passed=True, weight_factor=FACTOR,
        certified_population_cases=5, matched_individual_replay=True, original_files_unchanged=True,
        baseline_common_cost=basecost, global_optimality_claim=False), indent=2))
    print('VPP 0.70 STUDY VALIDATED', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=int, choices=PCTS)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.case is not None:
        solve_case(args.case)
        return
    prepare()
    logs = STUDY / 'logs'
    logs.mkdir(exist_ok=True)
    state = {str(p): 'pending' for p in PCTS}
    def task(p):
        state[str(p)] = 'running'
        print('START VPP 0.70', p, flush=True)
        with (logs / f'pvowner{p}pct.log').open('a') as log:
            result = subprocess.run([sys.executable, '-u', __file__, '--case', str(p)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        return p, result.returncode
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(task, p) for p in [25, 100, 10, 50, 75]]
        for future in as_completed(futures):
            p, code = future.result()
            state[str(p)] = 'complete' if code == 0 else 'failed'
            (STUDY / 'status.json').write_text(json.dumps(state, indent=2))
            print('VPP 0.70 CASE FINISHED', p, state[str(p)], flush=True)
    assert all(value == 'complete' for value in state.values()), state
    replay()
    analyze()


if __name__ == '__main__':
    main()
