"""Isolated full-population ToU comparison at an intermediate q² weight."""
import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('MFG_HOUSEHOLD_THREADS', '2')
from campaign import ROOT, HERE, JULIA, Worker, SmoothOperator, np, core, savecsv
from run_all import export
from reporting import terms
import csv
import hashlib
import json
import shutil
import subprocess

STUDY = ROOT / 'results/simulations/tou_q2_55pct_20261115'
OLD = ROOT / 'results/simulations/ons_regional_operator_entropy0125_20261103'
NEW = ROOT / 'results/simulations/paper_q2_10pct_20261110/reference'
FACTOR = .55
PCTS = [10, 25, 50, 75, 100]
PV = .0362836702330571


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first(path):
    return next(csv.DictReader(path.open()))


def prepare():
    STUDY.mkdir(parents=True, exist_ok=True)
    design = dict(weight_factor=FACTOR, interpretation=('Arithmetic midpoint between 100% and 10%'
        if FACTOR == .55 else ('Additional intermediate weight between 55% and 100%'
        if FACTOR > .55 else 'Additional intermediate weight between 10% and 55%')),
        pv_share=PV, battery_ownership_percent=PCTS, operator_intervals=288,
        household_intervals=1000, Nb=141, Nd=141, entropy=.0125, barrier=5e-9,
        method='ToU only; unchanged tariff, demand, PV and storage', paper_update=False)
    path = STUDY / 'design.json'
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        path.write_text(json.dumps(design, indent=2) + '\n')
    protected = [ROOT / 'paper/main.tex', ROOT / 'paper/main.pdf']
    for root in [OLD, NEW]:
        for p in PCTS:
            protected += [root / f'pvowner{p}pct/tou/{name}' for name in ['trajectory.csv', 'summary.csv']]
    guard = STUDY / 'protected_hashes.json'
    if not guard.exists():
        guard.write_text(json.dumps({str(p.relative_to(ROOT)): digest(p) for p in protected}, indent=2))
    source = STUDY / 'source_snapshot'
    source.mkdir(exist_ok=True)
    for path in [__file__, HERE / 'tou_intermediate_replay.jl', HERE / 'campaign.py',
                 HERE / 'smooth_dispatch.py', HERE / 'household_worker.jl', HERE / 'run_all.py']:
        path = __import__('pathlib').Path(path)
        shutil.copy2(path, source / path.name)


def validate(folder, method='tou'):
    a = np.genfromtxt(folder / method / 'trajectory.csv', delimiter=',', names=True)
    summary = first(folder / method / 'summary.csv')
    sol = np.load(folder / method / 'solution.npz')
    baseline = np.loadtxt(folder / 'households_production/baseline_full.csv', delimiter=',')[:-1]
    E, P, _, scale = np.loadtxt(folder / 'households_production/household_config.csv', delimiter=',')
    assert len(a) == 1000
    assert max(abs(a['Q'] - baseline - a['power'])) < 1e-9
    assert max(abs(a['B_end'] - a['B_start'] - .024 * a['power'])) < 1e-8
    assert min(a['B_start']) > -1e-8 and max(a['B_end']) < E + 1e-8
    assert max(abs(a['power'])) < P + 1e-8
    assert min(a['absolute_power'] - abs(a['power'])) > -1e-8
    assert abs(.003 * .024 * sum(a['absolute_power']) - float(summary['throughput_cost'])) < 1e-9
    assert abs(.024 * sum(a['local_penalty']) - float(summary['local_penalty'])) < 1e-8
    assert max(float(summary[k]) for k in ['bellman_error', 'mass_error', 'operator_stationarity']) < 1e-8
    q = core.average_saved(a['Q'], a['hour'], np.linspace(0, 24, 289))
    assert max(abs(q - sol['q'])) < 1e-9
    op = core.Operator(n=288, blocks=800, regional=True, ramp_mode='hourly_average')
    reference = np.loadtxt(folder / 'households_production/baseline.csv', delimiter=',')
    load = op.household_load(q, reference)
    supply = sol['hydro'] + op.fixed + sol['wind'] + sol['solar'] + op.incidence @ sol['flow']
    for region in range(4):
        supply[region] += sol['thermal'][op.plant_regions == region].sum(axis=0)
    balance = float(max(abs(supply - load).ravel()))
    assert balance < 1e-8
    resource = np.vstack([sol['hydro'], sol['thermal']])
    assert np.min(resource - op.lower) > -1e-8 and np.max(resource - op.caps) < 1e-8
    hourly, caps = resource @ op.hour_average.T, op.caps @ op.hour_average.T
    change = np.diff(np.c_[op.initial, hourly], axis=1)
    previous = np.c_[np.maximum(op.initial, caps[:, 0]), caps[:, :-1]]
    assert np.max(change - op.up[:, None]) < 1e-8
    assert np.max(-change - np.maximum(op.down[:, None], previous - caps)) < 1e-8
    reserve = float(np.min(np.minimum(op.caps - resource,
        op.up[:, None] * op.cfg['reserve_response_hours']).sum(axis=0) - op.rho * load.sum(axis=0)))
    assert reserve > 0
    assert np.max(abs(sol['flow']) - op.flow_caps[:, None]) < 1e-8
    assert np.min(sol['reservoir']) > -1e-8
    assert np.max(abs(sol['reservoir'] - (op.S0[:, None] - np.cumsum(sol['hydro'], axis=1) * op.dt))) < 1e-8
    for key, cap in [('wind', op.wind), ('solar', op.solar)]:
        assert np.min(sol[key]) > -1e-8 and np.max(sol[key] - cap) < 1e-8
    H = sol['hydro']
    energy = H.sum(axis=1) * op.dt
    physical = (np.sum(sol['thermal'] * np.array(op.data['thermal_cost_brl_mwh'])[:, None]) * op.dt
        + np.sum(.5 * op.kappa * H * H / op.hcap) * op.dt
        + np.sum(op.a * energy + .5 * op.beta / op.Smax * energy**2)) / (1000 * op.cfg['households'] / 1e6)
    assert abs(physical - float(summary['physical_cost'])) < 1e-8
    assert abs(physical + float(summary['throughput_cost']) - float(summary['common_cost'])) < 1e-8
    return dict(passed=True, balance_error=balance, reserve_margin_gw=reserve, exchange_scale=float(scale))


def solve():
    op = SmoothOperator(n=288)
    op.retain_sensitivity = False
    op.newton_iteration_limit = 500
    op.native_iteration_limit = 1500
    op.cache_path = STUDY / 'dispatch_warm.npz'
    tariff = core.average_saved(np.array([.45, .70, .45, .70, 1., .70, .45]),
        np.array([0., 5 + 40/60, 7., 17., 18., 21., 22.]), op.edges)
    for p in PCTS:
        folder = STUDY / f'pvowner{p}pct'
        folder.mkdir(exist_ok=True)
        if (folder / 'validation.json').exists():
            print('REUSED CERTIFIED CASE', p, flush=True)
            continue
        print('START ToU INTERMEDIATE', p, flush=True)
        worker = None
        try:
            old_folder = OLD / f'pvowner{p}pct'
            oldscale = np.loadtxt(old_folder / 'households_production/household_config.csv', delimiter=',')[3]
            worker = Worker(folder / 'households_production', p/100, op.edges,
                pv_share=PV, exchange_scale=FACTOR * oldscale,
                initial_distribution=old_folder / 'households_production/initial_distributions.csv')
            E, P, owner, scale = worker.config
            assert abs(scale - FACTOR * oldscale) < 1e-12
            assert abs(owner - PV*p/100) < 1e-12
            baseline = np.loadtxt(old_folder / 'households_production/baseline.csv', delimiter=',')
            assert max(abs(worker.baseline - baseline)) < 1e-12
            response = worker.response(tariff)
            print('HOUSEHOLD RESPONSE READY', p, response['seconds'], flush=True)
            dispatch = op.solve(response['q'], worker.baseline)
            export(folder, 'tou', response, dispatch, op, tariff, E, P)
            np.savez_compressed(folder / 'tou/solution.npz', q=response['q'], signal=tariff,
                price=dispatch['price'], **{k: dispatch[k] for k in ['hydro', 'thermal', 'wind', 'solar', 'flow', 'reservoir']})
            coefficients = list(csv.DictReader((old_folder / 'household_coefficients.csv').open()))
            for row in coefficients:
                row['gamma'] = float(row['gamma']) * FACTOR
                row['exchange_scale'] = float(row['exchange_scale']) * FACTOR
            savecsv(folder / 'household_coefficients.csv', coefficients)
        finally:
            if worker:
                worker.close()
        check = validate(folder)
        (folder / 'validation.json').write_text(json.dumps(check, indent=2))
        print('COMPLETE ToU INTERMEDIATE', p, first(folder / 'tou/summary.csv')['common_cost'], flush=True)


def replay():
    target = STUDY / 'individual'
    if (target / 'checks.csv').exists():
        return
    target.mkdir(exist_ok=True)
    source = ROOT / 'results/simulations/q2_weight_sensitivity_20261110/inputs'
    for name in ['demand_paths.csv', 'initial_distributions.csv', 'selected_path_zero_based.txt']:
        shutil.copyfile(source / name, target / name)
    a = np.genfromtxt(STUDY / 'pvowner25pct/tou/trajectory.csv', delimiter=',', names=True)
    np.savetxt(target / 'tariff.csv', np.c_[a['hour'], a['signal']], delimiter=',', header='hour,price', comments='')
    subprocess.run([JULIA, '--startup-file=no', '--threads=2', str(HERE / 'tou_intermediate_replay.jl'),
        str(OLD), str(target), str(FACTOR)], cwd=ROOT, check=True)


def analyze():
    report = []
    a = np.genfromtxt(OLD / 'pvowner100pct/baseline/trajectory.csv', delimiter=',', names=True)
    baseline = core.average_saved(a['Q'], a['hour'], np.linspace(0, 24, 289))
    b = np.genfromtxt(OLD / 'pvowner100pct/bmp/trajectory.csv', delimiter=',', names=True)
    bmp = core.average_saved(b['Q'], b['hour'], np.linspace(0, 24, 289))
    denominator = terms(baseline, baseline)['shape_stress'] - terms(bmp, baseline)['shape_stress']
    basecost = float(first(OLD / 'pvowner100pct/baseline/summary.csv')['common_cost'])
    for factor, root in [(1., OLD), (FACTOR, STUDY), (.1, NEW)]:
        for p in PCTS:
            folder = root / f'pvowner{p}pct'
            summary = first(folder / 'tou/summary.csv')
            a = np.genfromtxt(folder / 'tou/trajectory.csv', delimiter=',', names=True)
            q = core.average_saved(a['Q'], a['hour'], np.linspace(0, 24, 289))
            shape = terms(q, baseline)
            report.append(dict(weight_factor=factor, ownership_pct=p,
                common_cost=float(summary['common_cost']),
                cost_saving_percent=100 * (basecost-float(summary['common_cost']))/basecost,
                recovery_percent=100*(terms(baseline, baseline)['shape_stress']-shape['shape_stress'])/denominator,
                **shape))
    checks = list(csv.DictReader((STUDY / 'individual/checks.csv').open()))
    assert len(checks) == 1
    assert abs(float(checks[0]['gamma']) - FACTOR * .6500948459214299) < 1e-12
    assert all(float(checks[0][k]) < 1e-8 for k in ['bellman_error', 'mass_error', 'soc_error', 'replay_error'])
    guards = json.loads((STUDY / 'protected_hashes.json').read_text())
    assert all(digest(ROOT / path) == value for path, value in guards.items())
    savecsv(STUDY / 'comparison.csv', report)
    (STUDY / 'comparison.json').write_text(json.dumps(report, indent=2))
    (STUDY / 'validation.json').write_text(json.dumps(dict(passed=True, weight_factor=FACTOR,
        certified_population_cases=5, matched_individual_replay=True,
        original_files_unchanged=True, baseline_common_cost=basecost), indent=2))
    print('VALIDATED ALL CASES', json.dumps(report), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--factor', type=float, choices=[.25, .4, .55, .7, .85], default=.55)
    args = parser.parse_args()
    FACTOR = args.factor
    STUDY = ROOT / f'results/simulations/tou_q2_{round(100*FACTOR)}pct_20261115'
    prepare()
    solve()
    replay()
    analyze()
