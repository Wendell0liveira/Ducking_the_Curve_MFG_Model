"""Australia-inspired adoption screen, retaining the calibrated Brazilian system.

PV adoption is a fraction of all households. Battery ownership is conditional
on having PV, so the population battery fraction is pv_share * ownership.
This is a physical feasibility exploration, not a household equilibrium study.
"""
from pv_growth import *
from bess_common_cost import Storage
import hashlib

STUDY = ROOT / 'results/simulations/australia_pvowner_adoption_20261109'
PV_SHARES = [REFERENCE_SHARE, .10, .20, .30, .40]
BATTERY_OWNERSHIP = [0., .025, .05, .10, .15]
SOURCES = [
    dict(title='Australian Government Your Home: Renewable energy',
         url='https://www.yourhome.gov.au/energy/renewable-energy',
         accessed='2026-11-09', statistic='Over 40% of Australian households have rooftop PV'),
    dict(title='Finder 2026 Energy Report',
         url='https://www.finder.com.au/energy/finder-2026-energy-report',
         accessed='2026-11-09', updated='2026-10-07',
         statistic='June 2026 survey: 39% solar, including 16% solar plus battery; 1,008 Australian adults',
         interpretation='Survey benchmark; not an administrative installation count'),
]


def baseline(share, edges):
    """Generate the actual unchanged fine-grid demand law, without an HJB solve."""
    folder = STUDY / f'pv{100*share:.6g}pct'
    folder.mkdir(parents=True, exist_ok=True)
    law = folder / 'initial_distributions.csv'
    metadata = initial_law(share, law)
    worker_folder = folder / 'households'
    if not (worker_folder / 'baseline_full.csv').exists():
        worker = None
        try:
            worker = Worker(worker_folder, .15, edges, pv_share=share,
                            initial_distribution=law,
                            exchange_scale=.16/(REFERENCE_SHARE*.15))
        finally:
            if worker is not None:
                worker.close()
    full = np.loadtxt(worker_folder / 'baseline_full.csv', delimiter=',')[:-1]
    q = np.loadtxt(worker_folder / 'baseline.csv', delimiter=',')
    assert len(full) == HOUSEHOLD_STEPS and len(q) == OPERATOR_STEPS
    assert max(abs(average(full, np.arange(HOUSEHOLD_STEPS)*24/HOUSEHOLD_STEPS)-q)) < 1e-11
    per_owner = np.loadtxt(worker_folder / 'household_config.csv', delimiter=',')[:2] / (share*.15)
    metadata.update(per_battery_owner_capacity_kwh=float(per_owner[0]),
                    per_battery_owner_power_kw=float(per_owner[1]))
    (folder / 'design.json').write_text(json.dumps(metadata, indent=2))
    return q, full, per_owner


def physical_problem(op, load, storage=None, absorption=False):
    """Joint dispatch/storage feasibility on the existing 1000/288 grids.

    Optional nonnegative absorption is diagnostic only. It is never silently
    included in the dispatch model or counted as a battery policy.
    """
    population = op.cfg['households']/1e6
    eq = op.eq
    rhs_eq = np.r_[(load-op.fixed).ravel(), np.zeros(op.nr)]
    upper = op.upper
    rhs = op.rhs.copy()
    rhs[op.reserve_rows] = -op.rho*load.sum(axis=0)
    bounds = list(op.bounds)
    if storage is not None:
        eqmap = sparse.lil_matrix((op.eq.shape[0], storage.size))
        for region in range(op.nr):
            for t in range(op.n):
                eqmap[region*op.n+t, 3*storage.n+t] = -population*op.weights[region]*storage.P
        reserve = sparse.lil_matrix((len(rhs), storage.size))
        for t, row in enumerate(op.reserve_rows):
            reserve[row, 3*storage.n+t] = op.rho*population*storage.P
        eq = sparse.vstack([
            sparse.hstack([eq, eqmap.tocsr()]),
            sparse.hstack([sparse.csr_matrix((storage.neq, op.nv)), storage.C[:storage.neq]])
        ], format='csr')
        rhs_eq = np.r_[rhs_eq, storage.b[:storage.neq]]
        upper = sparse.vstack([
            sparse.hstack([upper, reserve.tocsr()]),
            sparse.hstack([sparse.csr_matrix((len(storage.b)-storage.neq, op.nv)), storage.C[storage.neq:]])
        ], format='csr')
        rhs = np.r_[rhs, storage.b[storage.neq:]]
        bounds += [(None, None)]*storage.size
    absorption_start = len(bounds)
    if absorption:
        injection = sparse.vstack([
            sparse.eye(op.nr*op.n),
            sparse.csr_matrix((eq.shape[0]-op.nr*op.n, op.nr*op.n))
        ], format='csr')
        eq = sparse.hstack([eq, -injection], format='csr')
        reserve_absorption = sparse.lil_matrix((len(rhs), op.nr*op.n))
        for t, row in enumerate(op.reserve_rows):
            for region in range(op.nr):
                reserve_absorption[row, region*op.n+t] = op.rho
        upper = sparse.hstack([upper, reserve_absorption.tocsr()], format='csr')
        bounds += [(0, None)]*(op.nr*op.n)
    objective = np.zeros(len(bounds))
    if absorption:
        objective[absorption_start:] = op.dt
    result = linprog(objective, A_eq=eq, b_eq=rhs_eq, A_ub=upper, b_ub=rhs,
                     bounds=bounds, method='highs',
                     options={'primal_feasibility_tolerance':1e-8,
                              'dual_feasibility_tolerance':1e-8})
    checks = dict(feasible=bool(result.success), solver_status=int(result.status),
                  solver_message=result.message)
    arrays = {}
    if result.success:
        equality = float(max(abs(eq@result.x-rhs_eq)))
        inequality = float(max(0, max(upper@result.x-rhs)))
        bound_error = max([0.] + [max(0., low-result.x[i]) for i, (low, _) in enumerate(bounds) if low is not None]
                          + [max(0., result.x[i]-high) for i, (_, high) in enumerate(bounds) if high is not None])
        assert max(equality, inequality, bound_error) < 2e-7
        checks.update(balance_and_dynamics_error=equality, inequality_error=inequality,
                      bound_error=float(bound_error))
        dual = float(rhs_eq@result.eqlin.marginals + rhs@result.ineqlin.marginals)
        dual += sum(low*result.lower.marginals[i] for i, (low, _) in enumerate(bounds) if low is not None and np.isfinite(low))
        dual += sum(high*result.upper.marginals[i] for i, (_, high) in enumerate(bounds) if high is not None and np.isfinite(high))
        checks.update(primal_dual_gap=float(abs(result.fun-dual)))
        assert checks['primal_dual_gap'] < 1e-6
        arrays['dispatch_variables'] = result.x[:op.nv]
        if storage is not None:
            u = result.x[op.nv+storage.n:op.nv+2*storage.n]
            soc = storage.P*storage.dt*np.cumsum(u)
            power = storage.P*u
            err = max(0., float(-min(soc)), float(max(soc)-storage.E),
                      float(max(abs(power))-storage.P))
            assert err < 2e-7
            checks.update(storage_error=err, final_storage_kwh=float(soc[-1]))
            arrays.update(storage_power=power, storage_soc=soc)
        if absorption:
            extra = result.x[absorption_start:].reshape(op.nr, op.n)
            checks.update(extra_absorption_gwh=float(extra.sum()*op.dt),
                          peak_extra_absorption_gw=float(extra.sum(axis=0).max()))
            arrays['extra_absorption_gw'] = extra
    elif result.status != 2:
        raise RuntimeError('Unresolved feasibility solve: '+result.message)
    return checks, arrays


def main():
    STUDY.mkdir(parents=True, exist_ok=True)
    design = dict(pv_shares=PV_SHARES, battery_conditional_shares=BATTERY_OWNERSHIP,
                  maximum_pv_share=.40, maximum_battery_conditional_share=.15,
                  maximum_battery_population_share=.40*.15,
                  denominator='PV: all households; batteries: PV owners; population battery share = PV * ownership',
                  population_share_constraint='0 <= battery_share <= pv_share',
                  benchmark_conditional_ownership=.15,
                  benchmark_population_battery_share=.40*.15,
                  battery_limit_basis='Explicit user choice: 15% of PV-owning households; survey battery statistic has a different denominator',
                  sources=SOURCES, **configuration(),
                  assumptions=['Brazilian calibration, fixed reference background and generation fleet',
                               'Original per-owner energy and power, zero initial and free terminal storage',
                               'Ideal aggregate central storage: feasibility bound, not MFG/VPP/ToU results',
                               'No curtailment or extra absorption in original model; absorption solved separately as diagnostic'])
    source_paths = [Path(__file__), HERE/'household_worker.jl', HERE/'bess_common_cost.py',
                    ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',
                    ROOT/'model_extensions/ons_fine_dispatch/data/regional.json',
                    ROOT/'model_extensions/grid_operator_calibration/data/parameters.json']
    design['source_hashes'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in source_paths}
    (STUDY / 'design.json').write_text(json.dumps(design, indent=2))
    op = core.Operator(n=OPERATOR_STEPS, blocks=800, regional=True, ramp_mode='hourly_average')
    reference = np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv', delimiter=',')
    rows = []
    for share in PV_SHARES:
        q, full, per_owner = baseline(share, op.edges)
        load = op.household_load(q, reference)
        for ownership in BATTERY_OWNERSHIP:
            battery = share*ownership
            key = f'pv{100*share:.6g}_pvowner{100*ownership:.6g}'
            print('SCREEN', key, flush=True)
            storage = Storage(*(per_owner*battery), q) if battery else None
            case, arrays = physical_problem(op, load, storage)
            case.update(pv_share=share, battery_population_share=battery,
                        battery_conditional_share=battery/share,
                        capacity_kwh=float(per_owner[0]*battery),
                        power_kw=float(per_owner[1]*battery),
                        minimum_regional_load_gw=float(load.min()),
                        minimum_total_load_gw=float(load.sum(axis=0).min()))
            if not case['feasible']:
                diagnostic, diagnostic_arrays = physical_problem(op, load, storage, absorption=True)
                case['absorption_diagnostic'] = diagnostic
                arrays.update(diagnostic_arrays)
            np.savez_compressed(STUDY/(key+'.npz'), baseline=q, baseline_full=full, **arrays)
            rows.append(case)
            (STUDY/'screen.json').write_text(json.dumps(rows, indent=2))
            print(json.dumps(case), flush=True)
    (STUDY/'validation.json').write_text(json.dumps(dict(
        passed=True, cases=len(rows), feasible_cases=sum(row['feasible'] for row in rows),
        interpretation='Physical feasibility only; no operating-cost or equilibrium claim',
        configuration_signature=signature()), indent=2))


if __name__ == '__main__':
    main()
