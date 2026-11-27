"""Reconstruct feasibility witnesses independently from the screen's matrices."""
from australia_adoption import STUDY, ROOT, core, np, json, OUT, HOUSEHOLD_STEPS
import hashlib


def main():
    design = json.loads((STUDY/'design.json').read_text())
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
               for name, digest in design['source_hashes'].items())
    rows = json.loads((STUDY/'screen.json').read_text())
    op = core.Operator(n=288, blocks=800, regional=True, ramp_mode='hourly_average')
    reference = np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv', delimiter=',')
    population = op.cfg['households']/1e6
    records = []
    for row in rows:
        solar, battery = row['pv_share'], row['battery_population_share']
        assert 0 <= battery <= solar*.15+1e-14 and solar <= .4
        assert abs(row['battery_conditional_share']*solar-battery) < 1e-14
        key = f"pv{100*solar:.6g}_pvowner{100*row['battery_conditional_share']:.6g}"
        a = np.load(STUDY/(key+'.npz'))
        assert len(a['baseline_full']) == HOUSEHOLD_STEPS
        baseline = core.average_saved(a['baseline_full'], np.arange(1000)*.024, op.edges)
        assert max(abs(baseline-a['baseline'])) < 1e-11
        power = a['storage_power'] if battery else np.zeros(1000)
        power5 = core.average_saved(power, np.arange(1000)*.024, op.edges)
        absorption = a['extra_absorption_gw'] if not row['feasible'] else np.zeros((4,288))
        load = op.household_load(baseline+power5, reference) + absorption
        x = a['dispatch_variables']
        equality = max(abs(op.eq@x-np.r_[(load-op.fixed).ravel(), np.zeros(op.nr)]))
        rhs = op.rhs.copy(); rhs[op.reserve_rows] = -op.rho*load.sum(axis=0)
        inequality = max(0., max(op.upper@x-rhs))
        physical = 0.
        if battery:
            b = a['storage_soc']
            physical = max(max(abs(b-np.cumsum(.024*power))), max(0., -min(b)),
                           max(0., max(b)-row['capacity_kwh']),
                           max(0., max(abs(power))-row['power_kw']))
        assert max(equality, inequality, physical) < 2e-7, key
        if not row['feasible']:
            d = row['absorption_diagnostic']
            assert row['solver_status']==2 and d['feasible']
            assert min(absorption.ravel()) > -1e-9
            assert abs(absorption.sum()/12-d['extra_absorption_gwh']) < 1e-7
            assert d['primal_dual_gap'] < 1e-6
        records.append(dict(case=key, feasible_in_original_model=row['feasible'],
                            balance_error=float(equality), inequality_error=float(inequality),
                            storage_error=float(physical)))
    report = dict(passed=True, cases=len(records),
                  feasible_cases=sum(row['feasible'] for row in rows),
                  maximum_balance_error=max(row['balance_error'] for row in records),
                  maximum_storage_error=max(row['storage_error'] for row in records),
                  interpretation='Diagnostic absorption is excluded from original-model feasibility',
                  records=records)
    (STUDY/'independent_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='records'}, indent=2))


if __name__ == '__main__':
    main()
