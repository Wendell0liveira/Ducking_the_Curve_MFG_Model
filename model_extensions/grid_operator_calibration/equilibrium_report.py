"""Audit saved equilibrium experiments and make a separate, non-manuscript report."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from dispatch import GridOperator, ROOT

TESTS = ROOT / 'tests'
RUNS = ['coarse25_verified', 'medium25', 'fine25', 'coarse100',
        'coarse25_flat', 'coarse25_segments80']
DAYS = ['2024-09-05', '2024-09-28']


def read_csv(path):
    return np.genfromtxt(path, delimiter=',', names=True, ndmin=1)


def main():
    summaries = []
    profiles = {}
    errors = dict(saved_policy_mixture=0., saved_regret=0., bellman=0.,
                  probability_mass=0., soc=0., balance_gw=0., inequality_gw=0.)
    for name in RUNS:
        root = TESTS / name
        design = json.loads((root / 'design.json').read_text())
        for path, digest in design['source_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
        papers = json.loads((root / 'paper_before.json').read_text())
        for path, digest in papers.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
        assert json.loads((root / 'paper_unchanged.json').read_text())['unchanged']
        for row in json.loads((root / 'summary.json').read_text()):
            assert row['converged'] and -1e-8 <= row['regret_brl_household'] <= 1e-7
            assert row['operator_price_support_gap_brl_household'] < 1e-7
            day = row['day']; folder = root / day
            a = read_csv(folder / 'trajectory.csv'); profiles[name, day] = a
            weights = read_csv(folder / 'policy_weights.csv')
            assert abs(sum(weights['weight'])-1) < 1e-9 and min(weights['weight']) > -1e-9
            mixed = np.zeros((24, 6)); local = 0.
            for ident, weight in zip(weights['worker_response_id'], weights['weight']):
                r = np.loadtxt(root / f'households/response_{int(ident)}.csv', delimiter=',')
                c = np.loadtxt(root / f'households/checks_{int(ident)}.csv', delimiter=',')
                mixed += weight*r; local += weight*c[0]
            err = max(abs(mixed[:, 0]-a['exchange_kw_household']))
            assert err < 1e-10
            errors['saved_policy_mixture'] = max(errors['saved_policy_mixture'], float(err))
            final_id = int(min(weights['worker_response_id'])) + row['iterations']
            oracle = np.loadtxt(root / f'households/response_{final_id}.csv', delimiter=',')
            checks = np.loadtxt(root / f'households/checks_{final_id}.csv', delimiter=',')
            price = np.loadtxt(root / f'households/request_{final_id}.csv', delimiter=',')
            assert max(abs(price-a['price_brl_kwh'])) < 1e-12
            regret = local + price@mixed[:, 0] - checks[0] - price@oracle[:, 0]
            assert abs(regret-row['regret_brl_household']) < 1e-10
            errors['saved_regret'] = max(errors['saved_regret'], float(abs(regret-row['regret_brl_household'])))
            history = read_csv(folder / 'history.csv')
            for key, field in [('bellman', 'bellman_error'), ('probability_mass', 'mass_error'),
                               ('soc', 'soc_error'), ('balance_gw', 'operator_balance_error_gw'),
                               ('inequality_gw', 'operator_inequality_error_gw')]:
                errors[key] = max(errors[key], float(max(history[field])))
            summaries.append(dict(run=name, Nb=design['Nb'], Nd=design['Nd'], Nt=design['Nt'],
                                  pv_owner_battery_fraction=design['fraction'], **row))

    comparisons = []
    for left, right in [('coarse25_verified', 'medium25'), ('medium25', 'fine25'),
                        ('coarse25_verified', 'coarse25_flat'),
                        ('coarse25_verified', 'coarse25_segments80')]:
        for day in DAYS:
            a, b = profiles[left, day], profiles[right, day]
            comparisons.append(dict(first=left, second=right, day=day,
                max_price_difference_brl_mwh=float(1000*max(abs(a['price_brl_kwh']-b['price_brl_kwh']))),
                max_grid_change_difference_gw=float(82.682*max(abs(a['storage_power_kw_household']-b['storage_power_kw_household']))),
                baseline_daily_energy_difference_percent=float(100*(sum(b['baseline_kw_household'])/sum(a['baseline_kw_household'])-1))))

    holdout = json.loads((ROOT/'output/summary.json').read_text())['holdout']
    observed = np.array(GridOperator(DAYS[1]).data['cmo_brl_mwh'])
    model_peak = float(max(GridOperator(DAYS[1]).solve()['price']))
    report = dict(passed=True, cases=len(summaries), maximum_errors=errors,
                  comparisons=comparisons, cases_detail=summaries, empirical_holdout=holdout,
                  spike_day=dict(day=DAYS[1], observed_peak_brl_mwh=float(max(observed)),
                                 reference_model_peak_brl_mwh=model_peak),
                  paper_files_unchanged=len(papers))
    (TESTS/'validation.json').write_text(json.dumps(report, indent=2))

    lines = ['# Operator–household test results — 16 October 2026', '',
        '**Verdict: the revised operator works as a coupled finite-grid MFG experiment. '
        'It is not yet a validated reproduction of real-grid prices. The paper and production model remain unchanged.**', '',
        '## Coupled equilibrium', '',
        'All 12 day/configuration cases passed. A fresh household HJB best response has aggregate expected '
        'regret below 1e-7 BRL per household per day. A separate optimization verifies that the selected '
        'price supports the full operator cost function, including demand-dependent reserves. '
        'This is stronger than stopping because successive price iterates look similar.', '',
        '| Configuration | Day | Iterations | Household regret (BRL/day) | Price range (BRL/MWh) | Largest grid-load change (GW) |',
        '|---|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['run']} | {r['day']} | {r['iterations']} | {max(0,r['regret_brl_household']):.2e} | "
                     f"{1000*r['price_min_brl_kwh']:.1f}–{1000*r['price_max_brl_kwh']:.1f} | {r['max_grid_load_change_gw']:.3f} |")
    lines += ['', 'Coarse: 41 battery × 41 demand × 289 time nodes. Medium: 81 × 81 × 577. '
        'Fine: 141 × 141 × 1001, the paper-resolution household grid. The main case has batteries '
        'for 25% of PV owners (0.907% of all households); the high-ownership test has batteries for '
        '100% of PV owners (3.628% of all households), not 100% of households. The high-ownership case '
        'was tested at coarse resolution only.', '',
        '## Numerical sensitivity', '',
        '| Comparison | Day | Largest price difference (BRL/MWh) | Largest storage-induced grid-load difference (GW) | Baseline energy difference |',
        '|---|---|---:|---:|---:|']
    for c in comparisons:
        lines.append(f"| {c['first']} → {c['second']} | {c['day']} | {c['max_price_difference_brl_mwh']:.3f} | "
                     f"{c['max_grid_change_difference_gw']:.4f} | {c['baseline_daily_energy_difference_percent']:.3f}% |")
    lines += ['', 'Each numerical resolution recomputes its no-storage baseline and holds the same observed '
        'national reference requirement. Compare storage-induced load changes; total household exchange also '
        'contains baseline discretization error. Small equilibrium regret certifies each discrete problem, '
        'not convergence to the continuous-state model. Flat-price initialization and 80 hydro segments '
        'were tested at coarse household resolution.', '',
        '## Physical and accounting checks', '',
        f"Maximum coupled balance residual: {errors['balance_gw']:.2e} GW; inequality violation: {errors['inequality_gw']:.2e} GW. "
        f"Maximum household Bellman consistency error: {errors['bellman']:.2e} BRL; probability-mass error: {errors['probability_mass']:.2e}; "
        f"SOC accounting error: {errors['soc']:.2e} kWh.", '',
        'The independent dispatch suite also passed 72 one-sided marginal-price checks and 16 convex-support/monotonicity checks. '
        'It checks ramping, minima, availability, reserves, reservoir accounting, national/household unit conversion, '
        'and explicit rejection of infeasible demand. The reserve-price test exercises all 24 hours.', '',
        '## Realism: the remaining problem', '',
        f"On the ten-day historical evaluation, hourly hydro MAE falls from {holdout['old_hydro_hourly_mae_gw']:.2f} to "
        f"{holdout['hydro_hourly_mae_gw']:.2f} GW. Price RMSE falls from {holdout['old_cmo_rmse_brl_mwh']:.2f} to "
        f"{holdout['cmo_rmse_brl_mwh']:.2f} BRL/MWh, but a previous-day price benchmark already obtains "
        f"{holdout['persistence_cmo_rmse_brl_mwh']:.2f} BRL/MWh.", '',
        f"On 28 September, the observed national load-weighted CMO peaks at {max(observed):.1f} BRL/MWh; "
        f"the reference-load operator peaks at {model_peak:.1f} BRL/MWh. Coupled convergence on that day does not mean the observed spike is reproduced.", '',
        'Previous-day thermal generation also predicts aggregate thermal output more accurately than this operator '
        '(0.72 versus 1.15 GW MAE). Matched-plant normalized absolute error remains 37.04%. '
        'Only 47.63% of thermal energy is represented by endogenous matched plants; the remainder is fixed observed output.', '',
        'These are conditional replays with observed availability and renewable output, a typical household day, '
        'and a fitted national hydro cost. They are not forecasts. One month, empirical operating envelopes, '
        'no network congestion, no full unit commitment, and no hydraulic cascades limit the realism claim. '
        'The formulation was debugged on the full month, so the chronological evaluation is not a pristine prospective test.', '',
        '## Interpretation and next decision', '',
        'Prices now come from constrained dispatch marginal costs. A fully corrective policy-column LP finds '
        'household population mixtures and a jointly supporting wholesale price. The unchanged HJB supplies '
        'a fresh best response and the stopping certificate. Policy mixing represents feasible randomized '
        'population policies on the existing Bellman discretization; it does not establish uniqueness or a '
        'deterministic pure-policy equilibrium. The solver minimizes the MFG potential; it is not the VPP '
        'aggregate-bill optimization and does not validate the old VPP price Hessian.', '',
        'Household battery efficiency, initial empty SOC, free terminal SOC, and quadratic exchange penalties '
        'remain those of the existing model. Terminal energy can be positive. Prices are wholesale BRL/kWh '
        'passed directly to households for this experiment; a realistic retail tariff requires separate justification. '
        'Objective changes include fitted hydro opportunity cost and are not estimates of realized cash savings.', '',
        '**Use this as an experimental replacement candidate, not yet as evidence that Brazilian scarcity prices '
        'are reproduced. Before making that claim in the paper, test additional months and improve the missing '
        'scarcity/commitment/network mechanisms.**', '',
        f'Hashes confirm that {len(papers)} paper/Overleaf files are unchanged. Raw run folders contain prices, '
        'generation, SOC, policy weights, per-iteration certificates, source hashes, and paper-file hashes. '
        'An initial coarse run stopped while serializing a NumPy boolean after solving its first day; '
        'the serialization was fixed, and `coarse25_verified` reran both days successfully. '
        'The incomplete `coarse25` folder is excluded from all reported results.', '',
        '![Prices and household response](equilibrium_validation.png)', '',
        'Reproduce the saved-result audit and figure with `python equilibrium_report.py`. '
        'Run `python verify.py` for the independent dispatch checks. Each run\'s `design.json` records the '
        'arguments for `python equilibrium_test.py --output tests/NEW_NAME`, with `--days 2024-09-05,2024-09-28`.']
    (TESTS/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    try:
        import matplotlib
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".local/python/solar_plot_dependencies"))
        import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), sharex='col', constrained_layout=True)
    for j, day in enumerate(DAYS):
        op = GridOperator(day); ref = op.solve(); a = profiles['fine25', day]
        axes[0, j].plot(np.arange(24), op.data['cmo_brl_mwh'], color='#b45309', label='Observed CMO')
        axes[0, j].step(np.arange(24), ref['price'], where='post', color='#64748b', label='Model: reference load')
        axes[0, j].step(np.arange(24), 1000*a['price_brl_kwh'], where='post', color='#0369a1', label='Model: household equilibrium')
        axes[0, j].set_title(day); axes[0, j].set_ylabel('Wholesale price (BRL/MWh)')
        for name, label, color in [('coarse25_verified', '41 × 41 × 289', '#94a3b8'),
                                    ('medium25', '81 × 81 × 577', '#7c3aed'),
                                    ('fine25', '141 × 141 × 1001', '#0369a1')]:
            b = profiles[name, day]
            axes[1, j].step(np.arange(24), 82.682*b['storage_power_kw_household'], where='post', label=label, color=color)
        axes[1, j].axhline(0, color='#aaa', linewidth=.7)
        axes[1, j].set_xlabel('Hour'); axes[1, j].set_ylabel('Storage-induced grid-load change (GW)')
        for ax in axes[:, j]: ax.grid(alpha=.2); ax.set_xlim(0, 23); ax.legend(fontsize=8)
    fig.suptitle('Coupled operator tests: convergence passes; observed price spikes remain unexplained\n25% of PV owners have batteries • same household model • two September 2024 grid days', fontsize=12)
    fig.savefig(TESTS/'equilibrium_validation.png', dpi=170)
    fig.savefig(TESTS/'equilibrium_validation.svg')
    print(json.dumps(dict(passed=True, cases=len(summaries), maximum_errors=errors, comparisons=comparisons), indent=2))


if __name__ == '__main__':
    main()
