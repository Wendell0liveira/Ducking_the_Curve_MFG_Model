"""Render manuscript figures from the Cemig tariff and saved operating scenarios."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / '.local/python/ons_bess_dependencies'))
sys.path.insert(0, str(ROOT / 'model_extensions/ons_operator_production'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from plot_cost import plot_cost_detail
from reporting import average

STUDY = ROOT / 'results/simulations/paper_cemig_q2_restored_20261130'
OUT = PAPER / 'figures/results_study'
METHODS = ('tou', 'mfg', 'vpp', 'bess')
SHARES = (10, 25, 50, 75, 100)
COLORS = dict(tou='#dc9700', mfg='#008c73', vpp='#7b2cbf', bess='#0072a8', baseline='#555555')
LABELS = dict(tou='ToU', mfg='MFG', vpp='VPP', bess='BESS', baseline='No battery')

def aggregate_profiles(output):
    hours = np.arange(288) / 12
    shades = plt.cm.viridis(np.linspace(.05, .85, len(SHARES)))
    for field, label, stem in [('Q', 'Net demand (kW / household)', '04_current_net_demand'),
                               ('price', 'Operator price (R$ / kWh)', '05_current_prices')]:
        def series(method, share):
            file = 'trajectory.csv' if field == 'Q' else 'dispatch.csv'
            path = STUDY / 'reference' / f'pvowner{share}pct' / method / file
            data = np.genfromtxt(path, delimiter=',', names=True)
            return average(data[field], data['hour'])
        fig, grid = plt.subplots(2, 2, figsize=(8.3, 4.4), sharex=True, sharey=True,
                                 layout='constrained', gridspec_kw={'wspace': .12})
        axes = grid.ravel()
        baseline = series('baseline', 100)
        for ax, method in zip(axes, METHODS):
            for pct, color in zip(SHARES, shades):
                ax.plot(hours, series(method, pct), lw=1.25, color=color, label=f'{pct}%')
            ax.plot(hours, baseline, '--', lw=1, color='.4', label='No battery')
            ax.set(title=LABELS[method], xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
            ax.grid(alpha=.18)
        fig.supylabel(label)
        for ax in grid[-1]:
            ax.set_xlabel('Hour')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', frameon=False,
                   ncol=6, title='PV owners with batteries', fontsize=8, title_fontsize=8)
        fig.savefig(output / (stem + '.pdf'))
        plt.close(fig)

def household(output):
    meta = json.loads((STUDY / 'agent_validation.json').read_text())
    folder = STUDY / 'mechanisms/pvowner25pct/medium_pv_battery'
    def sample(name):
        path = folder / name
        if not path.exists():
            path = path.with_suffix('.csv.gz')
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt') as f:
            for i, row in enumerate(csv.reader(f)):
                if i == meta['representative_path_index_zero_based']:
                    return np.array(row, dtype=float)
        raise ValueError(f'Missing representative path in {path}')
    t = np.arange(1000) * .024
    raw = np.genfromtxt(ROOT / 'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv',
                        delimiter=',', names=True)
    profile = raw['gbar_kw_per_kwp_hourly_mean']
    solar = meta['power_capacity_kw'] * np.maximum(0, PchipInterpolator(
        np.r_[raw['hour'], 24], np.r_[profile, profile[0]])(t))
    demand = sample('demand_paths.csv')[:-1]
    assert np.isclose(.024 * sum(demand), meta['daily_demand_kwh'])
    base = demand - solar
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.4), sharex=True, layout='constrained')
    axes[0].plot(t, base, '--', lw=1, color='.5', label='No battery')
    policy = f"vpp_component_{meta['vpp_complete_policy_component']}"
    for method, subfolder in [('tou', 'tou'), ('mfg', 'mfg'), ('vpp', policy)]:
        power = sample(f'{subfolder}/sample_power.csv')
        label = 'Assigned VPP' if method == 'vpp' else LABELS[method]
        style = ':' if method == 'vpp' else '-'
        soc = np.r_[0, .024 * np.cumsum(power)]
        assert soc.min() >= -1e-8 and soc.max() <= meta['energy_capacity_kwh'] + 1e-8
        for ax, hours, y in zip(axes, (t, t, np.r_[t, 24]), (base + power, power, soc)):
            ax.plot(hours, y, color=COLORS[method], label=label, ls=style, lw=1.3)
    for ax, label in zip(axes, ('Grid exchange (kW)', 'Battery power (kW)', 'Stored energy (kWh)')):
        ax.set(ylabel=label, xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
        ax.grid(alpha=.18)
    axes[-1].set_xlabel('Hour')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', frameon=False, ncol=4)
    fig.savefig(output / '02_matched_household.pdf')
    plt.close(fig)

def cost_recovery(output):
    dense = STUDY / 'cost_recovery_5pct'
    assert json.loads((dense / 'validation.json').read_text())['passed']
    curves = [r for r in json.loads((dense / 'curve_summary.json').read_text()) if r['method'] in METHODS]
    assert len(curves) == 20 * len(METHODS) and all(r['operator_feasible'] for r in curves)
    base = next(r for r in json.loads((STUDY / 'summary.json').read_text())
                if r['method'] == 'baseline' and abs(r['pv_share'] - .0362836702330571) < 1e-10)
    markers = [r for r in curves if r['battery_ownership'] in SHARES]
    with TemporaryDirectory() as tmp:
        plot_cost_detail([base, *markers], Path(tmp), COLORS, LABELS, (8.3, 3.5),
                         curve_rows=curves, methods=METHODS)
        shutil.copyfile(Path(tmp) / 'cost_vs_recovery.pdf', output / '06_cost_recovery.pdf')


def tariff_curve(output):
    design = json.loads((STUDY / 'design.json').read_text())
    matching = json.loads((STUDY / 'matching_checks.json').read_text())
    rates = np.array(matching['tou_rates_brl_kwh'])
    edges = np.r_[design['tou_window_starts_hours'], 24]
    levels = rates[[0, 1, 0, 1, 2, 1, 0]]
    fig, ax = plt.subplots(figsize=(7, 2.45), layout='constrained')
    ax.stairs(levels, edges, baseline=None, color='#946600', linewidth=2.2)
    ax.set(xlim=(0, 24), ylim=(.83, 2.04), yticks=rates,
           yticklabels=[f'{rate:.3f}' for rate in rates], ylabel='Price (R$ / kWh)',
           xticks=[0, 4, 8, 12, 16, 20, 24], xlabel='Hour of day')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'calibration_tou_tariff.pdf')
    plt.close(fig)


def attachment_cost(output):
    growth = ROOT / 'results/simulations/new_pv_cemig_q2_restored_20261130'
    with (growth / 'analysis/policy_operating_costs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    styles = {0: ('#4d4d4d', '--'), 25: ('#999999', ':'), 50: ('#b88600', '--'),
              75: ('#D55E00', '-.'), 85: ('#0072B2', '-'), 90: ('#7B2CBF', '-'),
              100: ('#009E73', '-')}
    design = json.loads((growth / 'design.json').read_text())
    shares = np.array([design['reference_pv_share'], *design['new_pv_shares']])
    costs = {(r['method'], int(r['new_pv_battery_percent']), float(r['pv_share'])):
             float(r['common_cost']) for r in rows}
    assert len(rows) == len(costs) == 2 * len(styles) * len(shares)
    baseline = costs['mfg', 0, shares[0]]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.55), sharex=True, sharey=True,
                             layout='constrained')
    for ax, method in zip(axes, ('mfg', 'tou')):
        for rate, (color, style) in styles.items():
            values = np.array([costs[method, rate, p] for p in shares])
            assert values[0] == baseline and np.all(np.isfinite(values))
            ax.plot(100 * shares, 100 * (values / baseline - 1), marker='o', ms=3,
                    lw=1.5, ls=style, color=color, label=f'{rate}%')
        ax.axhline(0, color='.3', ls='--', lw=.9)
        ax.set(title=LABELS[method], xlabel='Households with PV (%)', xticks=100 * shares,
               xticklabels=['3.63', '5', '7.5', '10'])
        ax.grid(alpha=.16)
    axes[0].set_ylabel('Change in daily operating cost (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=7,
               frameon=False, title='Share of new PV installations including a battery',
               fontsize=8.5, title_fontsize=9)
    fig.savefig(output / '08_new_pv_cost.pdf')
    plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write regenerated figures to a separate directory.')
    args = parser.parse_args()
    output = args.output or OUT
    output.mkdir(exist_ok=True, parents=True)
    assert json.loads((STUDY / 'validation.json').read_text())['passed']
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    household(output)
    aggregate_profiles(output)
    cost_recovery(output)
    tariff_curve(args.output or PAPER / 'figures')
    attachment_cost(output)
