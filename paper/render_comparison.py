"""Render manuscript figures from the Cemig tariff and saved operating scenarios."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import sys

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / '.local/python/ons_bess_dependencies'))
sys.path.insert(0, str(ROOT / 'model_extensions/ons_operator_production'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from matplotlib.lines import Line2D
from reporting import average, terms
from paper_plot_style import ATTACHMENT_COLORS, OWNERSHIP_COLORS, PROFILE_COLORS, PROFILE_STYLE, style_profile
from settings import ENTROPY, PAPER_ENTROPY

STUDY = ROOT / 'results/simulations/paper_cemig_q2_restored_20261130'
OUT = PAPER / 'figures/results_study'
METHODS = ('tou', 'mfg', 'vpp', 'bess')
SHARES = (10, 25, 50, 75, 100)
LABELS = dict(tou='ToU', mfg='MFG', vpp='VPP', bess='BESS', baseline='No battery')
GROWTH = ROOT / 'results/simulations/new_pv_cemig_q2_restored_20261130'

def solar_profile():
    raw = np.genfromtxt(ROOT / 'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv',
                        delimiter=',', names=True)
    profile = raw['gbar_kw_per_kwp_hourly_mean']
    return np.maximum(0, PchipInterpolator(
        np.r_[raw['hour'], 24], np.r_[profile, profile[0]])(np.arange(1000) * .024))

@plt.rc_context(PROFILE_STYLE)
def aggregate_profiles(output):
    hours = np.arange(288) / 12
    for field, label, stem in [('Q', 'Net demand (kW / household)', '04_current_net_demand'),
                               ('price', 'Retail-equivalent price (R$ / kWh)', '05_current_prices')]:
        def series(method, share):
            file = 'trajectory.csv' if field == 'Q' else 'dispatch.csv'
            path = STUDY / 'reference' / f'pvowner{share}pct' / method / file
            if field == 'price' and (path.parent / 'infeasibility.json').exists():
                return np.full(len(hours), np.nan)
            data = np.genfromtxt(path, delimiter=',', names=True)
            return average(data[field], data['hour'])
        fig, grid = plt.subplots(2, 2, figsize=(8.3, 4.4), sharex=True, sharey=True,
                                 layout='constrained', gridspec_kw={'wspace': .12})
        axes = grid.ravel()
        baseline = series('baseline', 100)
        for ax, method in zip(axes, METHODS):
            style_profile(ax, zero=False)
            ax.plot(hours, baseline, '--', lw=1.35, color=PROFILE_COLORS['baseline'], label='No battery')
            for pct, color in zip(SHARES, OWNERSHIP_COLORS):
                ax.plot(hours, series(method, pct), lw=2.15 if pct==100 else 1.35, color=color, label=f'{pct}%')
            ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
            ax.set_title(LABELS[method],loc='left',weight='bold')
        fig.supylabel(label)
        for ax in grid[-1]:
            ax.set_xlabel('Hour of day')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', frameon=False,
                   ncol=6, title='PV owners with batteries', fontsize=8, title_fontsize=8)
        fig.savefig(output / (stem + '.pdf'))
        plt.close(fig)

def matched_household():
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
    solar = meta['power_capacity_kw'] * solar_profile()
    demand = sample('demand_paths.csv')[:-1]
    assert np.isclose(.024 * sum(demand), meta['daily_demand_kwh'])
    base = demand - solar
    policy = f"vpp_component_{meta['vpp_complete_policy_component']}"
    curves = {}
    for method, subfolder in [('tou', 'tou'), ('mfg', 'mfg'), ('vpp', policy)]:
        power = sample(f'{subfolder}/sample_power.csv')
        soc = np.r_[0, .024 * np.cumsum(power)]
        assert soc.min() >= -1e-8 and soc.max() <= meta['energy_capacity_kwh'] + 1e-8
        curves[method] = (base + power, power, soc)
    return base, curves


def household(output, *, slide=False, paths=None):
    base, curves = matched_household() if paths is None else paths
    use_solid = slide or paths is not None
    t = np.arange(1000) * .024
    measures = ('Grid exchange\n(kW)', 'Battery power\n(kW)', 'Stored energy\n(kWh)')
    styles = dict(tou=(0, (5, 2)), mfg='-', vpp=(0, (2, 1.6, .9, 1.6)))
    with plt.rc_context(PROFILE_STYLE):
        fig, grid = plt.subplots(3, 2, figsize=(12.5, 5.3) if slide else (7.6, 6.0),
                                width_ratios=(1.25, 1), sharex='col', layout='constrained')
        for row, (axes, measure) in enumerate(zip(grid, measures)):
            for col, ax in enumerate(axes):
                style_profile(ax, zero=row < 2)
                if row == 0 and col == 0:
                    ax.plot(t, base, ls='-' if use_solid else ':', lw=1.5,
                            color=PROFILE_COLORS['baseline'], label='No battery')
                for method in ('mfg', 'tou', 'vpp'):
                    hours = np.r_[t, 24] if row == 2 else t
                    ax.plot(hours, curves[method][row], color=PROFILE_COLORS[method],
                            ls='-' if use_solid else styles[method],
                            lw=2.35 if method == 'mfg' else 1.9,
                            label='Assigned VPP' if method == 'vpp' else LABELS[method])
                if col == 0:
                    ax.set(ylabel=measure, xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
                    ax.axvspan(17, 22, color='#eef4f3', zorder=0)
                else:
                    ax.set(xlim=(17, 22), xticks=[17, 18, 19, 20, 21, 22])
                    ax.axvline(18, color='#c8beb4' if use_solid else '#9b8a7a', lw=.9,
                               ls='-' if use_solid else ':', zorder=1)
                    hours = np.r_[t, 24] if row == 2 else t
                    evening = (hours >= 17) & (hours <= 22)
                    values = np.concatenate([curve[row][evening] for curve in curves.values()])
                    padding = .10 * np.ptp(values)
                    ax.set_ylim(values.min() - padding, values.max() + padding)
        grid[0, 0].set_title('Full day', loc='left', weight='bold')
        grid[0, 1].set_title('Evening detail', loc='left', weight='bold')
        for ax in grid[-1]:
            ax.set_xlabel('Hour of day')
        fig.legend(*grid[0, 0].get_legend_handles_labels(), loc='outside lower center',
                   frameon=False, ncol=4)
        fig.savefig(output / '02_matched_household.pdf')
        plt.close(fig)

def baseline_shape():
    path = STUDY / 'reference/pvowner100pct/baseline/trajectory.csv'
    data = np.genfromtxt(path, delimiter=',', names=True)
    net_load = average(data['Q'], data['hour'])
    # The S and D conventions coincide for the no-battery trajectory itself.
    return terms(net_load, net_load)['shape_stress']


def cost_shape_score(output, *, slide=False):
    dense = STUDY / 'cost_recovery_5pct'
    assert json.loads((dense / 'validation.json').read_text())['passed']
    curves = [r for r in json.loads((dense / 'curve_summary.json').read_text()) if r['method'] in METHODS]
    assert len(curves) == 20 * len(METHODS)
    base = next(r for r in json.loads((STUDY / 'summary.json').read_text())
                if r['method'] == 'baseline' and abs(r['pv_share'] - .0362836702330571) < 1e-10)
    baseline = baseline_shape()
    feasible = [r for r in curves if r['operator_feasible']]
    low = min(r['shape_stress'] for r in feasible)
    high = max(r['shape_stress'] for r in feasible)
    markers = dict(zip(SHARES, ('o', 's', '^', 'D', 'p')))
    with plt.rc_context({**PROFILE_STYLE, 'font.size': 11.5 if slide else 9.5}):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.15) if slide else (8.3, 3.5),
                                 width_ratios=(1, 1.25), sharex=True, layout='constrained')
        for ax, title in zip(axes, ('(a) Full score range', '(b) Detail near and below baseline')):
            style_profile(ax, zero=False)
            for method in METHODS:
                rows = sorted((r for r in curves if r['method'] == method),
                              key=lambda r: r['battery_ownership'])
                color = PROFILE_COLORS[method]
                ax.plot([r['common_cost'] for r in rows], [r['shape_stress'] for r in rows],
                        color=color, lw=2.05, label=LABELS[method])
                for row in rows:
                    marker = markers.get(row['battery_ownership'])
                    if marker and row['operator_feasible']:
                        ax.scatter(row['common_cost'], row['shape_stress'], c=color, marker=marker,
                                   s=40, edgecolor='white', linewidth=.7, zorder=3)
            ax.axhline(baseline, c=PROFILE_COLORS['baseline'], ls='--', lw=1.15, zorder=1)
            ax.scatter(base['common_cost'], baseline, c=PROFILE_COLORS['baseline'], marker='*',
                       s=100, label='No battery', zorder=4)
            ax.set_title(title, loc='left', weight='bold')
            ax.set_xlabel('Operating cost (R$ per household per day)')
            ax.set_xticks([3.20, 3.21, 3.22, 3.23])
            ax.ticklabel_format(useOffset=False, axis='x')
        axes[0].set(ylim=(low-.025, high+.05), ylabel='Duck-curve shape score $S$')
        axes[1].set_ylim(low-.025, baseline+.055)
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Line2D([], [], color='#173e49', marker='p', ls='none'))
        fig.legend(handles, [*labels, '100% ownership'], loc='outside lower center',
                   ncol=6, frameon=False)
        fig.savefig(output / ('costs.pdf' if slide else '06_cost_recovery.pdf'))
        plt.close(fig)


def attachment_shape_score(output, *, slide=False):
    with (GROWTH / 'summary.csv').open() as stream:
        scores = {(r['method'], float(r['attachment_percent']), float(r['pv_share'])):
                  float(r['score']) for r in csv.DictReader(stream)}
    design = json.loads((GROWTH / 'design.json').read_text())
    future = design['new_pv_shares']
    shares = np.asarray([design['reference_pv_share'], *future])
    rates = design['policy_rates_percent']
    baseline = baseline_shape()
    plotted = {(method, rate): [baseline, *(scores[method, rate, p] for p in future)]
               for method in ('mfg', 'tou') for rate in rates}
    lower = min(map(min, plotted.values()))
    upper = max(map(max, plotted.values()))
    with plt.rc_context({**PROFILE_STYLE, 'font.size': 11.5 if slide else 9.5}):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2) if slide else (8.2, 3.6),
                                 sharex=True, sharey=True, layout='constrained')
        for ax, method in zip(axes, ('mfg', 'tou')):
            style_profile(ax, zero=False)
            ax.axhspan(0, baseline, color='#eaf3ee', zorder=0)
            ax.axhline(baseline, c='#788185', ls='--', lw=1.1, zorder=1)
            for rate, color in zip(rates, ATTACHMENT_COLORS):
                values = plotted[method, rate]
                ax.plot(100 * shares, values, color=color, marker='o', ms=4.2,
                        lw=2.2 if rate == 100 else 1.55, ls='--' if rate == 0 else '-', label=f'{rate}%')
            ax.set(xticks=100 * shares, xticklabels=['3.63', '5', '7.5', '10'],
                   ylim=(lower-.04, upper+.05))
            ax.set_title(LABELS[method], loc='left', weight='bold')
            ax.set_xlabel('Households with rooftop PV (%)')
        axes[0].set_ylabel('Duck-curve shape score $D$')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=7,
                   frameon=False, title='New PV systems with batteries')
        fig.savefig(output / ('attachment.pdf' if slide else '07_new_pv_attachment.pdf'))
        plt.close(fig)


@plt.rc_context(PROFILE_STYLE)
def tariff_curve(output):
    design = json.loads((STUDY / 'design.json').read_text())
    matching = json.loads((STUDY / 'matching_checks.json').read_text())
    rates = np.array(matching['tou_rates_brl_kwh'])
    edges = np.r_[design['tou_window_starts_hours'], 24]
    levels = rates[[0, 1, 0, 1, 2, 1, 0]]
    fig, ax = plt.subplots(figsize=(7, 2.45), layout='constrained')
    ax.stairs(levels, edges, baseline=None, color=PROFILE_COLORS['tou'], linewidth=2.2)
    ax.set(xlim=(0, 24), ylim=(.83, 2.04), yticks=rates,
           yticklabels=[f'{rate:.3f}' for rate in rates], ylabel='Price (R$ / kWh)',
           xticks=[0, 4, 8, 12, 16, 20, 24], xlabel='Hour of day')
    style_profile(ax, zero=False)
    fig.savefig(output / 'calibration_tou_tariff.pdf')
    plt.close(fig)


@plt.rc_context(PROFILE_STYLE)
def attachment_cost(output):
    growth = GROWTH
    with (growth / 'analysis/policy_operating_costs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    design = json.loads((growth / 'design.json').read_text())
    rates = design['policy_rates_percent']
    shares = np.array([design['reference_pv_share'], *design['new_pv_shares']])
    costs = {(r['method'], int(r['new_pv_battery_percent']), float(r['pv_share'])):
             float(r['common_cost']) if r['common_cost'] else np.nan for r in rows}
    assert len(rows) == len(costs) == 2 * len(rates) * len(shares)
    baseline = costs['mfg', 0, shares[0]]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.55), sharex=True, sharey=True,
                             layout='constrained')
    for ax, method in zip(axes, ('mfg', 'tou')):
        style_profile(ax, zero=False)
        for rate, color in zip(rates,ATTACHMENT_COLORS):
            values = np.array([costs[method, rate, p] for p in shares])
            assert values[0] == baseline
            ax.plot(100 * shares, 100 * (values / baseline - 1), marker='o', ms=3,
                    lw=2.2 if rate==100 else 1.55, ls='--' if rate==0 else '-', color=color, label=f'{rate}%')
        ax.axhline(0, color=PROFILE_COLORS['baseline'], ls='--', lw=.9)
        ax.set(xlabel='Households with PV (%)', xticks=100 * shares,
               xticklabels=['3.63', '5', '7.5', '10'])
        ax.set_title(LABELS[method],loc='left',weight='bold')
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
    ten_type_paper = False
    suffix = f"_entropy{PAPER_ENTROPY:g}".replace(".", "")
    candidates=((f'_common{suffix}','common',PAPER_ENTROPY),
                ('_common','common',ENTROPY),('','size-dependent',ENTROPY))
    for suffix, model, entropy in candidates:
        candidate = ROOT / f'results/simulations/paper_cemig_ten_types{suffix}'
        build = candidate / 'publication/build.json'
        if build.exists() and json.loads(build.read_text()).get('activated', False):
            STUDY = candidate
            GROWTH = ROOT / f'results/simulations/new_pv_cemig_ten_types{suffix}'
            os.environ['MFG_TEN_TYPE_EXCHANGE'] = model
            os.environ['MFG_TEN_TYPE_ENTROPY'] = str(entropy)
            ten_type_paper = True
            break
    assert json.loads((STUDY / 'validation.json').read_text())['passed']
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    if ten_type_paper:
        from publish_ten_type_paper import household_figures
        household_figures(synchronization=False, output=output)
    else:
        household(output)
    aggregate_profiles(output)
    cost_shape_score(output)
    attachment_shape_score(output)
    tariff_curve(args.output or PAPER / 'figures')
    attachment_cost(output)
