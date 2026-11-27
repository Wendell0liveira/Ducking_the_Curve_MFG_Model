"""Plot the prescribed ToU tariff and verify it against the saved optimizer input."""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.local/python/ons_bess_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    # Exact tariff in run_results_study.py, solve_households(), ToU branch.
    edges = np.array([0., 5 + 40 / 60, 7., 17., 18., 21., 22., 24.])
    rates = np.array([.45, .70, .45, .70, 1., .70, .45])
    source = ROOT / ('results/simulations/results_restructure_20261109/'
                     'growth/pv7.5pct/pvowner25pct/tou/trajectory.csv')
    saved = np.genfromtxt(source, delimiter=',', names=True)
    starts = saved['hour']
    ends = np.r_[starts[1:], 24.]
    overlap = np.maximum(0., np.minimum(ends[:, None], edges[None, 1:])
                         - np.maximum(starts[:, None], edges[None, :-1]))
    optimizer_signal = overlap @ rates / (ends - starts)
    error = float(np.max(np.abs(optimizer_signal - saved['signal'])))
    assert error < 1e-10, f'Tariff differs from the optimization signal: {error}'

    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(10.8, 4.6), layout='constrained')
    colors = {.45: '#edf3f7', .70: '#fff0cc', 1.: '#fbd9c6'}
    for start, end, rate in zip(edges[:-1], edges[1:], rates):
        ax.axvspan(start, end, color=colors[float(rate)], zorder=0)
    ax.stairs(rates, edges, baseline=None, color='#986400', linewidth=2.5)
    ax.set(xlim=(0, 24), ylim=(0, 1.12),
           xlabel='Time of day', ylabel='ToU price (R$/kWh)',
           title='ToU tariff used in the household optimization')
    ticks = [0, 5 + 40 / 60, 7, 12, 17, 18, 21, 22, 24]
    labels = ['00:00', '05:40', '07:00', '12:00', '17:00', '18:00',
              '21:00', '22:00', '24:00']
    ax.set_xticks(ticks, labels, fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
    ax.set_yticks([0, .45, .70, 1.], ['0.00', '0.45', '0.70', '1.00'])
    ax.grid(axis='y', color='#85909a', alpha=.25, linewidth=.7)
    legend = [Patch(facecolor=colors[r], edgecolor='#a8afb5', linewidth=.5,
                    label=f'{name}: R$ {r:.2f}/kWh')
              for r, name in [(.45, 'Off-peak'), (.70, 'Intermediate'), (1., 'Peak')]]
    fig.legend(handles=legend, loc='outside lower center', ncol=3,
               frameon=False, fontsize=10)

    output = ROOT / 'output/figures'
    output.mkdir(parents=True, exist_ok=True)
    pdf = ROOT / 'output/pdf/tou_tariff.pdf'
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'tou_tariff.png', dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    times = ['00:00', '05:40', '07:00', '17:00', '18:00', '21:00', '22:00', '24:00']
    with (output / 'tou_tariff.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['start', 'end', 'price_brl_per_kwh'])
        writer.writerows((a, b, f'{r:.2f}') for a, b, r in zip(times[:-1], times[1:], rates))
    print(json.dumps({'png': str(output / 'tou_tariff.png'), 'pdf': str(pdf),
                      'maximum_error_against_saved_optimizer_signal': error}, indent=2))


if __name__ == '__main__':
    main()
