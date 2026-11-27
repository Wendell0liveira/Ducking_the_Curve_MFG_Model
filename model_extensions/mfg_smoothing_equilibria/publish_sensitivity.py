"""Publish certified MFG sensitivity without mixing uncertified VPP benchmarks."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101'
PAPER=ROOT/'paper'
v=json.loads((OUT/'validation.json').read_text());assert v['all_converged'] and v['one_twohundredth']['all_pass_screen']
assert json.loads((OUT/'precision_revalidation.json').read_text())['passed']
rows=list(csv.DictReader((OUT/'distance_to_lp.csv').open()))
fields=['price_mae','population_bill_error_pct','max_type_bill_error_pct','max_type_mean_power_rms_pct_limit']
for pct in [10,25,50,75,100]:
    a=next(r for r in rows if int(r['penetration'])==pct and r['case']=='one_hundredth')
    b=next(r for r in rows if int(r['penetration'])==pct and r['case']=='one_twohundredth')
    assert all(float(b[k])<float(a[k]) for k in fields)
tab=[r'\begin{table}[!htbp]\centering\small',r'\begin{tabular}{lrrrr}',r'\toprule',
     r'Smoothing factor & Price MAE & Population bill & Type bill & Control RMS\\',r'\midrule']
for c,label in [('current','1 (main comparisons)'),('one_fiftieth','$1/50$'),('one_hundredth','$1/100$'),('one_twohundredth','$1/200$')]:
    rr=[r for r in rows if r['case']==c];values=[max(float(r[k]) for r in rr) for k in fields]
    tab.append(label+' & '+f'{values[0]:.6f} & {values[1]:.3f} & {values[2]:.3f} & {values[3]:.3f}'+r'\\')
tab += [r'\bottomrule',r'\end{tabular}',
    r'\caption{Largest MFG discrepancies from the original-LP equilibrium across',
    r'all five ownership levels. Every regularization coefficient is multiplied',
    r'by the stated factor. Price MAE is the daily mean absolute error in',
    r'R\$/kWh. Bill columns are percentages; the type denominator is the larger',
    r'of R\$1/day and the absolute LP bill. Control RMS compares each type\textquotesingle s',
    r'expected power curve and is expressed as a percentage of its power limit.',
    r'All comparisons re-equilibrate households and dispatch at the same ownership level.}',
    r'\label{tab:mfg-smoothing-sensitivity}',r'\end{table}']
(PAPER/'tables/mfg_smoothing_sensitivity.tex').write_text('\n'.join(tab)+'\n',encoding='utf-8')
path=PAPER/'sections/07_penetration_results.tex';text=path.read_text(encoding='utf-8')
addition=r'''

\paragraph{MFG sensitivity to smoothing.}
Table~\ref{tab:mfg-smoothing-sensitivity} compares coupled MFG equilibria
with independently certified equilibria of the original LP, holding the
physical calibration, household costs and numerical grids fixed.
Both $1/100$ and $1/200$ smoothing converge at all five ownership levels.
At $1/200$, the largest mean price discrepancy is 0.000842 R\$/kWh,
the population bill discrepancy is at most 0.094\%, and the largest
type control RMS discrepancy is 0.169\% of its power limit.
The main cross-mechanism figures retain their common original setting:
the additional $1/200$ VPP run at 25\% ownership has not met its
first-order stopping tolerance. Thus these checks establish MFG
robustness at small smoothing, not robustness of all coordinated results.
\input{tables/mfg_smoothing_sensitivity}
'''
if r'\paragraph{MFG sensitivity to smoothing.}' not in text:path.write_text(text.rstrip()+addition,encoding='utf-8')
path=PAPER/'sections/06_calibration.tex';text=path.read_text(encoding='utf-8')
text=text.replace('The selected entropy width is $\\mu_j=0.125$ R\\$/kWh for all resources,',
    'The main cross-mechanism comparisons use $\\mu_j=0.125$ R\\$/kWh for all resources,')
text=text.replace('Smaller tested widths produced oscillatory coordinator iterations. At the\nreference demand in the archived 144-interval test, the selected width increases physical dispatch cost by',
    'Smaller widths previously caused coordinator convergence difficulties;\nthe new coupled MFG sensitivity checks are reported in\nTable~\\ref{tab:mfg-smoothing-sensitivity}. At the reference demand in the\narchived 144-interval test, the main setting increases physical dispatch cost by')
path.write_text(text,encoding='utf-8')
path=PAPER/'sections/appendix_simulation_design.tex';text=path.read_text(encoding='utf-8')
addition=r'''

The separate smoothing sweep retains this calibration and grid, multiplying
all regularization coefficients by $1/5$, $1/50$, $1/100$ and $1/200$.
Smooth MFG runs use continuation and satisfy the actual price residual
$10^{-6}$ R\$/kWh, with fresh household best-response checks. Original-LP
equilibria use the exact proximal price map and an independent supporting-price
certificate with gap below $10^{-8}$ R\$/household; their household optimality
gaps are checked separately. The complete five-level MFG comparison,
including prices, type controls, bills and iteration histories, is stored
with the smoothing experiment. These are finite-grid certificates, not
a convergence theorem as smoothing or mesh size tends to zero.
'''
if 'The separate smoothing sweep retains' not in text:path.write_text(text.rstrip()+addition,encoding='utf-8')
history=list(csv.DictReader((ROOT/'results/simulations/operator_penetration_smoothing200_20261101/pvowner25pct/vpp_solver/history.csv').open()))
last=history[-1]
decision=dict(mfg_sweep_complete=True,mfg_preferred_factor=1/200,paper_updated='Certified MFG sensitivity paragraph and table; calibration and simulation-design clarification',
    shared_parameter_changed=False,reason='Incomplete VPP stationarity certification prevents replacing the common cross-mechanism results',
    vpp25_last_iteration=int(last['iteration']),vpp25_last_gap=float(last['gap']),vpp_target=1e-8,
    historical_paper_backup='archives/before_smoothing_tightening_20261101/paper',
    unchanged_theory={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [PAPER/'sections/04_theoretical_guarantees.tex',PAPER/'sections/appendix_theory.tex']})
for rel,h in decision['unchanged_theory'].items():
    assert hashlib.sha256((ROOT/'archives/before_smoothing_tightening_20261101'/rel).read_bytes()).hexdigest()==h
(OUT/'publication_decision.json').write_text(json.dumps(decision,indent=2))
print(json.dumps(decision,indent=2))
