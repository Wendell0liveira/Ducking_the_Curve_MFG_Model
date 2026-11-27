"""Publish validated figures and validation tables without rewriting results prose."""
from campaign import *
import re,hashlib
from pv_growth import GROWTH
MOUT=ROOT/'results/simulations'/MECHANISMS
PAPER=ROOT/'paper'

def read(path):return list(csv.DictReader(path.open()))

def main():
    validation=json.loads((OUT/'validation.json').read_text())
    assert validation['passed'] and validation['cases']==30
    assert validation['configuration_signature']==signature()
    assert validation['identical_case_discretizations'] and validation['bmp_uses_reporting_metric']
    derivative=json.loads((OUT/'final_derivative_checks.json').read_text());assert derivative['passed']
    assert derivative['solution_sha256']==hashlib.sha256((OUT/'pvowner75pct/vpp/solution.npz').read_bytes()).hexdigest()
    assert all(json.loads((OUT/f'pvowner{p}pct/vpp/fresh_precision_check.json').read_text())['passed'] for p in PENETRATIONS)
    probes=read(OUT/'vpp_perturbation_checks.csv');assert len(probes)==10 and all(r['passed']=='True' for r in probes)
    mech=json.loads((MOUT/'validation.json').read_text())
    assert max(r['aggregate_error'] for r in mech['reproduction_checks'])<1e-8
    assert max(r['local_rate_error'] for r in mech['reproduction_checks'])<1e-8
    growth=json.loads((GROWTH/'validation.json').read_text());assert growth['passed']
    assert growth['mfg_cases']==15 and growth['cases']==60 and growth['reporting_minutes']==5
    assert growth['published_pv_shares']==[.0362836702330571,.05,.1]
    methods=[('baseline','No battery'),('tou','ToU'),('mfg','MFG'),('vpp','VPP'),('bess','BESS'),('bmp','BMP')]
    lp=read(OUT/'same_demand_lp.csv');lf={r['method']:r for r in lp if int(r['penetration'])==100}
    table=[r'\begin{table}[!htbp]\centering\small',r'\begin{tabular}{lrrr}',r'\toprule',
        r'Case & Regional LP & Smooth dispatch & Difference (\%)\\',r'\midrule']
    for m,label in methods:
        row=lf[m];table.append(rf"{label} & {float(row['lp_cost']):.5f} & {float(row['smooth_physical_cost']):.5f} & {float(row['signed_cost_difference_pct']):+.5f}\\")
    table += [r'\bottomrule',r'\end{tabular}',r'\caption{Physical dispatch costs in R\$/household/day at 3.63\% PV adoption',
        r'and full battery ownership, holding each mechanism\textquotesingle s final demand fixed.',
        r'Thermal, hydro utilization and water costs exclude regularization,',
        r'battery wear and settlement bills. The national background is common.}',
        r'\label{tab:regularized-results}',r'\end{table}']
    (PAPER/'tables/regularization_lp_comparison.tex').write_text('\n'.join(table)+'\n')
    text=r'''\subsection{Convergence and Dispatch Validation}
\label{app:results-validation}

All reference-adoption MFG and BESS cases finish with actual, unrelaxed
price residuals below $10^{-6}$ R\$/kWh. Every VPP case passes a fresh-HJB
first-order gap below $10^{-8}$ R\$/household, using feasible complete-policy
corrections initialized at MFG. Two fresh-HJB signal perturbations find no
improvement above $10^{-7}$ R\$/household at each ownership level. These
checks support finite-grid stationarity, not global VPP optimality.
Power balance and storage accounting pass the $10^{-8}$ tolerance.

The richer regional LP is resolved at all 30 reference-adoption demands,
with the same availability, reserves, ramps and interchanges.
'''+rf'''The largest mean price discrepancy is {validation['maximum_price_mae_vs_lp']:.6f}
R\$/kWh; the largest pointwise discrepancy is
{validation['maximum_price_error_vs_lp']:.6f} R\$/kWh. The maximum absolute physical-cost
difference is {validation['maximum_absolute_cost_difference_pct']:.5f}\%.
'''+r'''Table~\ref{tab:regularized-results} reports full battery ownership.
The LP uses finite secants and the smooth problem uses the underlying
convex curves, so signed cost differences can be slightly negative.
These are same-demand comparisons, not independently solved LP equilibria;
they do not bound equilibrium control or bill errors.

\input{tables/regularization_lp_comparison}

'''+rf'''The PV-adoption study contains 15 MFG cases, including the five reused
reference cases. The maximum actual price residual is
${growth['maximum_mfg_residual']:.2e}$ R\$/kWh and the largest fresh-response gap is
${growth['maximum_mfg_gap']:.2e}$ R\$/household.
All cases retain the common time grids and pass storage, demand
aggregation, operator balance and stationarity checks. The maximum error
in preserving the initial population demand probabilities is
${growth['maximum_population_mass_error']:.2e}$.
'''
    # Render scientific notation as mathematics rather than literal e-notation.
    text=re.sub(r'\$([0-9.]+)e-0?(\d+)\$',r'$\1\\times10^{-\2}$',text)
    (PAPER/'sections/appendix_results_validation.tex').write_text(text)
    sources=[(OUT,'operator_penetration',['cost_vs_recovery','net_load_trajectories','price_trajectories']),
        (MOUT/'figures','mechanism_comparisons',['synchronization','private_incentives','nonowner_benefits']),
        (GROWTH/'figures','pv_growth',['recovery_and_ramps','net_demand'])]
    for origin,subdir,names in sources:
        dest=PAPER/'figures'/subdir;dest.mkdir(exist_ok=True)
        for name in names:shutil.copyfile(origin/(name+'.pdf'),dest/(name+'.pdf'))
    def flatten(path):
        return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    export=ROOT/'exports/overleaf';export.mkdir(exist_ok=True)
    (export/'main.tex').write_text('% Generated from canonical paper/main.tex.\n'+
        flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    shutil.copyfile(PAPER/'references.bib',export/'references.bib')
    files=list((PAPER/'sections').glob('*.tex'))+list((PAPER/'tables').glob('*.tex'))+list((PAPER/'figures').rglob('*.pdf'))+[export/'main.tex']
    (GROWTH/'paper_publication.json').write_text(json.dumps(dict(reference_experiment=str(OUT),
        growth_experiment=str(GROWTH),sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
    print('Published validated figures, appendix and flattened paper',flush=True)

if __name__=='__main__':main()
