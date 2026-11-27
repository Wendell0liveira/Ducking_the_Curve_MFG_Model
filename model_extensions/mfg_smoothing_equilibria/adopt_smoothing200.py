"""Publish the common 1/200 sweep only after every numerical gate passes."""
from pathlib import Path
import csv,json,hashlib,re,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/simulations/operator_penetration_smoothing200_20261101'
MECH=ROOT/'results/simulations/mechanism_comparisons_smoothing200_20261102'
TIGHT=ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101'
PAPER=ROOT/'paper';BACKUP=ROOT/'archives/before_smoothing200_adoption_20261102'
def rows(path):return list(csv.DictReader(Path(path).open()))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def texnumber(x):
    if abs(x)>=.001 or x==0:return f'{x:.4g}'
    mantissa,exponent=f'{x:.3e}'.split('e')
    return rf'${mantissa}\times10^{{{int(exponent)}}}$'
def main():
    validation=json.loads((OUT/'validation.json').read_text());assert validation['passed']
    mv=json.loads((MECH/'validation.json').read_text());assert mv['maximum_mfg_regret']<1e-8
    checks=[rows(OUT/f'pvowner{p}pct/vpp_final_check.csv')[0] for p in [10,25,50,75,100]]
    assert all(-1e-9<=float(r['gap']) and float(r['gap_upper'])<=1e-8 and float(r['minimum_probe_change'])>=-1e-7 for r in checks)
    theory=['sections/04_theoretical_guarantees.tex','sections/appendix_theory.tex']
    for rel in theory:assert sha(PAPER/rel)==sha(BACKUP/'paper'/rel)
    subprocess.run([sys.executable,str(ROOT/'scripts/sync_penetration_paper.py'),str(OUT)],check=True)
    shutil.copy2(OUT/'inputs/regularization.csv',ROOT/'data/processed/operator/regularization.csv')
    calibration=PAPER/'sections/06_calibration.tex';s=calibration.read_text()
    begin=s.index(r'\paragraph{Regularization parameters.}')
    s=s[:begin]+r'''\paragraph{Regularization parameters.}
All main comparisons use $\mu_j=0.000625$ R\$/kWh for each resource,
with a log-barrier floor $\nu=5\times10^{-9}$ R\$/kWh, water transition width
$\delta=10^{-5}$ kWh per household and reservoir weight $\rho=5\times10^{-11}$ R\$/household.
Physical calibration and the price multiplier remain unchanged. Parameters
are stored in one shared file and frozen with each run.

These coefficients are $1/200$ of the former regularization setting.
The coupled MFG sensitivity checks are reported in
Table~\ref{tab:mfg-smoothing-sensitivity}; all mechanisms use the same
tightened setting in the main comparisons. The current 1,000-interval
same-demand LP comparisons are reported in Table~\ref{tab:regularized-results}.
'''
    calibration.write_text(s)
    results=PAPER/'sections/07_penetration_results.tex';s=results.read_text()
    s+=r'''
\paragraph{MFG sensitivity to smoothing.}
Table~\ref{tab:mfg-smoothing-sensitivity} compares coupled MFG equilibria
with independently certified equilibria of the original LP, holding the
physical calibration, household costs and numerical grids fixed.
Both $1/100$ and $1/200$ smoothing converge at all five ownership levels.
At the adopted $1/200$ setting, the largest mean price discrepancy is
0.000842 R\$/kWh, the population bill discrepancy is at most 0.094\%,
and the largest type control RMS discrepancy is 0.169\% of its power limit.
All main cross-mechanism comparisons use this same setting; VPP meets
its first-order stopping tolerance at every ownership level.
\input{tables/mfg_smoothing_sensitivity}
'''
    results.write_text(s)
    table=PAPER/'tables/mfg_smoothing_sensitivity.tex';s=table.read_text().replace('1 (main comparisons)','1 (former setting)').replace('$1/200$ &','$1/200$ (adopted) &')
    table.write_text(s)
    design=PAPER/'sections/appendix_simulation_design.tex';s=design.read_text()
    s=s.replace('The separate smoothing sweep retains this calibration and grid, multiplying\nall regularization coefficients by $1/5$, $1/50$, $1/100$ and $1/200$.',
        'The separate smoothing sweep retains this calibration and grid, comparing\nthe former coefficients with factors $1/5$, $1/50$, $1/100$ and $1/200$.\nThe final factor is used by every mechanism in the main comparisons.')
    design.write_text(s)
    num=PAPER/'sections/05_numerical_methods.tex';s=num.read_text()
    s=s.replace('are reoptimized to decrease $F+B(Q)$. Mixtures refer to complete policies,',
        'are reoptimized to decrease $F+B(Q)$, using warm-started dispatch solves\nand feasible active-set Newton corrections of the mixture weights.\nMixtures refer to complete policies,')
    refinement=OUT/'pvowner50pct/vpp_newton_tracking/summary.json'
    mixed_refinement=OUT/'pvowner50pct/vpp_refinement_master/summary.json'
    mixed=mixed_refinement.exists()
    if mixed:refinement=mixed_refinement
    if refinement.exists():
        nr=json.loads(refinement.read_text());assert nr['converged'] and nr['gap_upper']<=1e-8
        detail=(
            'For the 50\\% case, a household dual solve first recovers a policy near\n'
            'the mixture demand; a Newton refinement of $\\Lambda[Q^r]-r=0$ then\n'
            'uses Bellman/forward directional derivatives and an objective-decreasing\n'
            'line search. ')
        if mixed:detail+='These candidates undergo further complete-policy weight\ncorrection, including fresh responses to their weighted mean signal.\n'
        detail+='The same fresh-HJB gap certifies the final policy.\n'
        s=s.replace('VPP stops at $g\\le10^{-8}$',detail+'VPP stops at $g\\le10^{-8}$')
        pr=results.read_text()
        pr=re.sub(r'The VPP cases require (\d+)--(\d+) iterations\.',
            lambda m:f'The VPP policy-correction histories contain {m[1]}--{m[2]} checkpoints;\n'
                'the 50\\% case additionally uses Newton candidate generation.',pr)
        results.write_text(pr)
    num.write_text(s)
    # Replace the quantitative interpretation using the freshly checked data.
    sync={(int(r['penetration']),r['case']):r for r in rows(MECH/'synchronization.csv')}
    private=rows(MECH/'private_incentives.csv');benefits=rows(MECH/'nonowner_benefits.csv')
    accounting={(int(r['penetration']),r['case']):r for r in rows(MECH/'settlement_accounting.csv')}
    source=PAPER/'sections/07_mechanism_results.tex';s=source.read_text()
    t,m,f=[sync[100,c] for c in ['tou','mfg','frozen']]
    start=s.index('The largest absolute adjacent-interval load');end=s.index(r'\begin{figure}',start)
    s=s[:start]+rf'''The largest absolute adjacent-interval load
ramp is {float(t['maximum_absolute_ramp']):.3f} kW/household/hour for ToU, compared with {float(m['maximum_absolute_ramp']):.3f} for MFG
and {float(f['maximum_absolute_ramp']):.3f} for the frozen-price response, on the common 1.44-minute grid.
Peak aggregate charging power is {float(m['peak_positive_battery_power']):.3f} kW/household under MFG
and {float(f['peak_positive_battery_power']):.3f} under the frozen-price response.
Their peak net loads are {float(m['peak_load']):.3f} and {float(f['peak_load']):.3f} kW/household, respectively.

'''+s[end:]
    a=[next(r for r in private if int(r['penetration'])==25 and r['type']==typ) for typ in ['small_pv_battery','medium_pv_battery','large_pv_battery']]
    b=[r for r in private if int(r['penetration'])==100]
    start=s.index('The analogous MFG gaps');end=s.index('\nA separate comparison',start)
    s=s[:start]+rf'''The analogous MFG gaps are below $10^{{-8}}$ R\$/owner/day.
At 25\% ownership, the VPP gaps are {float(a[0]['vpp_regret']):.4g}, {float(a[1]['vpp_regret']):.4g} and {float(a[2]['vpp_regret']):.4g}
R\$/owner/day for small-, medium- and large-PV types. At 100\%, the gaps
range from {texnumber(min(float(r['vpp_regret']) for r in b))} to {texnumber(max(float(r['vpp_regret']) for r in b))}. The penalty coefficients follow the existing
penetration calibration.
'''+s[end:]
    start=s.index('A separate comparison');end=s.index(r'\begin{figure}',start)
    ao,av=accounting[25,'mfg'],accounting[25,'vpp']
    owner=float(av['owner_cost'])-float(ao['owner_cost']);nonowner=float(av['nonowner_cost'])-float(ao['nonowner_cost']);total=float(av['total'])-float(ao['total'])
    s=s[:start]+rf'''A separate comparison evaluates each mechanism at its own settlement
price. Figure~\ref{{fig:private-incentives}} reports the expected private-cost
change for each battery-owning type at both tested ownership levels.
At 25\%, the controlled groups' population-weighted cost change relative
to MFG is {owner:+.5f} R\$/household/day, while the change for households
without batteries is {nonowner:+.5f}. The portfolio objective changes by
{total:+.5f}. Positive changes indicate higher costs. These values make
the distributional tradeoff explicit; no compensation transfers are included.

'''+s[end:]
    start=s.index('PV owners without batteries benefit');end=s.index('\nThese are model settlement effects.',start)
    bp={(int(r['penetration']),r['case']):-float(r['bill_saving']) for r in benefits if r['type']=='no_solar'}
    pv=[float(r['bill_saving']) for r in benefits if r['type']!='no_solar']
    benefit_statement='PV owners without batteries benefit\nin every tested case in which that group remains present.' if min(pv)>0 else 'Bill effects for PV owners without batteries vary\nacross the tested mechanisms and ownership levels.'
    s=s[:start]+benefit_statement+rf''' For households
with neither PV nor batteries, the daily bill changes at 25\% ownership
are {bp[25,'mfg']:+.3f} R\$ under MFG and {bp[25,'vpp']:+.3f} R\$ under VPP;
at full ownership, the changes are {bp[100,'mfg']:+.3f} and {bp[100,'vpp']:+.3f} R\$, respectively.
Positive changes indicate higher bills. A benefit relative to MFG need
not mean a benefit relative to the no-storage baseline.
'''+s[end:]
    s=s.replace('Panels (c)--(d) use 100\\% ownership.',f"Panels (c)--(d) use {mv['private_illustration_penetration']}\\% ownership.")
    source.write_text(s)
    for name in mv['figure_names']:shutil.copy2(MECH/'figures'/(name+'.pdf'),PAPER/'figures/mechanism_comparisons'/(name+'.pdf'))
    for rel in theory:assert sha(PAPER/rel)==sha(BACKUP/'paper'/rel)
    decision=TIGHT/'publication_decision.json'
    if not (TIGHT/'publication_decision_before_adoption.json').exists():shutil.copy2(decision,TIGHT/'publication_decision_before_adoption.json')
    decision.write_text(json.dumps(dict(mfg_sweep_complete=True,mfg_preferred_factor=.005,shared_parameter_changed=True,
        paper_updated='All six mechanisms and mechanism comparisons now use common 1/200 smoothing',
        reason='All five VPP levels pass independent first-order-gap and perturbation checks',vpp_final_checks=checks,
        common_experiment=str(OUT),mechanism_experiment=str(MECH),unchanged_theory={rel:sha(PAPER/rel) for rel in theory}),indent=2))
    def flatten(path):
        return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    export=ROOT/'exports/overleaf/main.tex'
    export.write_text('% Generated from paper/main.tex.\n'+flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    (OUT/'adoption.json').write_text(json.dumps(dict(shared_configuration_sha256=sha(ROOT/'data/processed/operator/regularization.csv'),
        numerical_validation=validation,mechanism_validation=mv,vpp_final_checks=checks,
        unchanged_theory={rel:sha(PAPER/rel) for rel in theory}),indent=2))
    # The synchronization helper runs before the final calibration and mechanism edits.
    # Refresh its manifest so it describes the actual published sources.
    publication=OUT/'paper_publication.json';manifest=json.loads(publication.read_text())
    manifest['published_sha256']={rel:sha(ROOT/rel) for rel in manifest['published_sha256']}
    for file in (PAPER/'figures/mechanism_comparisons').glob('*.pdf'):
        manifest['published_sha256'][str(file.relative_to(ROOT))]=sha(file)
    manifest['overleaf_export_sha256']=sha(export)
    manifest['adoption_builder_sha256']=sha(Path(__file__))
    publication.write_text(json.dumps(manifest,indent=2))
    print('All publication gates passed; common 1/200 setting adopted.')
if __name__=='__main__':main()
