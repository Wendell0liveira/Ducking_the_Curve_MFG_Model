"""Publish the three-question results structure from validated saved cases."""
from analyze_adoption_comparison import *
import re,shutil,zipfile
PAPER=ROOT/'paper'

def main():
    if (ROOT/'results/simulations/paper_q2_70pct_20261115/validation.json').exists():
        from publish_paper_weight70 import main as publish_active
        publish_active();return
    if (ROOT/'results/simulations/paper_q2_10pct_20261110/validation.json').exists():
        from publish_paper_weight10 import main as publish_active
        publish_active();return
    validation=json.loads((STUDY/'validation.json').read_text())
    assert validation['passed'] and validation['total_cases']==90
    rows=json.loads((STUDY/'summary.json').read_text())
    def value(solar,method,pct=100):return next(r for r in rows if r['pv_share']==solar and r['method']==method and r['battery_ownership']==pct)
    for name in ['operation_comparison','cost_vs_recovery','adoption_comparison']:
        dest=PAPER/'figures/three_results';dest.mkdir(exist_ok=True)
        shutil.copyfile(FIGS/(name+'.pdf'),dest/(name+'.pdf'))
    (PAPER/'sections/07_results.tex').write_text(r'''\clearpage
\section{Results}
\label{sec:results}

We first illustrate how the operating incentives change battery use, then
compare cost and duck-curve recovery at current PV adoption, and finally
increase PV and battery adoption. Energy and power capacities are matched
across methods at each adoption level. All cases retain the same operator
settings, 1,000 control intervals and fixed five-minute reporting averages.
Appendix~\ref{sec:simulation-design} gives the scenario design;
Appendix~\ref{sec:supporting-results} contains supporting comparisons.
\input{sections/07_operation_results}
\input{sections/07_penetration_results}
\input{sections/07_pv_growth_results}
''')
    (PAPER/'sections/07_operation_results.tex').write_text(r'''\subsection{Operation Under Different Incentives}
\label{subsec:operation-comparison}

Figure~\ref{fig:operation-comparison} fixes PV adoption at 3.63\% of households
and battery ownership at 50\% of PV owners. ToU responds to fixed tariff
transitions; MFG households respond to the endogenous settlement price;
VPP coordinates household policies to minimize aggregate private cost;
and BESS minimizes common operating cost. Their controls produce different
net-demand profiles despite matched storage capacity. ToU switches abruptly
at tariff boundaries, while MFG and VPP spread evening discharge over a
broader interval. Full ownership sweeps
and the synchronization diagnostic are in
Appendix~\ref{sec:supporting-results}.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{three_results/operation_comparison.pdf}
\caption{Operation at current PV adoption and 50\% battery ownership among
PV owners. Panel (a) gives aggregate battery power, positive for charging
and negative for discharging. Panel (b) adds that power to the common
no-battery demand (dashed). Both panels use five-minute population averages,
in kW per population household.}
\label{fig:operation-comparison}
\end{figure}
''')
    (PAPER/'sections/07_penetration_results.tex').write_text(r'''\clearpage
\subsection{Decentralized Pricing at Current PV Adoption}
\label{subsec:cost-recovery}

At 3.63\% PV adoption, Figure~\ref{fig:penetration-cost-recovery} varies
battery ownership from 10\% to 100\% of PV owners. Common cost includes
thermal generation, hydro utilization, water opportunity cost and battery
wear; it excludes settlement payments, household exchange penalties,
dispatch regularization and battery investment. Recovery is zero without
batteries and 100\% at the full-ownership BMP shape benchmark. Negative
values mean worse combined flatness and five-minute ramps than without
batteries. Appendix~\ref{subsec:shape-reporting} defines the score.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{three_results/cost_vs_recovery.pdf}
\caption{Common operating cost versus duck-curve recovery at current PV
adoption. Colors identify methods and markers identify battery ownership
among PV owners. Lower cost and higher recovery are preferable. BESS
minimizes common cost, VPP minimizes aggregate private cost, and BMP
targets demand shape; capacities are matched at each ownership share.}
\label{fig:penetration-cost-recovery}
\end{figure}

At full ownership, MFG achieves 69.8\% recovery at
3.1977 R\$/household/day. It captures 90.7\% of the common-cost reduction
achieved by BESS, with cost approximately 0.10\% above that benchmark
(3.1944), whose recovery is 65.9\%. VPP achieves 84.3\% recovery at 3.1975.
BESS has lower cost than MFG and VPP at every tested ownership share,
but lower cost does not ensure greater recovery. ToU reduces common cost
by 0.84\% at full ownership while recovery falls to $-139.0\%$.

At full ownership, under the modeled settlement rules, decentralized MFG
pricing approaches the central common-cost benchmark while achieving substantial
shape recovery. Its controls are individual best responses; VPP assignments
leave positive private deviation gains
(Appendix~\ref{subsec:private-incentives}).
''')
    mfg=[value(s,'mfg') for s in [.05,.1]]
    vpp=[value(s,'vpp') for s in [.05,.1]]
    bess=[value(s,'bess') for s in [.05,.1]]
    captured=[100*(value(s,'baseline')['common_cost']-m['common_cost'])/(value(s,'baseline')['common_cost']-b['common_cost']) for s,m,b in zip([.05,.1],mfg,bess)]
    if all(v['recovery_percent']>m['recovery_percent'] for v,m in zip(vpp,mfg)):
        vpp_relation='At full ownership, VPP gives greater recovery than MFG in both scenarios.'
    elif all(v['recovery_percent']<m['recovery_percent'] for v,m in zip(vpp,mfg)):
        vpp_relation='At full ownership, MFG gives greater recovery than VPP in both scenarios.'
    else:vpp_relation='The recovery ordering of MFG and VPP at full ownership differs between the two PV shares.'
    cost_relation=("VPP has higher common cost than MFG at full ownership in both scenarios;\n"
        "its objective is aggregate private cost.\n" if all(v['common_cost']>m['common_cost'] for v,m in zip(vpp,mfg)) else '')
    summary=(f"At full battery ownership, MFG recovery is {mfg[0]['recovery_percent']:.1f}\\% and\n"
        f"{mfg[1]['recovery_percent']:.1f}\\% at 5\\% and 10\\% PV adoption. It captures\n"
        f"{captured[0]:.1f}\\% and {captured[1]:.1f}\\% of the corresponding BESS common-cost reduction.\n"
        +vpp_relation+'\n'+cost_relation+'BESS costs remain below MFG and VPP across the ownership sweeps;\nToU recovery becomes negative at high ownership in both scenarios.\n')
    (PAPER/'sections/07_pv_growth_results.tex').write_text(r'''\clearpage
\subsection{PV and Battery Adoption Scenarios}
\label{subsec:pv-growth-results}

Motivated by Australia's Cheaper Home Batteries Program
\citep{australia2025homebatteries}, we increase PV adoption to 5\% and 10\%
of households and vary battery ownership among PV owners. Per-owner
storage sizing, the population demand law and operator conditions retain
the reference settings. Household preference coefficients retain their
reference-adoption values at each battery ownership fraction. More PV owners
therefore also mean more storage at a fixed battery ownership fraction.
These scenarios prescribe adoption; they do not estimate subsidy expenditure
or the adoption response to a subsidy.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{three_results/adoption_comparison.pdf}
\caption{PV and battery adoption scenarios. Columns fix PV adoption;
horizontal axes vary battery ownership among PV owners. Top: common-cost
savings against each scenario's no-battery baseline. Bottom: recovery
against its full-ownership BMP, with ToU's full range in the insets.
Operator settings and five-minute reporting are common; investment and
subsidy costs are excluded.}
\label{fig:adoption-comparison}
\end{figure}

'''+summary+r'''
The same operating and reporting definitions apply at all PV shares.
Recovery is normalized separately within each scenario; absolute ramps
and net-demand trajectories are provided in
Appendix~\ref{subsec:adoption-diagnostics}. These are conditional outcomes
for the calibrated day's generation fleet and operating constraints.
''')

    # Preserve the detailed figures and their methodological captions in an appendix.
    with zipfile.ZipFile(STUDY/'before_paper.zip') as archive:
        old_penetration=archive.read('paper/sections/07_penetration_results.tex').decode().replace('\r\n','\n')
        old_growth=archive.read('paper/sections/07_pv_growth_results.tex').decode().replace('\r\n','\n')
        mechanism=r'\input{sections/07_mechanism_results}'
    figure_blocks=lambda text:re.findall(r'\\begin\{figure\}.*?\\end\{figure\}',text,flags=re.S)
    trajectories='\n\n'.join(block for block in figure_blocks(old_penetration) if 'net_load_trajectories' in block or 'price_trajectories' in block)
    growth_figs='\n\n'.join(figure_blocks(old_growth))
    appendix=r'''\clearpage
\section{Supporting Simulation Results}
\label{sec:supporting-results}

Unless a higher PV share is stated, these diagnostics use the calibrated
3.63\% PV adoption share.

\subsection{Common Cost and Shape Reporting}
\label{subsec:shape-reporting}

Common cost includes the fixed national background in every case; unavailable
costs of unmatched fixed thermal output are omitted. For no-battery demand
$A$, its daily mean $\bar A$ and $\Delta t=1/12$ hour, define
\[
 S(Q)=\Delta t\sum_n(Q_n-\bar A)^2+
       \frac{2}{\Delta t}\sum_n(Q_n-Q_{n-1})^2,\qquad
 \mathcal R(Q)=100\frac{S(A)-S(Q)}{S(A)-S(Q^{\rm BMP}_{100\%})}.
\]
The first predecessor is $A_0$. Every method uses exact five-minute
net-demand averages, including BMP's shape objective. Recovery measures
improvement in this score, not a percentage reduction in peak demand.

\input{tables/bess_common_cost_comparison}

\clearpage
\subsection{Demand and Settlement-Price Trajectories}
\label{subsec:net-demand-prices}

The following figures retain all reference-adoption ownership levels.
The BESS schedule minimizes common cost; its operator prices are evaluated
at the resulting demand. VPP's optimization signal differs from settlement
prices because it accounts for their response to collective demand.

'''+trajectories+'\n\n'+mechanism+r'''

\clearpage
\subsection{MFG Adoption Diagnostics}
\label{subsec:adoption-diagnostics}

These diagnostics complement Figure~\ref{fig:adoption-comparison}. The
largest absolute adjacent five-minute ramp at 50\% battery ownership is
0.173, 0.172 and 0.166 kW/household/hour under MFG at 3.63\%, 5\% and 10\%
PV adoption. The corresponding ToU ramps are 0.334, 0.481 and 1.016.
Absolute ramps remain comparable when recovery denominators differ.

'''+growth_figs+'\n\n\\input{tables/adoption_comparison_full_ownership}\n'
    (PAPER/'sections/appendix_additional_results.tex').write_text(appendix)
    table=[r'\begin{table}[H]\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',r'PV adoption & Method & Common cost & Saving (\%) & Recovery (\%)\\',r'\midrule']
    for solar in SOLARS:
        for method in ['tou','mfg','vpp','bess']:
            r=value(solar,method)
            table.append(f"{100*solar:.2f}\\% & {LAB[method]} & {r['common_cost']:.4f} & {r['cost_saving_percent']:.2f} & {r['recovery_percent']:.1f}"+r'\\')
        if solar!=SOLARS[-1]:table.append(r'\addlinespace')
    table.extend([r'\bottomrule',r'\end{tabular}',r'\caption{Full battery ownership among PV owners at each PV adoption share.',r'Common cost is in R\$/population household/day; saving is relative to each',r'PV share\textquotesingle s own no-battery baseline. Recovery uses that',r'share\textquotesingle s full-ownership BMP normalization.}',r'\label{tab:adoption-full-ownership}',r'\end{table}'])
    (PAPER/'tables/adoption_comparison_full_ownership.tex').write_text('\n'.join(table)+'\n')
    path=PAPER/'main.tex';text=path.read_text()
    if r'\input{sections/appendix_additional_results}' not in text:text=text.replace(r'\input{sections/appendix}',r'\input{sections/appendix}'+'\n'+r'\input{sections/appendix_additional_results}')
    path.write_text(text)
    path=PAPER/'sections/appendix_simulation_design.tex';text=path.read_text()
    text=text.replace('adoption share, MFG, ToU and BMP are recomputed at the five battery','adoption share, MFG, ToU, VPP, BESS and BMP are computed at the five battery')
    marker='Recovery is normalized separately at each PV share $s$:'
    extra=r'''The VPP and common-cost BESS adoption cases are computed with
\path{model_extensions/ons_operator_production/run_adoption_comparison.py}.
The VPP worker uses each scenario's conditional initial laws and retains
the reference preference scale. Its bounded complete-policy correction starts
from feasible saved household policies and checks a fresh-HJB first-order
gap below $10^{-8}$ R\$/household. Two repriced signal perturbations must
not improve its aggregate-private-cost objective by more than $10^{-7}$.
Feasible neighboring-adoption policies may initialize another solve after
reevaluation with the new population law and load.
BESS uses the same physical-cost objective, matched capacity and terminal
rules as in the reference study, with a linear-storage gap below $10^{-8}$.
A joint-dispatch LP schedule may initialize BESS only after repricing with
the smoothed operator; the final objective and stopping tests are unchanged.
Existing MFG, ToU and BMP trajectories are reused without alteration.

'''
    text=text.replace('An exploratory 15\\% PV sweep is excluded:\nits higher-ownership cases did not receive convergence certificates.','')
    if 'The VPP and common-cost BESS adoption cases' not in text:text=text.replace(marker,extra+marker)
    path.write_text(text)
    path=PAPER/'sections/appendix_results_validation.tex';text=path.read_text()
    text=text.replace('Every VPP case passes a fresh-HJB','VPP cases at this adoption share pass a fresh-HJB')
    text=text.replace('Every reference-adoption VPP case passes a fresh-HJB','VPP cases at this adoption share pass a fresh-HJB')
    if 'All reference-adoption MFG cases' in text:
        start=text.index('All reference-adoption MFG cases');end=text.index('BESS common-cost solves')
        text=text[:start]+r'''At reference PV adoption, all MFG price residuals are below
$10^{-6}$ R\$/kWh. VPP first-order gaps, checked with a fresh HJB solve,
are below $10^{-8}$ R\$/household. Feasible complete-policy corrections
start at MFG. Two repriced signal perturbations find no improvement above
$10^{-7}$ R\$/household at any ownership level. These checks support
finite-grid stationarity, not global VPP optimality.
'''+text[end:]
    text=text.replace('All non-BESS schedules and costs are unchanged.','')
    extra=(r'''\paragraph{Expanded adoption comparison.}
The combined comparison has 90 records across three PV shares, five battery
ownership fractions and six methods. Twenty cases cover VPP and BESS
at 5\% and 10\% PV adoption. All use the same operator parameters and grids.
'''+f"The largest VPP first-order gap is ${validation['maximum_vpp_gap']:.2e}$,\n"
        f"and the largest BESS linear-storage gap is ${validation['maximum_bess_gap']:.2e}$\n"+r'''R\$/household/day. Dispatch balance, resource availability, hourly ramp
envelopes, interchanges, reserve deliverability, reservoir accounting and
physical-cost reconstruction pass independent checks. Each new VPP bill
gradient also passes centered repricing checks. These are finite-grid
stationarity and feasibility checks, not global optimality certificates.
''')
    extra=re.sub(r'\$([0-9.]+)e-0?(\d+)\$',r'$\1\\times10^{-\2}$',extra)
    if '\\paragraph{Expanded adoption comparison.}' not in text:text+='\n'+extra
    else:text=text[:text.index('\\paragraph{Expanded adoption comparison.}')]+extra
    path.write_text(text)
    def flatten(path):return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    export=ROOT/'exports/overleaf'
    (export/'main.tex').write_text('% Generated from canonical paper/main.tex.\n'+flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    # The conclusion and theoretical/operator material are outside this edit.
    before=json.loads((STUDY/'before_hashes.json').read_text())
    for name in ['01_introduction.tex','03_models.tex','03_operator_dispatch.tex','04_theoretical_guarantees.tex','05_numerical_methods.tex','06_calibration.tex','appendix_theory.tex','08_conclusion.tex']:
        path=PAPER/'sections'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==before[str(path.relative_to(ROOT))],name
    # Preserve the later Australia-inspired second subsection on republication.
    revised_check=ROOT/'results/simulations/results_restructure_20261109/validation.json'
    australia_check=ROOT/'results/simulations/australia_pvowner_adoption_20261109/independent_validation.json'
    if revised_check.exists():
        from publish_results_study import main as publish_revised
        publish_revised()
    elif australia_check.exists():
        from publish_australia_adoption import main as publish_australia
        publish_australia()
    print('Published three main results, supporting appendix and expanded validation.')
    print(summary)

if __name__=='__main__':main()
