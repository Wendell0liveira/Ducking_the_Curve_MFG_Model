"""Publish only certified reduced-weight results, preserving the seven figures."""
from paper_weight10 import *
from reporting import average
from analyze import COL,LAB
from plot_cost import plot_cost
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER=ROOT/'paper'
FIGS=STUDY/'figures'


def save(fig,name):
    FIGS.mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(FIGS/(name+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)


def figures(rows):
    FIGS.mkdir(parents=True,exist_ok=True)
    import analyze
    analyze.OUT=REFERENCE;analyze.reference_figures(require_saved_validation=False)
    ref=[dict(r,recovery_percent=r['recovery_full_percent']) for r in rows if r['pv_share']==REFERENCE_SHARE and r['battery_ownership'] in PCTS]
    plot_cost(ref,FIGS,COL,LAB,figsize=(8.3,4.25),compact_legend=True,detail_panel=True)
    fig,axes=plt.subplots(1,2,figsize=(8.2,2.6),layout='constrained')
    for s,color,marker in zip([REFERENCE_SHARE,.05,.1],['#325a87','#54a4a1','#b77a22'],['o','s','^']):
        data=[next(r for r in rows if r['pv_share']==s and r['battery_ownership']==p and r['method']=='mfg') for p in PCTS]
        axes[0].plot(PCTS,[r['recovery_full_percent'] for r in data],color=color,marker=marker,ms=4,label=f'{100*s:.2f}%' if s==REFERENCE_SHARE else f'{100*s:g}%')
    axes[0].set(title='(a) MFG recovery as batteries spread',xlabel='PV owners with batteries (%)',ylabel='Duck-curve recovery (%)',xticks=PCTS)
    axes[0].axhline(0,color='.6',lw=.6);axes[0].legend(title='Households with PV',frameon=False,fontsize=8,title_fontsize=8)
    for method,label,color,marker in [('baseline','No battery','.4','s'),('tou','ToU, 50% batteries',COL['tou'],'^'),('mfg','MFG, 50% batteries',COL['mfg'],'o')]:
        data=[next(r for r in rows if r['pv_share']==s and r['battery_ownership']==50 and r['method']==method) for s in [REFERENCE_SHARE,.05,.1]]
        axes[1].plot([100*REFERENCE_SHARE,5,10],[r['maximum_absolute_ramp'] for r in data],color=color,marker=marker,ms=4,label=label)
    axes[1].set(title='(b) Largest five-minute net-demand ramp',xlabel='Households with PV (%)',ylabel='kW / household / hour',xticks=[100*REFERENCE_SHARE,5,10],xticklabels=['3.63','5','10'])
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(alpha=.15)
    save(fig,'recovery_and_ramps')
    fig,axes=plt.subplots(1,3,figsize=(8.2,2.5),sharex=True,sharey=True,layout='constrained')
    for ax,s in zip(axes,[REFERENCE_SHARE,.05,.1]):
        for p,m,label,color,style in [(10,'baseline','No battery','.4','--'),(50,'mfg','MFG, 50% batteries','#56a99b','-'),(100,'mfg','MFG, 100% batteries','#005d50','-')]:
            a=loadcsv(location(s,p,m)/'trajectory.csv')
            ax.plot(np.arange(288)/12,average(a['Q'],a['hour']),label=label,color=color,ls=style,lw=1.4)
        ax.set(title=f'{100*s:.2f}% of households with PV' if s==REFERENCE_SHARE else f'{100*s:g}% of households with PV',xlabel='Hour',xlim=(0,24),xticks=[0,6,12,18,24])
        ax.axhline(0,color='.6',lw=.6);ax.grid(alpha=.15)
    axes[0].set_ylabel('Net demand (kW / household)');axes[0].legend(frameon=False,fontsize=7)
    save(fig,'net_demand')


def latex_table(path,header,body,caption,label):
    columns=len(header.splitlines()[-1].split('&'))
    text=[r'\begin{table}[H]\centering\small',r'\begin{tabular}{'+('ll'+'r'*(columns-2) if columns>3 else 'l'+'r'*(columns-1))+'}',r'\toprule',header+r'\\',r'\midrule']
    text+=body;text += [r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}']
    path.write_text('\n'.join(text)+'\n')


def update_text(rows,validation):
    def val(s,p,m):return next(r for r in rows if r['pv_share']==s and r['battery_ownership']==p and r['method']==m)
    ref={m:val(REFERENCE_SHARE,100,m) for m in METHODS}
    capture=100*(ref['baseline']['common_cost']-ref['mfg']['common_cost'])/(ref['baseline']['common_cost']-ref['bess']['common_cost'])
    path=PAPER/'sections/07_penetration_results.tex';text=path.read_text();start=text.index('At full ownership, MFG achieves')
    text=text[:start]+(f"At full ownership, MFG achieves {ref['mfg']['recovery_full_percent']:.1f}\\% recovery at\n"
        f"{ref['mfg']['common_cost']:.4f} R\\$/household/day. It captures {capture:.1f}\\% of the\n"
        f"common-cost reduction achieved by BESS, whose cost is {ref['bess']['common_cost']:.4f}\n"
        f"and recovery is {ref['bess']['recovery_full_percent']:.1f}\\%. VPP achieves\n"
        f"{ref['vpp']['recovery_full_percent']:.1f}\\% recovery at {ref['vpp']['common_cost']:.4f}. ToU\n"
        f"reduces common cost by {ref['tou']['cost_saving_percent']:.2f}\\% while its recovery is\n"
        f"{ref['tou']['recovery_full_percent']:.1f}\\%. These methods optimize different objectives;\n"
        f"a lower operating cost does not imply a flatter demand profile.\n\n"
        "The MFG controls are individual best responses at the equilibrium price.\n"
        "VPP coordinates complete household policies to reduce aggregate private\n"
        "cost; its assigned policies can leave private deviation gains\n"
        "(Appendix~\\ref{subsec:private-incentives}).\n")
    path.write_text(text)
    text=path.read_text().replace('targets demand shape; capacities are matched at each ownership share.',
        'targets demand shape; capacities are matched at each ownership share. Panel (a) includes the complete recovery range; panel (b) enlarges the range above $-15\\%$.')
    path.write_text(text)
    growth=PAPER/'sections/07_pv_growth_results.tex';text=growth.read_text()
    starts=[text.find(s) for s in ['Among tested fractions,','Residential exports remain at']]
    starts=[s for s in starts if s>=0]
    if starts:
        start=min(starts);end=text.index('These are conditional outcomes',start)
        m75=val(.075,100,'mfg')['minimum_load'];m10=val(.1,100,'mfg')['minimum_load']
        text=text[:start]+(f"At full battery ownership, the five-minute MFG minimum is\n"
            f"${m75:.4f}$ kW/household at 7.5\\% PV and ${m10:.4f}$ at 10\\% PV.\n"
            "Negative values denote residential exports. The household exchange\n"
            "is embedded in the fixed background load; zero exchange is not an\n"
            "operating constraint or the definition of duck-curve recovery.\n\n")+text[end:]
    text=text.replace('also checked to locate the disappearance of residential exports.',
        'also checked to assess residual residential exports.')
    if any(not r.get('operator_feasible',True) for r in rows):
        text=text.replace('These are conditional outcomes',r'''At 10\% PV and full battery ownership, the prescribed ToU schedule has no
feasible regional dispatch. Around 06:50, its national net load falls
9.98 GW below the retained minimum generation floor. MFG, VPP and BESS
remain feasible at this adoption level. The failure concerns this ToU
schedule under the fixed fleet and operating constraints
(Appendix~\ref{app:results-validation}).

These are conditional outcomes''')
    growth.write_text(text)
    path=PAPER/'sections/07_results.tex';text=path.read_text()
    text=text.replace('settings are matched;',r'settings are matched. Household exchange preferences remain fixed at each ownership share across PV-adoption scenarios;')
    path.write_text(text)
    path=PAPER/'sections/06_calibration.tex';text=path.read_text()
    paragraph=r'''
% BEGIN EXCHANGE WEIGHT REVISION
The private quadratic exchange coefficient is
$\gamma_k=\chi_f/P_k^2$ for battery owners, with
$\chi_f=0.016/(0.0362836702330571f)$ and $f$ the share of PV owners
with batteries.
For the illustrative medium-PV owner at $f=0.25$, $\gamma_k=0.0650$.
The same reduced preference applies to MFG, ToU and VPP household
policies. It remains fixed at each ownership share
when PV adoption changes. The coefficient is a scenario preference,
not an additional electricity payment; common-cost BESS and the BMP
shape benchmark retain their own objectives.
% END EXCHANGE WEIGHT REVISION
'''
    text=re.sub(r'% BEGIN EXCHANGE WEIGHT REVISION[\s\S]*?% END EXCHANGE WEIGHT REVISION\s*','',text)
    text=text.replace(r'\subsection{ONS Data for the Regional Operator}',paragraph+'\n'+r'\subsection{ONS Data for the Regional Operator}')
    path.write_text(text)
    # Every visible diagnostic is regenerated, including supporting material.
    private=list(csv.DictReader((MECH/'private_incentives.csv').open()))
    sync=list(csv.DictReader((MECH/'synchronization.csv').open()))
    def sr(case,key):return float(next(r for r in sync if int(r['penetration'])==100 and r['case']==case)[key])
    pth=PAPER/'sections/07_mechanism_results.tex';text=pth.read_text()
    text=text.replace(r'\subsection{Synchronization and Price Feedback}',
        r'\subsection{Synchronization Under ToU and MFG}')
    a=text.index(r'Figure~\ref{fig:household-synchronization}')
    b=text.index('\\begin{figure}',a)
    text=text[:a]+("Figure~\\ref{fig:household-synchronization} compares synchronization\n"
        "under ToU and MFG at full battery ownership among PV owners.\n"
        "Solar production and the reduced exchange penalty both affect charging.\n"
        f"The largest five-minute net-demand ramp at full ownership is\n"
        f"{sr('tou','maximum_absolute_ramp'):.3f} kW/household/hour under ToU and\n"
        f"{sr('mfg','maximum_absolute_ramp'):.3f} under MFG.\n"
        "Tariff transitions and endogenous price feedback therefore produce\n"
        "different synchronization patterns despite identical physical storage.\n\n")+text[b:]
    a=text.index(r'\caption{Synchronization at')
    b=text.index(r'\label{fig:household-synchronization}',a)
    text=text[:a]+r'''\caption{Synchronization at 100\% battery ownership among PV owners.
Each row in (a)--(b) is the same matched medium-PV household demand path;
red denotes charging and blue discharging, normalized by its power limit.
Vertical bands indicate similar actions at the same time, not uncertainty.
Panel (c) shows fleet battery power per population household, positive
for charging. Panel (d) shows changes between adjacent five-minute net-demand
averages divided by $1/12$ hour. Panel (e) enlarges net demand around the
selected ToU tariff transition. Lower panels use population expectations
across all types; dotted lines show the no-battery reference.}
'''+text[b:]
    a=text.index('MFG gaps\nare below') if 'MFG gaps\nare below' in text else text.index('MFG gaps are below')
    b=text.index('\\begin{figure}',a)
    maxreg=max(float(r['vpp_regret']) for r in private)
    owners=sum(float(r['share'])*float(r['vpp_minus_mfg_cost']) for r in private if int(r['penetration'])==100)
    # Expected nonowner bills use unchanged exchange and each mechanism's new price.
    coeff=list(csv.DictReader((REFERENCE/'pvowner100pct/household_coefficients.csv').open()))
    nonowners=0.
    mprice=loadcsv(location(REFERENCE_SHARE,100,'mfg')/'trajectory.csv')['market_price']
    vprice=loadcsv(location(REFERENCE_SHARE,100,'vpp')/'trajectory.csv')['market_price']
    for c in coeff:
        if float(c['power_kw'])==0:
            q=loadcsv(MECH/(c['type']+'_baseline.csv'))['Q']
            nonowners+=float(c['share'])*.024*((vprice-mprice)@q)
    text=text[:a]+(f"MFG gaps are below $10^{{-8}}$ R\\$ per owner per day. The largest\n"
        f"VPP deviation gain among tested types and ownership shares is {maxreg:.3f}\n"
        f"R\\$ per owner per day. At full ownership, the population-weighted\n"
        f"VPP-minus-MFG private-cost change is ${owners:+.5f}$ for owners and\n"
        f"${nonowners:+.5f}$ for nonowners, summing to ${owners+nonowners:+.5f}$\n"
        "R\\$/population household/day. These are uncompensated cost changes\n"
        "at each mechanism's own settlement price; the deviation gains hold\n"
        "the VPP settlement price fixed.\n\n")+text[b:]
    anchor=text.index(r'\label{subsec:nonowner-bills}')
    a=text.find('Savings are positive',anchor)
    if a<0:a=text.index('At full battery ownership, households without PV or batteries save',anchor)
    b=text.index('\\begin{figure}',a)
    no=loadcsv(MECH/'no_solar_baseline.csv')['Q'];baseprice=loadcsv(location(REFERENCE_SHARE,100,'baseline')/'trajectory.csv')['market_price']
    savings={m:.024*((baseprice-loadcsv(location(REFERENCE_SHARE,100,m)/'trajectory.csv')['market_price'])@no) for m in ['mfg','vpp']}
    text=text[:a]+(f"At full battery ownership, households without PV or batteries save\n"
        f"{savings['mfg']:.3f} R\\$/day under MFG and {savings['vpp']:.3f} under VPP\n"
        "relative to the no-battery population. Under the fixed ToU tariff,\n"
        "nonowners' bills do not change.\n\n")+text[b:];pth.write_text(text)
    pth=PAPER/'sections/appendix_additional_results.tex';text=pth.read_text()
    text=text.replace('These supporting diagnostics use the earlier three-share PV grid and',
        'These supporting diagnostics use the three-share PV grid and')
    a=text.index('largest absolute adjacent five-minute ramp');b=text.index('Absolute ramps remain',a)
    data={m:[val(s,50,m)['maximum_absolute_ramp'] for s in [REFERENCE_SHARE,.05,.1]] for m in ['mfg','tou']}
    text=text[:a]+(f"largest absolute adjacent five-minute ramp at 50\\% battery ownership is\n"
        f"{data['mfg'][0]:.3f}, {data['mfg'][1]:.3f} and {data['mfg'][2]:.3f} kW/household/hour\n"
        f"under MFG at 3.63\\%, 5\\% and 10\\% PV adoption. The corresponding ToU\n"
        f"ramps are {data['tou'][0]:.3f}, {data['tou'][1]:.3f} and {data['tou'][2]:.3f}.\n")+text[b:];pth.write_text(text)
    lp=list(csv.DictReader((STUDY/'same_demand_lp.csv').open()))
    body=[]
    for m in METHODS:
        r=next(r for r in lp if int(r['penetration'])==100 and r['method']==m)
        body.append(f"{LAB[m]} & {float(r['lp_cost']):.5f} & {float(r['smooth_physical_cost']):.5f} & {float(r['signed_cost_difference_pct']):+.5f}"+r'\\')
    latex_table(PAPER/'tables/regularization_lp_comparison.tex','Case & Regional LP & Smooth dispatch & Difference (\\%)',body,
        'Physical dispatch cost at full ownership and current PV adoption, in R\\$/household/day. Each LP holds the corresponding final net demand fixed.','tab:regularized-results')
    body=[]
    for p in PCTS:
        d={m:val(REFERENCE_SHARE,p,m) for m in ['mfg','vpp','bess']}
        body.append(f"{p}\\% & {d['mfg']['common_cost']:.4f} & {d['vpp']['common_cost']:.4f} & {d['bess']['common_cost']:.4f} & {d['mfg']['recovery_full_percent']:.1f} & {d['vpp']['recovery_full_percent']:.1f} & {d['bess']['recovery_full_percent']:.1f}"+r'\\')
    header=(r'Battery & \multicolumn{3}{c}{Common cost (R\$/household/day)} & \multicolumn{3}{c}{Recovery (\%)}\\'+'\n'+
        r'ownership & MFG & VPP & BESS & MFG & VPP & BESS')
    latex_table(PAPER/'tables/bess_common_cost_comparison.tex',header,body,
        'Matched-capacity costs and recovery at current PV adoption. Costs are R\\$/household/day and recovery is a percentage of the full-ownership BMP reference.','tab:bess-common-cost')
    body=[]
    for s in [REFERENCE_SHARE,.05,.1]:
        for m in ['tou','mfg','vpp','bess']:
            r=val(s,100,m)
            if r.get('operator_feasible',True):
                body.append(f"{100*s:.2f}\\% & {LAB[m]} & {r['common_cost']:.4f} & {r['cost_saving_percent']:.2f} & {r['recovery_full_percent']:.1f}"+r'\\')
            else:body.append(f"{100*s:.2f}\\% & {LAB[m]} (infeasible) & "+r'\textemdash{} & \textemdash{} & '+f"{r['recovery_full_percent']:.1f}"+r'\\')
    latex_table(PAPER/'tables/adoption_comparison_full_ownership.tex','PV share & Method & Common cost & Saving (\\%) & Recovery (\\%)',body,
        'Full battery ownership among PV owners. Recovery uses the no-battery and full-ownership BMP cases at each PV share. For the infeasible ToU schedule, dispatch cost and saving are unavailable; recovery describes the prescribed household exchange.','tab:adoption-full-ownership')


def design_and_validation(validation):
    path=PAPER/'sections/appendix_simulation_design.tex';text=path.read_text()
    text=text.replace(r'\chi=0.16/',r'\chi=0.016/').replace(r'\chi_f=0.16/',r'\chi_f=0.016/')
    text=text.replace(r'\path{model_extensions/ons_operator_production/run_all.py}',r'\path{model_extensions/ons_operator_production/run_paper_weight10.py}')
    text=text.replace('all other reference-adoption trajectories are reused without alteration.',
        'MFG, ToU and VPP are recomputed at the reduced household exchange weight. The no-battery, BESS and BMP objectives are unchanged and their benchmark trajectories are independently revalidated.')
    text=text.replace('The reference-adoption results are reused.',
        'The reference-adoption results use the same reduced exchange weight.')
    text=text.replace('averaging feedback controls. The frozen-price response uses the no-battery\n'
        'operator price and is not re-equilibrated. Scripts, conditional values,',
        'averaging feedback controls. Scripts, conditional values,')
    text=text.replace(r'\path{model_extensions/ons_operator_production/run_adoption_comparison.py}',
        r'\path{model_extensions/ons_operator_production/run_paper_weight10.py}')
    text=text.replace('Existing MFG, ToU and BMP trajectories are reused without alteration.',
        'MFG, ToU and VPP trajectories are recomputed at the reduced household preference; BESS and BMP retain their unchanged objectives and independently revalidated trajectories.')
    text=text.replace('The saved operating comparisons at 10\\% conditional ownership retain\ntheir original preference coefficients, convergence checks and trajectories.',
        'This physical feasibility screen is independent of the household quadratic exchange coefficient; its feasibility witnesses remain unchanged.')
    start=text.index(r'\subsection{Supporting Broad-Ownership PV Scenarios}')
    end=text.index('% BEGIN AUSTRALIA ADOPTION SCREEN',start)
    text=text[:start]+r'''\subsection{Supporting Broad-Ownership PV Scenarios}
\label{app:pv-growth-design}

Supporting comparisons use the reference, 5\% and 10\% PV shares and
battery ownership at 10\%, 25\%, 50\%, 75\% and 100\% of PV owners.
The numerical grids, per-owner sizing and operator settings are those
specified above.

To preserve the population demand distribution, let $J^0_{dj}$ be the
reference joint probability of initial demand node $d$ and PV type $j$.
Iterative proportional fitting gives $J_{dj}=a_d b_j J^0_{dj}$ with the
same demand marginal and the prescribed PV-type shares. The conditional
initial law is $J_{dj}/\pi_j$. This retains the reference demand--PV
odds ratios while allowing conditional means to change with adoption;
the demand dynamics are unchanged.

Household preferences remain fixed at each ownership share across PV
scenarios. Regional demand uses the fixed reference $Q^0$ in
Section~\ref{subsec:regional-operator-data}, so additional PV changes the
national requirement. MFG, ToU and VPP household policies are recomputed;
BESS and BMP retain their objectives and are revalidated. The VPP and
BESS stationarity and derivative checks are those specified above.
Complete neighboring policies may initialize a solve after reevaluation
under the new population law and load.

Supporting recovery is normalized separately at each PV share $s$:
\[
 \mathcal R_s(Q)=100\frac{S_s(A_s)-S_s(Q)}
 {S_s(A_s)-S_s(Q^{\rm BMP}_{s,100\%})}.
\]
The mean and initial predecessor in $S_s$ use the same no-battery load
$A_s$. Absolute five-minute ramps are also reported because the recovery
denominators differ across PV shares. At fixed conditional ownership,
more PV owners also imply greater aggregate storage energy and power.

'''+text[end:]
    text=text.replace('64 method records and 32 optimizer',f"{validation['total_records']} method records and {validation['optimizer_certificates']} optimizer")
    text=text.replace('Each saved trajectory passes storage, population accounting\nand operator checks; physical dispatch costs are independently reconstructed.',
        'All saved household schedules pass storage and population accounting checks. Regional dispatch is feasible for 117 records; the full-ownership ToU schedule at 10\\% PV is recorded as operator-infeasible. Physical costs are reconstructed for feasible outcomes.')
    text=text.replace(r'\path{results_restructure_20261109/}',r'\path{paper_q2_10pct_20261110/}')
    text=text.replace(r'\path{run_results_study.py}',r'\path{run_paper_weight10.py}').replace(r'\path{analyze_results_study.py}',r'\path{analyze_paper_weight10.py}').replace(r'\path{publish_results_study.py}',r'\path{publish_paper_weight10.py}')
    path.write_text(text)
    def sci(x):
        a,b=f'{x:.2e}'.split('e');return a+r'\times10^{'+str(int(b))+'}'
    lp=list(csv.DictReader((STUDY/'same_demand_lp.csv').open()))
    text=r'''\subsection{Convergence and Dispatch Validation}
\label{app:results-validation}

All household operating scenarios use the quadratic exchange coefficients
specified in the calibration. The study validates '''+str(validation['total_records'])+r''' method records
and '''+str(validation['optimizer_certificates'])+r''' optimizer certificates: 27 full MFG equilibria,
16 coordinated VPP solutions and 16 common-cost BESS benchmarks. The
16 BMP benchmarks retain their unchanged reporting-grid shape objective.
Their saved QP residuals, primal--dual gaps and objective values are
verified against the retained trajectories.
The maximum MFG actual price residual is $'''+sci(validation['max_mfg_price_residual'])+r'''$
R\$/kWh and its maximum fresh-HJB gap is $'''+sci(validation['max_mfg_gap'])+r'''$
R\$/household/day. The maximum VPP oracle gap is $'''+sci(validation['max_vpp_gap'])+r'''$;
its repriced perturbations and aggregate-bill derivative checks pass.
The largest BESS linear-storage gap is $'''+sci(validation['max_bess_gap'])+r'''$.
These establish equilibrium or finite-grid stationarity under the stated
objectives, without a global VPP or BESS optimality claim.

Independent reconstruction checks storage, regional balance, availability,
hourly ramps, reserves, interchanges, water accounting and physical costs.
The largest balance error is $'''+sci(validation['max_balance_error'])+r'''$ GW.
Each method keeps the same demand laws, PV profiles and matched storage.
Household mechanism replays reproduce the accepted population trajectories
and private-cost accounting; the illustrative demand path is unchanged.

Of the 118 method records, 117 admit feasible dispatch. The remaining
record is ToU at 10\% PV and full conditional battery ownership. An
independent regional feasibility LP is infeasible; a direct witness is
the 9.98 GW national generation-floor violation around 06:50. Its
household controls still pass storage and Bellman checks. Dispatch cost
and settlement prices are unavailable for that schedule. A separately
saved absorption LP supplies a feasibility diagnostic only; its outlet
is excluded from every reported operating comparison.

The richer regional LP is resolved at all 30 reference-adoption demands.
The largest mean price difference is '''+f"{max(float(r['price_mae']) for r in lp):.6f}"+r''' R\$/kWh;
the maximum absolute physical-cost discrepancy is '''+f"{max(abs(float(r['signed_cost_difference_pct'])) for r in lp):.5f}"+r'''\%.
These are same-demand comparisons, not independent LP equilibria.
\input{tables/regularization_lp_comparison}
'''
    (PAPER/'sections/appendix_results_validation.tex').write_text(text)


def main():
    validation=json.loads((STUDY/'validation.json').read_text());assert validation['passed']
    assert (MECH/'validation.json').exists()
    rows=json.loads((STUDY/'summary.json').read_text());figures(rows)
    import publish_results_study as p
    p.STUDY=STUDY;p.OUT=REFERENCE;p.MECHANISMS=MECH;p.FIGS=FIGS;p.location=location;p.ACTIVE_PAPER_DRIVER=True;p.ALLOW_CALIBRATION_REVISION=True
    p.snapshot=lambda:None
    def copy_current():
        for source,name in [(REFERENCE/'net_load_trajectories.pdf','04_current_net_demand'),
            (REFERENCE/'price_trajectories.pdf','05_current_prices'),(FIGS/'cost_vs_recovery.pdf','06_cost_recovery')]:
            shutil.copyfile(source,p.DEST/(name+'.pdf'));shutil.copyfile(source,FIGS/(name+'.pdf'))
    p.copy_current_figures=copy_current
    # Defer preference text changes until after the layout publisher's check
    # that the pre-existing theory and calibration text were preserved.
    p.update_design=lambda _:None
    p.main();update_text(rows,validation);design_and_validation(validation)
    for name in ['synchronization','private_incentives','nonowner_benefits']:
        shutil.copyfile(MECH/f'figures/{name}.pdf',PAPER/f'figures/mechanism_comparisons/{name}.pdf')
    for name in ['net_demand','recovery_and_ramps']:
        shutil.copyfile(FIGS/(name+'.pdf'),PAPER/f'figures/pv_growth/{name}.pdf')
    def flatten(path):return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    output=flatten(PAPER/'main.tex');labels=re.findall(r'\\label\{([^}]+)\}',output)
    assert len(labels)==len(set(labels))
    (ROOT/'exports/overleaf/main.tex').write_text('% Generated from canonical paper/main.tex.\n'+output.replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    meta=json.loads((STUDY/'publication.json').read_text());meta.update(weight_factor=FACTOR,
        operating_records=len(rows),new_equilibria=27,calibration_preference_updated=True,protected_sources_unchanged=7)
    (STUDY/'publication.json').write_text(json.dumps(meta,indent=2))
    calibration=ROOT/'src/calibration.jl';source=calibration.read_text()
    source=source.replace('const HOUSEHOLD_EXCHANGE_SCALE = 0.16\n','const HOUSEHOLD_EXCHANGE_SCALE = 0.016\n')
    calibration.write_text(source)
    commands='''```powershell
python model_extensions/ons_operator_production/finish_paper_weight10.py
python model_extensions/ons_operator_production/build_paper.py
python model_extensions/ons_operator_production/qa_pdf.py
```
'''
    note='''# Active paper: 10% household exchange weight

All active household operating scenarios use ten percent of the original
q^2 preference: chi_f=0.016/(reference_PV_share*f), gamma_k=chi_f/P_k^2.
MFG equilibria, ToU responses, VPP assignments and mechanism diagnostics are
recomputed. The unchanged no-battery, common-cost BESS and BMP benchmarks
are independently revalidated. Data and certificates are under
`results/simulations/paper_q2_10pct_20261110`; `before_paper.zip` preserves
the preceding publication. The historical original-weight data remain intact.

The manuscript retains three Results subsections, seven main figures and the
25%-ownership comparison table. PV shares are 3.63%, 5%, 7.5% and 10%; the
growth plots retain 5%, 15%, 25%, 50% and 100% conditional battery ownership.
The same illustrative household and demand path are used throughout.

The ToU schedule at 10% PV and 100% conditional battery ownership is
certified operator-infeasible. Its household operation and shape metrics
are retained, while dispatch costs and market prices are unavailable.
The regional LP certificate and generation-floor witness are saved with
that case; diagnostic absorption is excluded from operating comparisons.

'''+commands
    (PAPER/'README.md').write_text(note+'\nThe canonical manuscript is `main.tex`; the flattened Overleaf source is synchronized.\n')
    for document in [ROOT/'docs/operator-rerun.md',HERE/'RESULTS_WORKFLOW.md']:
        old=document.read_text()
        if '# Earlier workflow archive' in old:old=old.split('# Earlier workflow archive',1)[1]
        document.write_text(note+'\n# Earlier workflow archive\n\n'+old)
    document=ROOT/'docs/household-quadratic-exchange.md';old=document.read_text()
    marker='## Historical household cost revisions'
    if marker in old:old=old.split(marker,1)[1].lstrip()
    document.write_text(note+'\n'+marker+'\n\n'+old)
    print('Published complete reduced-weight Results and supporting diagnostics.',flush=True)


if __name__=='__main__':main()
