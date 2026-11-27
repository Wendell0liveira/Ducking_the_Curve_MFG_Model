"""Publish seven figures and the 25%-ownership comparison from validated results."""
from results_study import *
from scipy.interpolate import PchipInterpolator
import re,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import COL,LAB

PAPER=ROOT/'paper';FIGS=STUDY/'figures';DEST=PAPER/'figures/results_study'
AGENT_METHODS=['tou','mfg','vpp']
ACOL=COL
ALAB={**LAB,'vpp':'Assigned VPP'}
ASTYLE=dict(tou='-',mfg='-',vpp=':')


def existing(path):return path if path.exists() else path.with_suffix(path.suffix+'.gz')


def save(fig,name):
    FIGS.mkdir(exist_ok=True);DEST.mkdir(exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(FIGS/(name+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig);shutil.copyfile(FIGS/(name+'.pdf'),DEST/(name+'.pdf'))


def agent_figures(*, revised=False, pv_coverage_target=None):
    t=np.arange(1000)*.024;edges=np.arange(1001)*.024
    coeff=list(csv.DictReader((OUT/'pvowner25pct/household_coefficients.csv').open()))
    weights=np.loadtxt(OUT/'pvowner25pct/vpp_solver/policy_weights.csv',delimiter=',',ndmin=1)
    active=np.flatnonzero(weights>0);weights=weights[active];assert abs(sum(weights)-1)<1e-12
    types=['small_pv_battery','medium_pv_battery','large_pv_battery']
    means={};powers={};sizes={};checks=[]
    for typ in types:
        folder=MECHANISMS/'pvowner25pct'/typ
        for method in ['tou','mfg']:
            means[typ,method]=loadcsv(folder/method/'trajectory.csv')['Q']
        summaries=list(csv.DictReader((folder/'mfg/summary.csv').open()))
        sizes[typ]=(float(summaries[0]['E']),float(summaries[0]['P']))
        components=[loadcsv(folder/f'vpp_component_{i+1}'/'trajectory.csv') for i in active]
        means[typ,'vpp']=sum(w*a['Q'] for w,a in zip(weights,components))
        base=loadcsv(MECHANISMS/(typ.replace('_battery','_no_battery')+'_baseline.csv'))['Q']
        means[typ,'baseline']=base
    typ='medium_pv_battery';folder=MECHANISMS/'pvowner25pct'/typ;E,P=sizes[typ]
    demand=np.loadtxt(existing(folder/'demand_paths.csv'),delimiter=',')
    energies=demand[:,:-1].sum(axis=1)*.024
    raw=np.genfromtxt(ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv',delimiter=',',names=True)
    pv=P*np.maximum(0,PchipInterpolator(np.r_[raw['hour'],24.],
        np.r_[raw['gbar_kw_per_kwp_hourly_mean'],raw['gbar_kw_per_kwp_hourly_mean'][0]])(t))
    pv_energy=float(pv.sum()*.024)
    if pv_coverage_target is None:
        chosen=int(np.argsort(energies)[len(energies)//2])
        selection='Median daily uncontrolled demand, before viewing battery responses'
    else:
        if not 0<pv_coverage_target<=1:
            raise ValueError('PV coverage target must be between zero and one.')
        chosen=int(np.argmin(abs(pv_energy/energies-pv_coverage_target)))
        selection='Closest daily PV-generation-to-demand ratio to the specified target, before viewing battery responses'
    baseline=demand[chosen,:-1]-pv
    for method in ['tou','mfg']:
        powers[method]=np.loadtxt(existing(folder/method/'sample_power.csv'),delimiter=',')[chosen]
    samples=[np.loadtxt(existing(folder/f'vpp_component_{i+1}'/'sample_power.csv'),delimiter=',') for i in active]
    rng=np.random.default_rng(20261025);assignments=np.searchsorted(np.cumsum(weights),rng.random(len(demand)))
    powers['vpp']=samples[assignments[chosen]][chosen]
    states={m:np.r_[0.,np.cumsum(a)*.024] for m,a in powers.items()}
    for method in AGENT_METHODS:
        a=powers[method];b=states[method]
        error=max(0.,-min(b),max(b)-E,max(abs(a))-P,max(abs(np.diff(b)-.024*a)))
        assert error<1e-8;checks.append(dict(method=method,physical_error=float(error)))
    figure,axes=plt.subplots(4,1,figsize=(7.3,5.8),sharex=True,layout='constrained')
    price=loadcsv(OUT/'pvowner25pct/mfg/trajectory.csv')['market_price']
    axes[0].plot(t,price,color=COL['mfg'],lw=1.5)
    axes[0].set_ylabel('MFG price $r_t$\n(R\\$ / kWh)')
    axes[1].plot(t,baseline,color='.5',ls='--',lw=1,label='Demand minus PV, without battery')
    axes[1].plot(t,baseline+powers['mfg'],color=COL['mfg'],lw=1.2,label='Grid exchange with battery')
    axes[1].set_ylabel('Grid exchange $q_k$\n(kW)')
    axes[2].plot(t,powers['mfg'],color=COL['mfg'],lw=1.2)
    axes[2].set_ylabel('Battery power $\\psi_k$\n(kW)')
    axes[3].plot(edges,states['mfg'],color=COL['mfg'],lw=1.4)
    axes[3].set(ylabel='Stored energy $B_t^k$\n(kWh)',xlabel='Hour',ylim=(-.03*E,1.03*E))
    for i,ax in enumerate(axes):
        ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.grid(alpha=.15)
        ax.text(.012,.87,f'({chr(97+i)})',transform=ax.transAxes,fontsize=9)
        if i in [1,2]:ax.axhline(0,color='.6',lw=.6)
    handles,labels=axes[1].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside lower center',frameon=False,fontsize=8,ncol=2)
    save(figure,'01_mfg_household')
    figure,axes=plt.subplots(3,1,figsize=(7.6,6.0) if revised else (8.4,4.6),sharex=True,layout='constrained')
    axes[0].plot(t,baseline,color='.5',ls='--',lw=1,label='Without battery')
    for method in AGENT_METHODS:
        axes[0].plot(t,baseline+powers[method],color=ACOL[method],label=ALAB[method],lw=1.2,ls=ASTYLE[method])
        axes[1].plot(t,powers[method],color=ACOL[method],lw=1.2,ls=ASTYLE[method])
        axes[2].plot(edges,states[method],color=ACOL[method],lw=1.2,ls=ASTYLE[method])
    axes[0].set_ylabel('Grid exchange\n(kW)');axes[1].set_ylabel('Battery power\n(kW)')
    axes[2].set(ylabel='Stored energy\n(kWh)',xlabel='Hour',ylim=(-.03*E,1.03*E))
    handles,labels=axes[0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside lower center',frameon=False,ncol=3,fontsize=8)
    for ax in axes:ax.set(xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.15)
    for ax in axes[:2]:ax.axhline(0,color='.6',lw=.6)
    save(figure,'02_matched_household')
    metadata=dict(passed=True,pv_share=REFERENCE_SHARE,battery_ownership=.25,type='medium_pv_battery',
        representative_path_index_zero_based=chosen,selection=selection,
        target_pv_coverage=pv_coverage_target,pv_generation_kwh=pv_energy,
        daily_pv_generation_to_demand_ratio=pv_energy/float(energies[chosen]),
        daily_net_import_without_battery_kwh=float(energies[chosen])-pv_energy,
        daily_demand_kwh=float(energies[chosen]),energy_capacity_kwh=E,power_capacity_kw=P,
        matched_paths=len(demand),vpp_complete_policy_component=int(active[assignments[chosen]]+1),checks=checks,
        trajectories='Physical SOC replay for the illustration; exact adjoint expectations for type/population results')
    (STUDY/'agent_validation.json').write_text(json.dumps(metadata,indent=2))
    if revised:
        return
    figure,axes=plt.subplots(1,3,figsize=(8.0,2.8),sharex=True,sharey=True,layout='constrained')
    for ax,typ,label in zip(axes,types,['Small PV','Medium PV','Large PV']):
        ax.plot(np.arange(288)/12,average(means[typ,'baseline'],t),color='.5',ls='--',lw=1,label='Without battery')
        for method in AGENT_METHODS:
            ax.plot(np.arange(288)/12,average(means[typ,method],t),color=ACOL[method],label=ALAB[method],lw=1.3,ls=ASTYLE[method])
        ax.set(title=label,xlabel='Hour',xticks=[0,6,12,18,24],xlim=(0,24));ax.grid(alpha=.15)
        ax.axhline(0,color='.6',lw=.6)
    axes[0].set_ylabel('Conditional mean grid exchange\n(kW / battery owner)')
    handles,labels=axes[0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False,fontsize=8)
    save(figure,'03_type_exchange')
    # Reproduce saved aggregate exchanges from conditional type means and shares.
    for method in ['tou','mfg','vpp']:
        total=np.zeros(1000)
        for row in coeff:
            name=row['type'];share=float(row['share'])
            if float(row['power_kw'])>0:total+=share*means[name,method]
            else:total+=share*loadcsv(MECHANISMS/(name+'_baseline.csv'))['Q']
        saved=loadcsv(OUT/f'pvowner25pct/{method}/trajectory.csv')['Q']
        assert max(abs(total-saved))<1e-8



def copy_current_figures():
    for source,name in [
        (PAPER/'figures/operator_penetration/net_load_trajectories.pdf','04_current_net_demand'),
        (PAPER/'figures/operator_penetration/price_trajectories.pdf','05_current_prices'),
        (PAPER/'figures/three_results/cost_vs_recovery.pdf','06_cost_recovery')]:
        shutil.copyfile(source,DEST/(name+'.pdf'));shutil.copyfile(source,FIGS/(name+'.pdf'))


def growth_figure():
    figure,axes=plt.subplots(2,2,figsize=(8.5,5.6),sharex=True,sharey=True,layout='constrained')
    for ax,solar in zip(axes.flat,SOLARS):
        base=loadcsv(location(solar,5,'baseline')/'trajectory.csv')
        ax.plot(np.arange(288)/12,average(base['Q'],base['hour']),color='.45',ls='--',lw=1.2,label='Without battery')
        styles={5:('#78b7a3','-'),15:(COL['mfg'],'-'),25:('#1f4e79','-.'),
                50:('#b57900','--'),100:('#7040a0','-')}
        for pct in PLOT_OWNERSHIP:
            color,style=styles[pct]
            a=loadcsv(location(solar,pct,'mfg')/'trajectory.csv')
            ax.plot(np.arange(288)/12,average(a['Q'],a['hour']),color=color,ls=style,lw=1.5,
                    label=f'MFG: {pct}% of PV owners')
        label=f'{100*solar:.2f}' if solar==REFERENCE_SHARE else f'{100*solar:g}'
        ax.set(title=label+'% of households with PV',xticks=[0,6,12,18,24],xlim=(0,24))
        ax.axhline(0,color='.65',lw=.6);ax.grid(alpha=.15)
    for ax in axes[-1]:ax.set_xlabel('Hour')
    for ax in axes[:,0]:ax.set_ylabel('Net demand (kW / household)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    save(figure,'07_pv_growth')


def main():
    active70=ROOT/'results/simulations/paper_q2_70pct_20261115/validation.json'
    if active70.exists() and not globals().get('ACTIVE_PAPER_DRIVER',False):
        from publish_paper_weight70 import main as publish_active
        publish_active();return
    active=ROOT/'results/simulations/paper_q2_10pct_20261110/validation.json'
    if active.exists() and not globals().get('ACTIVE_PAPER_DRIVER',False):
        from publish_paper_weight10 import main as publish_active
        publish_active();return
    parser=argparse.ArgumentParser();parser.add_argument('--figures-only',action='store_true');args=parser.parse_args()
    snapshot();FIGS.mkdir(exist_ok=True);DEST.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    agent_figures();copy_current_figures()
    if args.figures_only:
        print('Six figures prepared; publication waits for validated new PV results.');return
    validation=json.loads((STUDY/'validation.json').read_text());assert validation['passed']
    assert validation['plot_ownership']==[p/100 for p in PLOT_OWNERSHIP]
    assert validation['diagnostic_ownership']==[p/100 for p in MFG_OWNERSHIP]
    growth_figure();rows=json.loads((STUDY/'summary.json').read_text())
    def value(s,m,p=25):return next(r for r in rows if r['pv_share']==s and r['method']==m and r['battery_ownership']==p)
    table=[r'\begin{table}[H]\centering\small',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{llrrrr}',
           r'\toprule',r'PV share & Method & Common cost & Saving (\%) & Recovery (\%) & Max. ramp\\',r'\midrule']
    for solar in SOLARS:
        for i,method in enumerate(['tou','mfg','vpp','bess','bmp']):
            r=value(solar,method);pv=(f'{100*solar:.2f}' if solar==REFERENCE_SHARE else f'{100*solar:g}')+r'\%'
            table.append(f"{pv if i==0 else ''} & {LAB[method]} & {r['common_cost']:.4f} & {r['cost_saving_percent']:.2f} & {r['recovery_percent']:.1f} & {r['maximum_absolute_ramp']:.3f}"+r'\\')
        if solar!=SOLARS[-1]:table.append(r'\addlinespace')
    table += [r'\bottomrule',r'\end{tabular}',r'\caption{PV-growth method comparison at 25\% battery ownership among PV owners.',
        r'Common cost is R\$/population household/day; saving is relative to the same',
        r'PV share without batteries. Recovery is normalized against BMP at 25\%',
        r'ownership for that PV share. Maximum ramp is the largest absolute adjacent',
        r'five-minute net-demand change divided by $1/12$ hour, in kW/household/hour.}',
        r'\label{tab:pv-growth-capped-results}',r'\end{table}']
    (PAPER/'tables/pv_growth_capped_results.tex').write_text('\n'.join(table)+'\n')
    (PAPER/'sections/07_results.tex').write_text(r'''\clearpage
\section{Results}
\label{sec:results}

We explore household operation, compare methods at current 3.63\% PV
adoption, then increase PV to 5\%, 7.5\% and 10\%. Growth battery ownership
ranges from 5\% to 100\% of PV owners. Per-owner sizing and numerical
settings are matched; Appendix~\ref{sec:simulation-design}
details the design and validation.
\input{sections/07_operation_results}
\input{sections/07_penetration_results}
\input{sections/07_pv_growth_results}
''')
    (PAPER/'sections/07_operation_results.tex').write_text(r'''\subsection{Model Exploration}
\label{subsec:operation-comparison}

Figure~\ref{fig:mfg-household-operation} follows a medium-PV owner at
current PV adoption and 25\% battery ownership among PV owners, selected
by median daily demand before viewing responses. Under MFG, grid exchange
is $q_t=D_t-g_t+p_t$, with positive $p_t$ charging storage. Price, the
exchange penalty and battery wear enter the private objective.

\begin{figure}[H]\centering
\includegraphics[width=.96\linewidth]{results_study/01_mfg_household.pdf}
\caption{Operation of a matched medium-PV household under MFG. From top:
settlement price, grid exchange, physical battery power and stored energy.
Dashed grid exchange is the same demand and PV realization without a
battery. Positive grid exchange is import; negative exchange is export.
The trajectory illustrates feedback operation on a realized demand path.}
\label{fig:mfg-household-operation}
\end{figure}

\clearpage
Figure~\ref{fig:matched-household-operation} retains the same household,
demand, PV, sizing and initial storage. ToU responds to its tariff and
MFG to its equilibrium price.
VPP assigns one complete coordinated policy for the entire day; feedback
controls are not averaged across mixture members.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{results_study/02_matched_household.pdf}
\caption{Matched household operation across incentives: grid exchange,
battery power and stored energy. All curves share demand and PV output
and start with empty storage. MFG and VPP use their respective population
solutions. Private incentives are in
Appendix~\ref{subsec:private-incentives}.}
\label{fig:matched-household-operation}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{results_study/03_type_exchange.pdf}
\caption{Conditional mean grid exchange for small-, medium- and large-PV
battery owners at the same adoption settings. Curves use the full
conditional population law, not the single illustrative path. Values are
kW per battery owner within each type; type shares are not multiplied in.
Population-weighted aggregation reproduces the saved fleet trajectories.}
\label{fig:type-exchange}
\label{fig:operation-comparison}
\end{figure}
''')
    # Retain the validated quantitative reference-adoption discussion.
    old=(PAPER/'sections/07_penetration_results.tex').read_text()
    quantitative=old[old.index('At full ownership, MFG achieves'):]
    (PAPER/'sections/07_penetration_results.tex').write_text(r'''\clearpage
\subsection{Comparisons at Current PV Penetration}
\label{subsec:cost-recovery}
\label{subsec:net-demand-prices}

At 3.63\% population PV adoption, Figures~\ref{fig:penetration-demand}
and~\ref{fig:penetration-prices} compare all methods over 10\%, 25\%,
50\%, 75\% and 100\% battery ownership among PV owners. Capacities are
matched at each share. ToU tariff transitions produce sharp collective
demand changes; MFG, VPP and common-cost BESS spread operation differently.

\begin{figure}[H]\centering
\includegraphics[width=.95\linewidth]{results_study/04_current_net_demand.pdf}
\caption{Five-minute mean net demand at current PV adoption. Panels
identify methods and colors identify battery ownership among PV owners;
dashed lines show the common no-battery demand. All panels share axes.
Positive values are net imports.}
\label{fig:penetration-demand}
\end{figure}

\begin{figure}[H]\centering
\includegraphics[width=.95\linewidth]{results_study/05_current_prices.pdf}
\caption{Operator marginal prices at the demands in
Figure~\ref{fig:penetration-demand}, with matching panels and colors.
These are MFG and VPP settlement prices. ToU households face their
prescribed tariff; BESS and BMP operator prices are evaluated ex post.
The VPP optimization signal differs from its settlement price. Dashed
lines show the no-battery operator price.}
\label{fig:penetration-prices}
\end{figure}

\clearpage
Figure~\ref{fig:penetration-cost-recovery} summarizes operating cost and
duck-curve attenuation. Common cost includes thermal generation, hydro
utilization, water opportunity cost and battery wear. Settlement payments,
household exchange penalties, dispatch regularization and investment are
excluded. Recovery is zero without batteries and 100\% at the reference
full-ownership BMP shape benchmark. Negative recovery means worse combined
flatness and five-minute ramps than without storage.
Appendix~\ref{subsec:shape-reporting} defines the score.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{results_study/06_cost_recovery.pdf}
\caption{Common operating cost versus duck-curve recovery at current PV
adoption. Colors identify methods and markers identify battery ownership
among PV owners. Lower cost and higher recovery are preferable. BESS
minimizes common cost, VPP minimizes aggregate private cost and BMP
targets demand shape; capacities are matched at each ownership share.}
\label{fig:penetration-cost-recovery}
\end{figure}

'''+quantitative)
    recovery=[value(s,'mfg')['recovery_percent'] for s in SOLARS]
    saving=[value(s,'mfg')['cost_saving_percent'] for s in SOLARS]
    summary=(f"At 25\\% battery ownership, MFG recovery is {recovery[0]:.1f}\\%, {recovery[1]:.1f}\\%,\n"
        f"{recovery[2]:.1f}\\% and {recovery[3]:.1f}\\% at the four increasing PV shares.\n"
        f"Its corresponding common-cost savings are {saving[0]:.2f}\\%, {saving[1]:.2f}\\%,\n"
        f"{saving[2]:.2f}\\% and {saving[3]:.2f}\\%.\n")
    first_nonnegative={s:next((p for p in MFG_OWNERSHIP if value(s,'mfg',p)['minimum_control_load']>=-1e-9),None)
                       for s in [.075,.10]}
    if all(p is not None for p in first_nonnegative.values()):
        summary+=(f"\nAmong tested fractions, the first MFG cases with nonnegative residential\n"
        f"exchange on the control grid occur at {first_nonnegative[.075]}\\% ownership for 7.5\\% PV\n"
        f"and {first_nonnegative[.10]}\\% for 10\\% PV. At 10\\% PV, the five-minute minimum\n"
        f"is ${value(.10,'mfg',75)['minimum_load']:.4f}$ kW/household at 75\\% ownership and\n"
        f"${value(.10,'mfg',100)['minimum_load']:.4f}$ at full ownership. These are sampled\n"
        f"ownership comparisons, not exact adoption thresholds. Negative exchange\n"
        f"denotes residential exports; the fixed background load remains\n"
        f"in the operator balance.\n")
    else:
        summary+='\nResidential exports remain at one or more tested PV shares even at high\nownership. The storage response follows both the equilibrium price and\nthe quadratic exchange preference; nonnegative exchange is not imposed.\n'
    (PAPER/'sections/07_pv_growth_results.tex').write_text(r'''\clearpage
\subsection{Scenarios with Increasing PV Penetration}
\label{subsec:pv-growth-results}

We increase population PV adoption through 3.63\%, 5\%, 7.5\% and 10\%.
Figure~\ref{fig:pv-growth-demand} compares no-battery demand with MFG at
5\%, 15\%, 25\%, 50\% and 100\% battery ownership among PV owners,
extending the former 25\% cap. Per-owner sizing and the population demand
law are unchanged. The 7.5\% PV cases are solved directly with the same
grids, operator and convergence requirements. A 75\% ownership case is
also checked to locate the disappearance of residential exports.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{results_study/07_pv_growth.pdf}
\caption{Net demand with increasing PV adoption. Each panel fixes the
share of all households with PV; curves give no-battery demand and MFG
at 5\%, 15\%, 25\%, 50\% and 100\% battery ownership among PV owners.
Shared axes show
exact five-minute population averages, positive for imports and negative
for exports. Per-owner battery sizing is fixed.}
\label{fig:pv-growth-demand}
\end{figure}

Table~\ref{tab:pv-growth-capped-results} compares all methods at
25\% ownership. Recovery is normalized separately by each PV share's
no-battery case and BMP at 25\% ownership. This differs from the
full-ownership normalization of the current-PV comparison; the table
therefore includes absolute maximum ramps as well as common cost and
cost savings. Additional PV at a fixed ownership fraction also increases
the population's total storage capacity. Preference coefficients retain
their reference-PV values at each ownership fraction.

\input{tables/pv_growth_capped_results}

'''+summary+r'''
These are conditional outcomes for the calibrated Brazilian day and
generation fleet. The operating constraints, regional background and
population demand law are retained; adoption is prescribed and neither
investment costs nor the adoption response to subsidies are estimated.
''')
    appendix=PAPER/'sections/appendix_additional_results.tex';text=appendix.read_text()
    if '\\subsection{Demand and Settlement-Price Trajectories}' in text:
        start=text.index('\\clearpage\n\\subsection{Demand and Settlement-Price Trajectories}')
        stop=text.index('\\input{sections/07_mechanism_results}',start)
        text=text[:start]+r'''
The demand and settlement-price trajectories are reported in the main
results, Figures~\ref{fig:penetration-demand} and~\ref{fig:penetration-prices}.

'''+text[stop:]
    # Historical broader-ownership diagnostics remain explicitly separated.
    text=text.replace('These diagnostics complement Figure~\\ref{fig:adoption-comparison}. The',
        'The following historical sensitivity checks use 50\\% and 100\\% battery\nownership, outside the capped PV-growth study in the main results. The')
    text=text.replace(r'\label{fig:pv-growth-demand}',r'\label{fig:pv-growth-demand-historical}')
    text=text.replace('The following historical sensitivity checks use 50\\% and 100\\% battery\nownership, outside the capped PV-growth study in the main results. The',
        'These supporting diagnostics use the earlier three-share PV grid and\n50\\% and 100\\% battery ownership. The main results add 7.5\\% PV. The')
    appendix.write_text(text)
    update_design(validation)
    def flatten(path):return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    (ROOT/'exports/overleaf/main.tex').write_text('% Generated from canonical paper/main.tex.\n'+flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    shutil.copyfile(PAPER/'references.bib',ROOT/'exports/overleaf/references.bib')
    before=json.loads((STUDY/'before_hashes.json').read_text())
    protected=['main.tex','sections/01_introduction.tex','sections/03_models.tex','sections/04_theoretical_guarantees.tex',
        'sections/05_numerical_methods.tex','sections/06_calibration.tex','sections/08_conclusion.tex','sections/appendix_theory.tex']
    if globals().get('ALLOW_CALIBRATION_REVISION',False):protected.remove('sections/06_calibration.tex')
    for name in protected:
        path=PAPER/name;assert hashlib.sha256(path.read_bytes()).hexdigest()==before[str(path.relative_to(ROOT))],name
    main_results='\n'.join((PAPER/'sections'/name).read_text() for name in
        ['07_operation_results.tex','07_penetration_results.tex','07_pv_growth_results.tex'])
    assert main_results.count(r'\begin{figure}')==7
    assert main_results.count(r'\subsection{')==3
    flattened=flatten(PAPER/'main.tex')
    labels=re.findall(r'\\label\{([^}]+)\}',flattened)
    assert len(labels)==len(set(labels)),'Duplicate manuscript labels'
    (STUDY/'publication.json').write_text(json.dumps(dict(passed=True,main_figures=7,
        subsections=['Model Exploration','Comparisons at Current PV Penetration','Scenarios with Increasing PV Penetration'],
        results_table='pv_growth_capped_results',protected_sources_unchanged=len(protected)),indent=2))
    print('Published seven figures, the extended ownership sweep and the 25%-ownership table.')


def update_design(validation):
    path=PAPER/'sections/appendix_simulation_design.tex';text=path.read_text()
    marker='% BEGIN CAPPED RESULTS STUDY'
    if marker in text:text=re.sub(r'% BEGIN CAPPED RESULTS STUDY[\s\S]*?% END CAPPED RESULTS STUDY\s*','',text)
    extra=r'''
% BEGIN CAPPED RESULTS STUDY
\subsection{PV-Growth and Battery-Ownership Study}
\label{app:capped-pv-growth}

PV shares are $s\in\{0.03628367,0.05,0.075,0.10\}$.
The demand plots use battery ownership among PV owners at
$f\in\{0.05,0.15,0.25,0.50,1.00\}$; $f=0.75$ is an additional MFG
diagnostic. This extends the former 25\% cap. The results table compares
ToU, MFG, VPP, common-cost BESS and BMP at $f=0.25$.
The current-PV comparison retains its original ownership sweep.
The population demand marginal, fixed reference
background and per-owner sizing remain unchanged. Conditional initial
laws use the proportional-fitting construction in
Appendix~\ref{app:pv-growth-design}. The household exchange scale remains
$\chi_f=0.16/(0.0362836702330571f)$, independent of the scenario's PV share.

The new 7.5\% case is solved directly. MFG requires an actual price
residual below $10^{-6}$ and a fresh-HJB gap below $10^{-8}$; VPP retains
its fresh-HJB, repriced-perturbation and aggregate-bill derivative checks;
BESS retains its physical-cost derivative and linear-storage gap checks.
The original state and control grids, operator smoothing and five-minute
reporting are unchanged. No PV-curtailment or generation-floor modification
is introduced into these cases.

Recovery in the growth table uses the 25\% benchmark
\[
\mathcal R_{s,25}(Q)=100\frac{S_s(A_s)-S_s(Q)}
 {S_s(A_s)-S_s(Q^{\rm BMP}_{s,25\%})}.
\]
The no-battery mean and initial predecessor in $S_s$ are evaluated at
that PV share. This benchmark is fixed at the table's comparison share.
The reference-PV trade-off figure retains its original full-ownership
normalization, so these percentages have different denominators.

The runner is \path{run_results_study.py}; analysis uses
\path{analyze_results_study.py} and publication uses
\path{publish_results_study.py}. These scripts reside in the
\path{ons_operator_production/} subdirectory of \path{model_extensions/}.
Inputs, source hashes,
trajectories and certificates are retained under
\path{results/simulations/} in \path{results_restructure_20261109/}.
The combined validation covers 64 method records and 32 optimizer
certificates. Each saved trajectory passes storage, population accounting
and operator checks; physical dispatch costs are independently reconstructed.
% END CAPPED RESULTS STUDY

'''
    old_heading=r'\subsection{PV-Adoption Scenarios}'
    supporting_heading=r'\subsection{Supporting Broad-Ownership PV Scenarios}'
    heading=old_heading if old_heading in text else supporting_heading
    assert heading in text,'Missing supporting PV design insertion point'
    text=text.replace(heading,extra+supporting_heading)
    text=text.replace(r'\subsection{Australia-Inspired Adoption Screen}',r'\subsection{Separate High-PV Feasibility Diagnostic}')
    path.write_text(text)
    path=PAPER/'sections/appendix_results_validation.tex';text=path.read_text()
    text=text.replace('The PV-adoption study contains 15 MFG cases',
                      'The earlier broad-ownership PV sensitivity contains 15 MFG cases')
    text=text.replace('The combined comparison has 90 records',
                      'The earlier expanded comparison has 90 records')
    text=re.sub(r'% BEGIN CAPPED VALIDATION[\s\S]*?% END CAPPED VALIDATION\s*','',text)
    def sci(x):
        mantissa,exponent=f'{x:.2e}'.split('e')
        return mantissa+r'\times10^{'+str(int(exponent))+'}'
    text+='\n'+r'''% BEGIN CAPPED VALIDATION
\paragraph{Extended PV-growth study.}
The revised study validates 64 method records and 32 optimizer certificates,
including the directly solved 7.5\% PV comparison and MFG cases at 5\%,
15\%, 25\%, 50\%, 75\% and 100\% conditional ownership. The largest MFG price residual is
'''+f"${sci(validation['max_mfg_price_residual'])}$ R\\$/kWh; the largest fresh-HJB gap is\n"+f"${sci(validation['max_mfg_gap'])}$ R\\$/household/day.\n"+r'''The largest VPP first-order gap and BESS linear-storage gap are
'''+f"${sci(validation['max_vpp_gap'])}$ and ${sci(validation['max_bess_gap'])}$, respectively.\n"+r'''All stored policies pass physical storage checks. Regional dispatch,
hourly ramps, reserve headroom, interchanges and reservoirs are checked
independently from saved trajectories, and physical costs are reconstructed.
The sampled household shares the same exogenous demand and PV across
incentives; its physical SOC is replayed separately from the population
adjoint distribution. These checks retain the original model and stopping
requirements and do not establish global VPP or BESS optimality.
% END CAPPED VALIDATION
'''
    path.write_text(text)


if __name__=='__main__':main()
