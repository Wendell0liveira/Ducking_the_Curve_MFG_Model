"""Publish the Australia-inspired second Results subsection from checked data."""
from australia_adoption import *
import re, shutil, zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from analyze import COL, LAB

PAPER = ROOT/'paper'
FIGS = STUDY/'figures'
ADOPTION = ROOT/'results/simulations/adoption_comparison_20261108'


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(FIGS/(name+'.'+ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
    dest = PAPER/'figures/australia_adoption'
    dest.mkdir(exist_ok=True)
    shutil.copyfile(FIGS/(name+'.pdf'), dest/(name+'.pdf'))


def figures(rows, data):
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42})
    op = core.Operator(n=288, blocks=800, regional=True, ramp_mode='hourly_average')
    reference = np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv', delimiter=',')
    fig, axes = plt.subplots(1,2,figsize=(10.5,4),gridspec_kw={'width_ratios':[1.1,1]})
    for share, color in zip(PV_SHARES,['#555555','#176b9b','#119986','#c48518','#ba4355']):
        q=np.load(STUDY/f'pv{100*share:.6g}_pvowner0.npz')['baseline']
        load=op.household_load(q,reference).sum(axis=0)
        label=f'{100*share:.2f}%' if share==REFERENCE_SHARE else f'{100*share:.0f}%'
        axes[0].plot(op.centers,load,label=label,color=color,lw=1.7)
    axes[0].axhline(0,color='.3',lw=.7)
    axes[0].set(xlabel='Hour',ylabel='System requirement before batteries (GW)',
                title='(a) Increasing rooftop PV',xticks=[0,6,12,18,24],xlim=(0,24))
    axes[0].legend(title='PV households',frameon=False,ncol=2,fontsize=8,title_fontsize=8)
    axes[0].grid(alpha=.15)
    matrix=np.zeros((len(BATTERY_OWNERSHIP),len(PV_SHARES)))
    for row in rows:
        j=PV_SHARES.index(row['pv_share'])
        i=int(np.argmin(abs(np.array(BATTERY_OWNERSHIP)-row['battery_conditional_share'])))
        matrix[i,j]=int(not row['feasible'])
        label='Yes' if row['feasible'] else f"No\n{row['absorption_diagnostic']['extra_absorption_gwh']:.1f}"
        axes[1].text(j,i,label,ha='center',va='center',fontsize=8.5,color='#183c40')
    axes[1].imshow(matrix,cmap=ListedColormap(['#c9e5df','#f1d0b5']),vmin=0,vmax=1,
                   aspect='auto',interpolation='nearest')
    axes[1].set(xticks=np.arange(len(PV_SHARES)),xticklabels=['3.63','10','20','30','40'],
                yticks=np.arange(len(BATTERY_OWNERSHIP)),yticklabels=['0','2.5','5','10','15'],
                xlabel='All households with PV (%)',ylabel='PV owners with batteries (%)',
                title='(b) Feasible without extra absorption?')
    axes[1].set_xticks(np.arange(-.5,len(PV_SHARES),1),minor=True)
    axes[1].set_yticks(np.arange(-.5,len(BATTERY_OWNERSHIP),1),minor=True)
    axes[1].grid(which='minor',color='white',lw=2);axes[1].tick_params(which='minor',length=0)
    axes[1].text(.5,-.23,'No: minimum extra absorption (GWh/day)',transform=axes[1].transAxes,
                 ha='center',fontsize=8)
    fig.subplots_adjust(wspace=.37,bottom=.23)
    save(fig,'feasibility')
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.6),layout='constrained')
    solars=[REFERENCE_SHARE,.05,.10]
    width=.19
    for k,method in enumerate(['tou','mfg','vpp','bess']):
        values=[next(r for r in data if r['pv_share']==s and r['method']==method and r['battery_ownership']==10)
                for s in solars]
        x=np.arange(3)+(k-1.5)*width
        for ax,key in zip(axes,['cost_saving_percent','recovery_percent']):
            ax.bar(x,[r[key] for r in values],width=width,color=COL[method],label=LAB[method])
            ax.set_xticks(range(3),['3.63','5','10']);ax.set_xlabel('All households with PV (%)')
            ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    axes[0].set(ylabel='Common-cost saving (%)',title='(a) Operating-cost savings')
    axes[1].set(ylabel='Duck-curve recovery (%)',title='(b) Shape recovery')
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,'low_ownership_comparison')


def main():
    check=json.loads((STUDY/'independent_validation.json').read_text())
    previous=json.loads((ADOPTION/'validation.json').read_text())
    assert check['passed'] and check['cases']==25 and previous['passed']
    rows=json.loads((STUDY/'screen.json').read_text())
    data=json.loads((ADOPTION/'summary.json').read_text())
    archive=STUDY/'before_paper.zip'
    if not archive.exists():
        original=ROOT/'results/simulations/australia_adoption_20261109/before_paper.zip'
        if original.exists():shutil.copyfile(original,archive)
        else:
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
                for p in PAPER.rglob('*'):
                    if p.is_file() and p.suffix in ['.tex','.bib','.pdf']:z.write(p,p.relative_to(ROOT))
    figures(rows,data)
    benchmark=next(r for r in rows if r['pv_share']==.4 and abs(r['battery_conditional_share']-.15)<1e-12)
    surplus=benchmark['absorption_diagnostic']['extra_absorption_gwh']
    twenty=[r for r in rows if r['pv_share']==.2 and r['feasible']]
    assert len(twenty)==1 and abs(twenty[0]['battery_conditional_share']-.15)<1e-12
    (PAPER/'sections/07_results.tex').write_text(r'''\clearpage
\section{Results}
\label{sec:results}

We first illustrate how operating incentives change battery use, then
explore PV adoption up to 40\% of all households and battery ownership
up to 15\% of PV owners. We finally compare cost and duck-curve recovery
at reference PV adoption. The expanded exploration checks physical
feasibility under the calibrated Brazilian operating constraints before
extending the operating comparisons. Energy and power capacities are
matched across methods at each adoption level. All cases use 1,000 control
intervals and fixed five-minute reporting averages.
Appendix~\ref{sec:simulation-design} gives the design;
Appendix~\ref{sec:supporting-results} contains supporting comparisons.
\input{sections/07_operation_results}
\input{sections/07_pv_growth_results}
\input{sections/07_penetration_results}
''')
    text=r'''\clearpage
\subsection{Australia-Inspired PV and Battery Adoption}
\label{subsec:pv-growth-results}

Australia provides an observed high-adoption PV reference: the Australian
Government reports rooftop solar on over 40\% of households
\citep{australia2026yourhome}. We therefore explore PV shares up to 40\%
of all households and cap battery ownership at 15\% of PV owners.
Writing $s$ for population PV adoption and $f$ for conditional battery
ownership, the population battery share is $b=sf$. The upper benchmark
$(s,f)=(0.40,0.15)$ therefore has batteries in 6\% of all households.
The battery cap is a chosen exploratory limit. It has a different
denominator from Finder's June 2026 survey estimate of 16\% of all
respondents' homes having solar plus a battery \citep{finder2026energy}.
The scenarios retain Brazilian demand, PV system sizes and operator
conditions; they are not an Australian-system calibration or adoption forecast.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{australia_adoption/feasibility.pdf}
\caption{Adoption exploration on the calibrated Brazilian day. Left:
system requirement before battery operation. Right: feasibility under
ideal aggregate storage coordination at the original per-owner sizing.
PV adoption is a share of all households; battery ownership is a share
of PV owners. Infeasible cells give the minimum additional energy
absorption in GWh/day in a separate diagnostic optimization. The
diagnostic outlet is absent from the original operating model.}
\label{fig:australia-adoption-feasibility}
\end{figure}

Figure~\ref{fig:australia-adoption-feasibility} checks 25 combinations of
PV shares $3.63\%,10\%,20\%,30\%,40\%$ and conditional battery ownership
$0\%,2.5\%,5\%,10\%,15\%$. At 20\% PV, the 15\% conditional ownership
case is feasible, while all tested lower ownership shares are infeasible.
At 30\% and 40\% PV, every tested ownership share remains infeasible.
This is a physical constraint even for ideal coordination, independent
of tariff incentives. At 40\% PV and 15\% conditional battery ownership,
storage provides CAPACITY kWh and POWER kW per population household,
yet the diagnostic requires SURPLUS GWh of additional energy absorption
over the day. Extending operating-cost comparisons to this benchmark
requires an explicit surplus-energy treatment, such as curtailment,
flexible demand or changes to the generation fleet.

\clearpage
Figure~\ref{fig:adoption-comparison} retains the validated operating
comparisons at 10\% conditional battery ownership, which lies within the
new 15\% limit. Battery owners represent 0.36\%, 0.5\% and 1\% of all
households at the three respective PV shares. All four methods are
evaluated with matched storage at each PV share. These saved operating
results do not establish equilibrium or cost outcomes at 20--40\% PV;
the new high-adoption calculations are a physical feasibility screen.

\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{australia_adoption/low_ownership_comparison.pdf}
\caption{Validated operating outcomes at 10\% battery ownership among
PV owners, within the 15\% exploratory limit. Left: common-cost savings
against the corresponding no-battery baseline. Right: shape recovery,
normalized by each PV scenario's full-ownership BMP benchmark. That
normalizing benchmark is retained for comparability and lies outside
the new battery-ownership range. Investment and subsidy costs are excluded.}
\label{fig:adoption-comparison}
\end{figure}

These comparisons retain the original preference coefficients and
convergence checks. Recovery is normalized separately by PV scenario;
absolute ramps and net-demand trajectories are in
Appendix~\ref{subsec:adoption-diagnostics}. The broader ownership
sensitivities retained there and in the reference-adoption comparison
are separate from this 0--15\% exploration. Adoption is prescribed;
subsidy expenditure and the adoption response to a subsidy are not estimated.
'''
    for name,value in [('CAPACITY',f"{benchmark['capacity_kwh']:.3f}"),
                       ('POWER',f"{benchmark['power_kw']:.3f}"),('SURPLUS',f'{surplus:.1f}')]:
        text=text.replace(name,value)
    (PAPER/'sections/07_pv_growth_results.tex').write_text(text)
    path=PAPER/'sections/appendix_simulation_design.tex';design_text=path.read_text()
    design_text=re.sub(r'% BEGIN AUSTRALIA ADOPTION SCREEN[\s\S]*?% END AUSTRALIA ADOPTION SCREEN\s*','',design_text)
    extra=r'''
% BEGIN AUSTRALIA ADOPTION SCREEN
\subsection{Australia-Inspired Adoption Screen}
\label{app:australia-adoption-screen}

The physical screen uses population PV shares
$s\in\{0.03628367,0.10,0.20,0.30,0.40\}$ and conditional battery ownership
$f\in\{0,0.025,0.05,0.10,0.15\}$. All 25 combinations are admissible;
the population battery share is $b=sf\leq0.06$. The household adapter
generates each no-battery demand from the proportional-fitting law above.
Ideal aggregate storage has capacity $E=sf\sum_j\omega_j E_j$ and power
$P=sf\sum_j\omega_j P_j$, retaining the reference conditional PV mix
$\omega_j$, 1,000 storage intervals and exact averaging to 288 operator
intervals. Initial storage is zero and terminal storage is free.
Feasibility uses the original regional balance, availability, reserve,
interchange, reservoir and hourly ramp constraints. It optimizes neither
common cost nor private household objectives. Feasibility of this aggregate
relaxation does not establish an MFG equilibrium; infeasibility rules out
every method with the same storage and operating constraints.

For an infeasible case, a separate LP adds nonnegative regional absorption
$a_{rn}$ to balance and reserve demand, and minimizes
$\Delta t\sum_{r,n}a_{rn}$. This unbounded diagnostic outlet measures
additional energy absorption or supply reduction required under the
retained fleet and constraints. It is not limited by rooftop-PV availability
and does not implement a curtailment or export policy. Its daily energy
is minimized; its peak power is not. No diagnostic trajectory is used
to report common-cost savings or duck-curve recovery.

The runner \path{australia_adoption.py} and independent verifier
\path{verify_australia_adoption.py} are under
\path{model_extensions/ons_operator_production/}. The design, source
hashes, solver status, primal--dual gaps and complete witnesses are
under \path{results/simulations/} in the study directory
\path{australia_pvowner_adoption_20261109/}.
Independent reconstruction checks storage bounds, dynamics, regional
balances and all operator inequalities. Of the 25 cases, FEASIBLE are
feasible in the original model and INFEASIBLE are infeasible; every
separate diagnostic LP is feasible. Reconstructed balance and storage
errors are below $2\times10^{-7}$ GW and $2\times10^{-7}$ kWh, respectively.
The saved operating comparisons at 10\% conditional ownership retain
their original preference coefficients, convergence checks and trajectories.
% END AUSTRALIA ADOPTION SCREEN

'''.replace('INFEASIBLE',str(25-check['feasible_cases'])).replace('FEASIBLE',str(check['feasible_cases']))
    design_text=design_text.replace(r'\input{sections/appendix_results_validation}',extra+r'\input{sections/appendix_results_validation}')
    path.write_text(design_text)
    bib=PAPER/'references.bib';citations=bib.read_text()
    if '@misc{australia2026yourhome,' not in citations:
        citations+=r'''
@misc{australia2026yourhome,
 author = {{Australian Government}},
 title = {{Your Home: Renewable Energy}},
 year = {2026},
 howpublished = {\url{https://www.yourhome.gov.au/energy/renewable-energy}},
 note = {Reports rooftop PV on over 40 percent of households; accessed 2026-11-09}
}
@misc{finder2026energy,
 author = {Gabaji, Mariam},
 title = {{Finder 2026 Energy Report}},
 year = {2026},
 howpublished = {\url{https://www.finder.com.au/energy/finder-2026-energy-report}},
 note = {Updated 2026-10-07. June 2026 survey of 1,008 adults: 39 percent solar, including 16 percent solar plus battery, both among all respondents' homes; accessed 2026-11-09}
}
'''
        bib.write_text(citations)
    def flatten(path):
        return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    export=ROOT/'exports/overleaf'
    (export/'main.tex').write_text('% Generated from canonical paper/main.tex.\n'+flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    shutil.copyfile(bib,export/'references.bib')
    (STUDY/'README.md').write_text(f'''# Australia-inspired adoption pass

PV is measured across all households; battery ownership is measured among
PV owners, as explicitly chosen by the user. Upper limits are 40% PV and
15% conditional battery ownership, or 6% batteries across all households.

The Australian Government reports over 40% rooftop PV. The battery cap is
a chosen exploration limit; Finder's 16% solar-plus-battery survey statistic
uses all respondents' homes and has a different denominator. Source URLs
and exact interpretations are in design.json.

The 25-case screen retains the Brazilian calibrated day, fleet and storage
sizing. {check['feasible_cases']} cases are feasible. At 20% PV, only the
tested 15% conditional battery case is feasible. At 30%/40% PV all tested
ownership shares are infeasible. At 40% PV and 15% conditional ownership,
the minimum additional absorption is {surplus:.6f} GWh/day, even with ideal
coordination. The outlet has no technology or PV-availability bound and is
excluded from the original operating model. Its peak is not minimized.

The updated second Results subsection shows this screen and existing
operating outcomes at 10% conditional battery ownership, within the cap.
Original preference coefficients and trajectories are unchanged. Broader
historical ownership sensitivities are explicitly separate. No new MFG,
VPP or BESS operating-cost outcome is claimed at 20--40% PV. An explicit
surplus-energy treatment is required for those comparisons.

Reproduce from the project root:

```powershell
python model_extensions/ons_operator_production/australia_adoption.py
python model_extensions/ons_operator_production/verify_australia_adoption.py
python model_extensions/ons_operator_production/publish_australia_adoption.py
python model_extensions/ons_operator_production/build_paper.py
```

before_paper.zip preserves the original manuscript. screen.json records
all solver decisions; .npz files retain schedules. Independent physical
reconstruction and source checks are in independent_validation.json.
The earlier population-denominator draft is preserved separately in
../australia_adoption_20261109 and is superseded by this study.
''')
    print(json.dumps(dict(published=True,battery_denominator='PV-owning households',
                          benchmark_population_battery_share=.06,
                          benchmark_extra_absorption_gwh=surplus,figures=str(FIGS))))


if __name__=='__main__':main()
