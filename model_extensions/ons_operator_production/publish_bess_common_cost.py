"""Publish only the BESS common-cost revision; preserve every other method."""
from bess_common_cost import *
import re,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import COL,LAB
from plot_cost import plot_cost

PAPER=ROOT/'paper'

def read(path):return list(csv.DictReader(path.open()))

def write_section(name,old,new):
    path=PAPER/'sections'/name
    text=path.read_text()
    if old in text:text=text.replace(old,new)
    else:assert new in text,('Unexpected source',name,old[:70])
    path.write_text(text)

def main():
    before=json.loads((REV/'before_hashes.json').read_text())
    numerical={p:json.loads((REV/f'pvowner{p}pct/certificate.json').read_text()) for p in PCTS}
    assert all(c['passed'] for c in numerical.values())
    for name,sha in before.items():
        if name.startswith('results/'):
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,('Changed non-BESS result',name)
    rows=json.loads((OUT/'sweep_summary.json').read_text())
    base=next(r for r in rows if r['method']=='baseline')
    bmp=next(r for r in rows if r['method']=='bmp' and r['penetration_percent']==100)
    for pct in PCTS:
        folder=REV/f'pvowner{pct}pct'
        trajectory=np.genfromtxt(folder/'trajectory.csv',delimiter=',',names=True)
        baseline=np.genfromtxt(OUT/f'pvowner{pct}pct/baseline/trajectory.csv',delimiter=',',names=True)
        saved=np.load(folder/'solution.npz')
        meta=read(folder/'summary.csv')[0]
        assert len(trajectory)==1000 and max(abs(trajectory['hour']-np.arange(1000)*.024))<1e-11
        assert max(abs(trajectory['Q']-baseline['Q']-trajectory['power']))<1e-10
        assert max(abs(average(trajectory['Q'],trajectory['hour'])-saved['q']))<1e-10
        assert max(abs(trajectory['B_end']-trajectory['B_start']-.024*trajectory['power']))<1e-8
        assert abs(float(meta['throughput_cost'])-.003*.024*sum(abs(trajectory['power'])))<1e-10
        for method in ['mfg','vpp']:
            reference=next(r for r in rows if r['method']==method and r['penetration_percent']==pct)
            assert abs(float(meta['capacity_kwh'])-reference['capacity_kwh'])<1e-12
            assert abs(float(meta['power_kw'])-reference['power_kw'])<1e-12
            assert float(meta['common_cost'])<=reference['common_cost']+1e-8
    for i,row in enumerate(rows):
        if row['method']!='bess':continue
        pct=int(row['penetration_percent'])
        new={k:float(v) if k!='method' else v for k,v in read(REV/f'pvowner{pct}pct/summary.csv')[0].items()}
        new['recovery_percent']=100*(base['shape_stress']-new['shape_stress'])/(base['shape_stress']-bmp['shape_stress'])
        new['cost_saving_percent']=100*(base['common_cost']-new['common_cost'])/base['common_cost']
        new['converged']=True;rows[i]=new
    savecsv(REV/'comparison.csv',[dict(penetration=p,**{m+'_'+field:next(r for r in rows if r['method']==m and r['penetration_percent']==p)[field] for m in ['mfg','vpp','bess'] for field in ['common_cost','recovery_percent']}) for p in PCTS])
    (REV/'sweep_summary.json').write_text(json.dumps(rows,indent=2))
    figs=REV/'figures';figs.mkdir(exist_ok=True)
    plot_cost(rows,figs,COL,LAB,figsize=(8.3,3.55),compact_legend=True)
    plt.rcParams.update({'font.size':10,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    shades=plt.cm.viridis(np.linspace(.05,.85,5));hours=np.arange(288)/12
    for field,ylabel,name in [('Q','Net demand (kW / household)','net_load_trajectories'),('price','Operator price (R$ / kWh)','price_trajectories')]:
        fig,axs=plt.subplots(2,3,figsize=(8.3,3.65),sharex=True,sharey=True,layout='constrained')
        filename='trajectory.csv' if field=='Q' else 'dispatch.csv'
        b=np.genfromtxt(OUT/'pvowner10pct/baseline'/filename,delimiter=',',names=True)
        bv=average(b[field],b['hour']) if field=='Q' else b[field]
        for ax,method in zip(axs.flat,['tou','mfg','vpp','bess','bmp']):
            for pct,color in zip(PCTS,shades):
                origin=(REV/f'pvowner{pct}pct') if method=='bess' else (OUT/f'pvowner{pct}pct'/method)
                d=np.genfromtxt(origin/filename,delimiter=',',names=True)
                value=average(d[field],d['hour']) if field=='Q' else d[field]
                ax.plot(hours,value,color=color,lw=1.3,label=f'{pct}%')
            ax.plot(hours,bv,color='.4',ls='--',lw=1,label='No battery')
            ax.set(title=LAB[method],xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.18)
        axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center',title='PV owners with batteries',frameon=False,fontsize=8,title_fontsize=8)
        if field=='Q':axs[0,0].set_ylim(bottom=min(0,axs[0,0].get_ylim()[0]))
        fig.supxlabel('Hour',fontsize=10);fig.supylabel(ylabel,fontsize=10)
        for ext in ['pdf','png']:fig.savefig(figs/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    for name in ['cost_vs_recovery','net_load_trajectories','price_trajectories']:
        shutil.copyfile(figs/(name+'.pdf'),PAPER/'figures/operator_penetration'/(name+'.pdf'))

    # BESS definition: all non-BESS scenario prose remains byte-for-byte intact.
    write_section('02_scenarios.tex',
        'It retains price-taking control and endogenous price coupling, using a\none-state HJB.',
        'It minimizes the common physical operating cost plus battery wear,\nevaluated through the same regularized operator dispatch as the other cases.')
    path=PAPER/'sections/02_scenarios.tex';text=path.read_text()
    marker='The subscript \\(B\\) identifies the central-storage response.'
    start=text.index(marker) if marker in text else text.index('For matched comparisons, set',text.index('\\label{subsec:bess-model}'))
    end=text.index('\\subsection{Benchmark Planner (BMP)}',start)
    text=text[:start]+r'''For matched comparisons, set
\(E_B=\sum_k\pi_kE_k\) and \(P_B=\sum_k\pi_kP_k\), in per-household units.
Initial storage is zero, efficiency is one, and terminal storage is free
within its bounds with zero terminal value, as for household storage.

Let \(x_\varepsilon[Q]\) be the unchanged regularized regional dispatch
at the load induced by \(Q\), and let \(C_{\rm phys}\) be its thermal,
hydro-utilization and water opportunity cost per population household.
The BESS schedule solves
\[
 \min_{v}\;C_{\rm phys}\!\left(x_\varepsilon[Q_B^v]\right)
          +c_B\int_0^T|\psi_B(S_t,v_t)|\,\mathrm dt,
 \qquad c_B=0.003\ \mathrm{R\$/kWh},
\]
subject to the storage dynamics and energy and power bounds above.
This is the common operating cost reported in the results. Settlement
bills, household exchange penalties and a separate quadratic command
penalty do not enter this objective. Dispatch entropy and barriers remain
unchanged in the operator response but are excluded from physical cost.
Prices are evaluated at the resulting demand rather than used as a
price-taking storage objective. BESS and BMP use the same central asset
with different objectives; BMP additionally requires zero terminal storage.

'''+text[end:];path.write_text(text)

    write_section('05_numerical_methods.tex',
        '$r=\\mathcal R[Q^r]$; BESS substitutes its central-storage response.',
        '$r=\\mathcal R[Q^r]$.')
    write_section('05_numerical_methods.tex',
        'checked. MFG and BESS require actual price residuals below',
        'checked. MFG requires actual price residuals below')
    write_section('05_numerical_methods.tex',
        r'''The operator-coupled BESS uses a fresh one-state HJB at each price trial,
minimizing continuous commands on each linear continuation-value segment.
Its forward law uses the transpose of the same interpolation transitions.''',
        r'''BESS minimizes common cost over continuous storage schedules on the
shared control grid, with linear dynamics and energy and power bounds.
Each trial demand is passed through the unchanged regularized dispatch.
Implicit differentiation of its KKT system gives the physical-cost gradient
\[
 \nabla_q C_{\rm phys}(x_\varepsilon(q))
 =D^T(AH^{-1}A^T)^{-1}AH^{-1}\nabla_x C_{\rm phys}.
\]
Sequential quadratic models and a cost line search update the schedule;
absolute-power variables represent the common throughput cost. A separate
linear storage oracle minimizes the final objective's linearization over
the full feasible storage set. Its gap must be below $10^{-8}$
R\$/household/day. This certifies finite-grid first-order stationarity,
not global optimality of the composed physical-cost objective.
Physical-cost derivatives are also checked by centered demand perturbations.''')
    write_section('03_operator_dispatch.tex','For the common MFG, VPP and BESS coupling, evaluate','For MFG, VPP and BESS, evaluate')
    write_section('appendix_simulation_design.tex',
        'and 141 demand nodes for battery-owning households. Central BESS uses the\nsame control time grid and 141 storage nodes.',
        'and 141 demand nodes for battery-owning households. Central BESS uses\ncontinuous energy and power variables on the same control time grid;\nno storage-state interpolation is required.')
    write_section('appendix_simulation_design.tex',
        'uncontrolled types have $\\gamma_k=0$. The central control weight is 0.16 and\nthe common throughput cost is 0.003 R\\$/kWh. Initial storage and terminal\nvalue are zero; only BMP has a hard zero terminal storage constraint.',
        'uncontrolled types have $\\gamma_k=0$. BESS has no separate command penalty;\nthe common throughput cost is 0.003 R\\$/kWh. Initial storage and terminal\nvalue are zero; only BMP has a hard zero terminal storage constraint.\nThe BESS-only common-cost revision is run with\n\\path{model_extensions/ons_operator_production/bess_common_cost.py};\nall other reference-adoption trajectories are reused without alteration.')

    # Add a short matched-capacity comparison to the existing main result.
    full=next(r for r in rows if r['method']=='bess' and r['penetration_percent']==100)
    new=r'''BESS minimizes the same common cost with matched energy and power.
Its cost is below MFG and VPP at all tested ownership shares
(Table~\ref{tab:bess-common-cost}).
'''+f"At full ownership its cost is {full['common_cost']:.4f} R\\$/household/day\nand its recovery is {full['recovery_percent']:.1f}\\%. "+r'''Its cost objective contains
no shape term; VPP retains its aggregate-bill and household-penalty objective.
Lower cost therefore need not imply greater duck-curve recovery.

\input{tables/bess_common_cost_comparison}

'''
    path=PAPER/'sections/07_penetration_results.tex';text=path.read_text()
    if '\\input{tables/bess_common_cost_comparison}' not in text:text=text.replace('\\clearpage',new+'\\clearpage',1)
    else:
        begin=text.index('BESS minimizes')
        end=text.index('\\clearpage',begin)
        text=text[:begin]+new+text[end:]
    old_caption='prices are evaluated ex post. Dashed lines show the no-battery price.'
    new_caption='prices are evaluated ex post. BESS prices are also evaluated ex post.\nDashed lines show the no-battery price.'
    text=text.replace(old_caption,new_caption)
    path.write_text(text)
    table=[r'\begin{table}[!htbp]\centering\small',r'\begin{tabular}{rrrrrrr}',r'\toprule',
        r'Battery & \multicolumn{3}{c}{Common cost (R\$/household/day)} & \multicolumn{3}{c}{Recovery (\%)}\\',
        r'ownership & MFG & VPP & BESS & MFG & VPP & BESS\\',r'\midrule']
    for p in PCTS:
        rs={m:next(r for r in rows if r['method']==m and r['penetration_percent']==p) for m in ['mfg','vpp','bess']}
        table.append(f"{p}\\% & "+' & '.join(f"{rs[m]['common_cost']:.4f}" for m in rs)+' & '+' & '.join(f"{rs[m]['recovery_percent']:.1f}" for m in rs)+r'\\')
    table += [r'\bottomrule',r'\end{tabular}',r'\caption{Matched-capacity storage at 3.63\% PV adoption. Ownership is',r'the share of PV owners with batteries. Only BESS is reoptimized for common',r'operating cost; MFG and VPP retain their original objectives and solutions.',r'All shape measures use the same five-minute net-demand averages.}',r'\label{tab:bess-common-cost}',r'\end{table}']
    (PAPER/'tables/bess_common_cost_comparison.tex').write_text('\n'.join(table)+'\n')

    # Replace only the BESS row in the same-demand LP table.
    lpnew=json.loads((REV/'pvowner100pct/same_demand_lp.json').read_text())
    path=PAPER/'tables/regularization_lp_comparison.tex';text=path.read_text()
    line=rf"BESS & {lpnew['lp_cost']:.5f} & {lpnew['smooth_physical_cost']:.5f} & {lpnew['signed_cost_difference_pct']:+.5f}\\"
    text=re.sub(r'^BESS & .*$',lambda m:line,text,flags=re.M);path.write_text(text)
    checks=read(OUT/'same_demand_lp.csv')
    checks=[r for r in checks if r['method']!='bess']+[json.loads((REV/f'pvowner{p}pct/same_demand_lp.json').read_text()) for p in PCTS]
    savecsv(REV/'same_demand_lp.csv',checks)
    path=PAPER/'sections/appendix_results_validation.tex';text=path.read_text()
    text=text.replace('All reference-adoption MFG and BESS cases finish','All reference-adoption MFG cases finish')
    if 'BESS common-cost solves' not in text:
        text=text.replace('Power balance and storage accounting',r'''BESS common-cost solves use the same operator settings and all five matched
capacity levels. Their independent linear-storage first-order gaps are
below $10^{-8}$ R\$/household/day, and centered finite differences verify
the physical-cost derivative. These are stationarity checks, not global
optimality certificates. All non-BESS schedules and costs are unchanged.
Power balance and storage accounting''')
    text=re.sub(r'The largest mean price discrepancy is [0-9.]+',f"The largest mean price discrepancy is {max(float(r['price_mae']) for r in checks):.6f}",text)
    text=re.sub(r'largest pointwise discrepancy is\s*[0-9.]+',f"largest pointwise discrepancy is\n{max(float(r['price_max_error']) for r in checks):.6f}",text)
    text=re.sub(r'difference is [0-9.]+',f"difference is {max(abs(float(r['signed_cost_difference_pct'])) for r in checks):.5f}",text)
    path.write_text(text)

    def flatten(path):return re.sub(r'\\input\{([^}]+)\}',lambda m:flatten(PAPER/(m[1]+'.tex')),path.read_text())
    (ROOT/'exports/overleaf/main.tex').write_text('% Generated from canonical paper/main.tex.\n'+flatten(PAPER/'main.tex').replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    changed=[name for name,sha in before.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    allowed=['02_scenarios.tex','03_operator_dispatch.tex','05_numerical_methods.tex','07_penetration_results.tex','appendix_simulation_design.tex','appendix_results_validation.tex','regularization_lp_comparison.tex','cost_vs_recovery.pdf','net_load_trajectories.pdf','price_trajectories.pdf']
    assert all(Path(name).name in allowed for name in changed),changed
    validation=dict(passed=True,changed_existing_files=changed,all_non_bess_results_unchanged=True,cases=5,maximum_linear_oracle_gap=max(c['linear_oracle_gap'] for c in numerical.values()),maximum_storage_error=max(c['storage_error'] for c in numerical.values()),maximum_physical_derivative_error=max(c['derivative_absolute_error'] for c in numerical.values()),maximum_operator_balance=max(c['operator_balance'] for c in numerical.values()),maximum_operator_stationarity=max(c['operator_stationarity'] for c in numerical.values()),reporting_minutes=5,operator_steps=288,control_steps=1000)
    (REV/'validation.json').write_text(json.dumps(validation,indent=2))
    source=REV/'source_snapshot';source.mkdir(exist_ok=True)
    for name in ['bess_common_cost.py','publish_bess_common_cost.py','smooth_dispatch.py','reporting.py','settings.py','plot_cost.py','BESS_COMMON_COST.md']:
        shutil.copyfile(HERE/name,source/name)
    (REV/'source_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},indent=2))
    print(json.dumps(validation,indent=2))
    print((REV/'comparison.csv').read_text())

if __name__=='__main__':main()
