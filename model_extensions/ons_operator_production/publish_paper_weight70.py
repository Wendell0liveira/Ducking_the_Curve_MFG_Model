"""Publish the November 15 paper from verified results and the canonical TeX sections."""
import csv
import json
import re
import shutil
import zipfile
import os
from pathlib import Path

from paper_weight70 import ROOT, STUDY, REFERENCE, REFERENCE_SHARE, MECH, SOLARS, PCTS, location, loadcsv, np
from reporting import average
from analyze import COL, LAB
from plot_cost import plot_cost
import publish_results_study as plots

PAPER = ROOT / 'paper'
FIGURES = PAPER / 'figures/results_study'
TABLES = PAPER / 'tables'
OVERLEAF = ROOT / 'exports/overleaf'


def adoption_profiles(rows):
    """Use common scales, colors and comparison shares on the two mechanism figures."""
    styles = {5: ('#78b7a3', '-'), 15: ('#008c73', '-'), 25: ('#1f4e79', '-.'),
              50: ('#b57900', '--'), 100: ('#7040a0', '-')}
    published = {(row['method'],row['pv_share'],row['battery_ownership']) for row in rows}
    for solar in SOLARS:
        assert all(("tou",solar,pct) in published for pct in (25,50,100)), solar
    charts = []
    limits = []
    for method, filename in [('mfg','07_pv_growth'), ('tou','08_tou_growth')]:
        fig, axes = plots.plt.subplots(2, 2, figsize=(8.2, 4.8), sharex=True, sharey=True, layout='constrained')
        for ax, solar in zip(axes.flat, SOLARS):
            baseline = loadcsv(location(solar, 25, 'baseline')/'trajectory.csv')
            times = np.arange(288)/12
            ax.plot(times, average(baseline['Q'], baseline['hour']), '--', color='.45', label='No battery')
            for pct, (color, style) in styles.items():
                if (method,solar,pct) in published:
                    trajectory = loadcsv(location(solar,pct,method)/'trajectory.csv')
                    ax.plot(times, average(trajectory['Q'],trajectory['hour']), color=color, ls=style,
                            lw=1.45, label=f'{pct}%')
            ax.axhline(0,color='.6',lw=.6)
            ax.set(title=f'{100*solar:.2f}% PV' if solar==REFERENCE_SHARE else f'{100*solar:g}% PV',
                   xlim=(0,24),xticks=[0,6,12,18,24])
            ax.grid(alpha=.15)
        limits.append(axes.flat[0].get_ylim())
        for ax in axes[-1]:ax.set_xlabel('Hour')
        fig.supylabel('Mean grid exchange (kW / household)', fontsize=10)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside lower center',
                   ncol=6, frameon=False, fontsize=8)
        charts.append((fig,axes,filename))
    for fig,axes,filename in charts:
        axes.flat[0].set_ylim(min(lo for lo,_ in limits),max(hi for _,hi in limits))
        plots.save(fig,filename)


def growth_tables(rows):
    for ownership,name,methods in [(25,'pv_growth_capped_results',['tou','mfg']),
                                    (100,'adoption_comparison_full_ownership',['tou','mfg','vpp','bess'])]:
        path=TABLES/(name+'.tex')
        head,body=path.read_text().split(r'\midrule',1)
        _,foot=body.split(r'\bottomrule',1)
        lines=[]
        for solar in SOLARS:
            subset={r['method']:r for r in rows if r['pv_share']==solar and r['battery_ownership']==ownership}
            available=[m for m in methods if m in subset]
            if not available:continue
            for idx,m in enumerate(available):
                r=subset[m]
                share=f'{100*solar:.2f}' if solar==REFERENCE_SHARE else f'{100*solar:g}'
                cells=[share+r'\%' if idx==0 else '',LAB[m],
                       f"{r['common_cost']:.4f}",f"{r['cost_saving_percent']:.2f}"]
                metric='recovery_percent' if ownership==25 else 'recovery_full_percent'
                recovery=r[metric]
                if recovery is None:
                    benchmark_path=STUDY/f'normalization/pv{100*solar:g}pct_ownership{ownership}/shape_benchmark.json'
                    if solar==.075 and ownership==100 and not benchmark_path.exists():
                        from prepare_pv75_full_ownership_bmp import main as prepare_benchmark
                        prepare_benchmark()
                    benchmark=json.loads(benchmark_path.read_text())
                    assert benchmark['regional_dispatch_feasible']
                    recovery=100*(benchmark['baseline_shape_stress']-r['shape_stress'])/(benchmark['baseline_shape_stress']-benchmark['bmp_shape_stress'])
                cells.append(f'{recovery:.1f}')
                if ownership==25:cells.append(f"{r['maximum_absolute_ramp']:.3f}")
                lines.append(' & '.join(cells)+r'\\')
            lines.append(r'\addlinespace')
        path.write_text(head+r'\midrule'+'\n'+'\n'.join(lines[:-1])+'\n'+r'\bottomrule'+foot)


def overleaf_package(validation, *, readme=None):
    def expand(path):
        return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(PAPER/(m[1]+'.tex')),path.read_text())
    tex=expand(PAPER/'main.tex')
    labels=re.findall(r'\\label\{([^}]+)\}',tex)
    refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',tex)
    assert len(labels)==len(set(labels)) and not set(refs)-set(labels),set(refs)-set(labels)
    OVERLEAF.mkdir(exist_ok=True)
    for name in ['arxiv.sty','references.bib']:
        shutil.copyfile(PAPER/name,OVERLEAF/name)
    (OVERLEAF/'main.tex').write_text(tex.replace(r'\graphicspath{{figures/}}',r'\graphicspath{{../../paper/figures/}}'))
    archive=OVERLEAF/'ducking_the_curve_weight70.zip'
    temp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('main.tex',tex)
        for name in ['arxiv.sty','references.bib']:z.write(PAPER/name,name)
        for name in set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex)):
            z.write(PAPER/'figures'/name,'figures/'+name)
        if readme is None:
            readme='Compile main.tex using pdfLaTeX and BibTeX. Results use the November 15 calibration.\n'
            if validation.get('new_pv_attachment'):
                readme+='Section 7.3 uses the November 26 new-PV battery attachment experiment.\n'
        z.writestr('README.md',readme)
        z.writestr('publication_manifest.json',json.dumps(validation,indent=2))
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(archive)


def main(*, publish_attachment=True, package=True, exchange_factor=.7):
    validation=json.loads((STUDY/'validation.json').read_text())
    assert validation['all_optimizer_targets_met'] and validation['weight_factor']==exchange_factor
    rows=json.loads((STUDY/'summary.json').read_text())
    plots.OUT,plots.MECHANISMS,plots.STUDY=REFERENCE,MECH,STUDY
    plots.FIGS,plots.DEST=STUDY/'figures',FIGURES
    plots.plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    import analyze as reference_plots
    reference_plots.OUT=REFERENCE
    reference_plots.reference_figures(require_saved_validation=False)
    plots.agent_figures(revised=True,pv_coverage_target=.90)
    attachment=ROOT/'results/simulations/new_pv_battery_threshold_20261126'
    if not (attachment/'validation.json').exists():
        adoption_profiles(rows)
        growth_tables(rows)
    subset=[dict(r,recovery_percent=r['recovery_full_percent']) for r in rows
            if r['pv_share']==REFERENCE_SHARE and r['battery_ownership'] in PCTS]
    dense=Path(os.environ.get('MFG_COST_RECOVERY_CURVES',str(STUDY/'cost_recovery_5pct')))
    curve_rows=None
    if not (dense/'validation.json').exists():
        raise RuntimeError('Compute and certify the 5% cost/recovery curves before publishing: run cost_recovery_5pct.py.')
    if (dense/'validation.json').exists():
        checked=json.loads((dense/'validation.json').read_text())
        assert checked['passed'] and checked['original_marker_coordinates_unchanged'] and checked['curve_points']==100
        validation=dict(validation,cost_recovery_curves=checked)
        curve_rows=json.loads((dense/'curve_summary.json').read_text())
        for row in rows:
            if row['pv_share']==REFERENCE_SHARE and row['method'] in ('tou','mfg','vpp','bess','bmp'):
                point=next(r for r in curve_rows if r['method']==row['method'] and
                           r['battery_ownership']==row['battery_ownership'])
                assert point['common_cost']==row['common_cost'] and point['recovery_percent']==row['recovery_full_percent'], \
                    'Curve source results changed: recompute with reproduce.py curves --name fresh-curves, then figures --curves reruns/fresh-curves'
    plot_cost(subset,plots.FIGS,COL,LAB,figsize=(8.3,4.25),compact_legend=True,detail_panel=True,curve_rows=curve_rows)
    shutil.copyfile(plots.FIGS/'cost_vs_recovery.pdf',FIGURES/'06_cost_recovery.pdf')
    for file,target in [('net_load_trajectories','04_current_net_demand'),('price_trajectories','05_current_prices')]:
        shutil.copyfile(REFERENCE/(file+'.pdf'),FIGURES/(target+'.pdf'))
    # The same-demand LP comparison changes with the revised ToU load.
    lp=list(csv.DictReader((STUDY/'same_demand_lp.csv').open()))
    table=TABLES/'regularization_lp_comparison.tex'
    head,body=table.read_text().split(r'\midrule',1)
    _,foot=body.split(r'\bottomrule',1)
    lines=[]
    for method in ['baseline','tou','mfg','vpp','bess','bmp']:
        row=next((r for r in lp if int(r['penetration'])==100 and r['method']==method),None)
        if row is None:
            lines.append(' & '.join([LAB[method], '--', '--', '--'])+r'\\')
            continue
        lines.append(' & '.join([LAB[method],f"{float(row['lp_cost']):.5f}",
            f"{float(row['smooth_physical_cost']):.5f}",
            f"{float(row['signed_cost_difference_pct']):+.5f}"])+r'\\')
    table.write_text(head+r'\midrule'+'\n'+'\n'.join(lines)+'\n'+r'\bottomrule'+foot)
    if publish_attachment and (attachment/'validation.json').exists():
        import publish_new_pv_battery_threshold as new_pv
        checked=json.loads((attachment/'validation.json').read_text())
        assert checked['passed'] and checked['complete_campaign'] and checked['constant_household_preferences']
        attachment_rows=json.loads((attachment/'summary.json').read_text())
        new_pv.figures(attachment_rows)
        diagnostics=new_pv.refresh_diagnostics()
        new_pv.publish_text(attachment_rows,checked,diagnostics)
        numerical=json.loads((attachment/'analysis/validation.json').read_text())
        validation=dict(validation,new_pv_attachment=checked,new_pv_diagnostics=numerical)
    if package:overleaf_package(validation)


if __name__=='__main__':
    main()
