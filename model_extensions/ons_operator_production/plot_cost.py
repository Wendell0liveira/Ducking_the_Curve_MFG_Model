"""Publication cost/recovery plot with separate off-scale notes."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'.local/python/ons_bess_dependencies'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_cost(rows,out,colors,labels,figsize=(8.3,5.0),compact_legend=False,detail_panel=False,curve_rows=None):
    plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    if detail_panel:
        return plot_cost_detail(rows,out,colors,labels,figsize,curve_rows=curve_rows)
    curve_rows=rows if curve_rows is None else curve_rows
    fig,ax=plt.subplots(figsize=figsize,layout='constrained');notes=[]
    markers={10:'o',25:'s',50:'^',75:'D',100:'p'}
    for method in ['tou','mfg','vpp','bess','bmp']:
        subset=[r for r in rows if r['method']==method];color=colors[method]
        shown=subset
        curve=sorted((r for r in curve_rows if r['method']==method),key=lambda r:r['penetration_percent'])
        ax.plot([r['common_cost'] for r in curve],[r['recovery_percent'] for r in curve],color=color,label=labels[method],lw=1.7)
        for row in shown:
            pct=int(row['penetration_percent'])
            ax.scatter([row['common_cost']],[row['recovery_percent']],color=color,
                marker=markers[pct],s=52,edgecolor='white',linewidth=.5,zorder=4)
        hidden=[]
        if hidden:
            values='; '.join(f"{r['penetration_percent']}%: {r['recovery_percent']:.0f}%" for r in hidden)
            notes.append((color,labels[method]+' recovery below displayed range: '+values))
    base=next(r for r in rows if r['method']=='baseline')
    ax.scatter([base['common_cost']],[0],marker='*',s=110,color=colors['baseline'],label=labels['baseline'])
    ax.axhline(100,color='.6',lw=.8);ax.axhline(0,color='.7',lw=.8)
    ax.set(xlabel='Common operating cost (R$ / household / day)',
        ylabel='Duck-curve recovery relative to full-flex BMP (%)',
        ylim=(min(-10,min(r['recovery_percent'] for r in curve_rows)-12),max(118,max(r['recovery_percent'] for r in curve_rows)+12)))
    methods_legend=ax.legend(fontsize=9,ncol=2,loc='lower right');ax.add_artist(methods_legend)
    ownership=[Line2D([],[],color='.25',marker=markers[p],linestyle='none',markersize=6,label=f'{p}%') for p in markers]
    legend_style=dict(fontsize=7,title_fontsize=7,labelspacing=.2,borderpad=.4) if compact_legend else dict(fontsize=8.5,title_fontsize=8.5)
    ax.legend(handles=ownership,title='PV owners with batteries',loc='upper right',**legend_style)
    ax.grid(alpha=.18)
    if notes:
        fig.canvas.draw();fig.set_layout_engine('none');box=ax.get_position()
        extra=.035*len(notes)+.015
        ax.set_position([box.x0,box.y0+extra,box.width,box.height-extra])
        for i,(color,note) in enumerate(notes):
            fig.text(box.x0,.015+.035*(len(notes)-1-i),note,color=color,fontsize=9,ha='left')
    for ext in ['png','pdf']:fig.savefig(out/('cost_vs_recovery.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


def plot_cost_detail(rows,out,colors,labels,figsize,curve_rows=None,methods=('tou','mfg','vpp','bess','bmp')):
    """Show the complete range beside an explicitly labeled enlargement."""
    curve_rows=rows if curve_rows is None else curve_rows
    fig,axes=plt.subplots(1,2,figsize=figsize,sharex=True,
        width_ratios=[1,1.6],layout='constrained')
    markers={10:'o',25:'s',50:'^',75:'D',100:'p'}
    for ax in axes:
        for method in methods:
            subset=sorted((r for r in rows if r['method']==method),key=lambda r:r['penetration_percent'])
            curve=sorted((r for r in curve_rows if r['method']==method),key=lambda r:r['penetration_percent'])
            ax.plot([r['common_cost'] for r in curve],[r['recovery_percent'] for r in curve],
                color=colors[method],label=labels[method],lw=1.5)
            for row in subset:
                if row['common_cost'] is None:continue
                ax.scatter(row['common_cost'],row['recovery_percent'],color=colors[method],
                    marker=markers[int(row['penetration_percent'])],s=42,
                    edgecolor='white',linewidth=.5,zorder=4)
        base=next(r for r in rows if r['method']=='baseline')
        ax.scatter(base['common_cost'],0,marker='*',s=95,color=colors['baseline'],label=labels['baseline'],zorder=5)
        for y in [0,100]:ax.axhline(y,color='.65',lw=.7)
        ax.grid(alpha=.18);ax.tick_params(axis='x',labelsize=8)
        ax.set_xlabel('Common operating cost\n(R$ / household / day)',fontsize=9)
        ax.locator_params(axis='x',nbins=4)
    low=min(r['recovery_percent'] for r in curve_rows);high=max(118,max(r['recovery_percent'] for r in curve_rows)+12)
    axes[0].set(title='(a) Full recovery range',ylabel='Duck-curve recovery (%)',ylim=(min(-15,low-25),high))
    axes[1].set(title='(b) Enlarged recovery range',ylim=(-15,high))
    ownership=[Line2D([],[],color='.25',marker=markers[p],linestyle='none',markersize=5,label=f'{p}%') for p in markers]
    axes[0].legend(handles=ownership,title='PV owners with batteries',loc='center right',
        bbox_to_anchor=(1.0,0.30),
        fontsize=7,title_fontsize=7,frameon=False,ncol=2)
    handles,names=axes[1].get_legend_handles_labels()
    fig.legend(handles,names,loc='outside lower center',ncol=6,frameon=False,fontsize=8)
    for ext in ['png','pdf']:fig.savefig(out/('cost_vs_recovery.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    from analyze import OUT,COL,LAB
    assert json.loads((OUT/'validation.json').read_text())['passed']
    plot_cost(json.loads((OUT/'sweep_summary.json').read_text()),OUT,COL,LAB)
