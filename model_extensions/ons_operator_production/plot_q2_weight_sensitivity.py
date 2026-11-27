"""Standalone operation figures for the frozen-price q^2-weight sensitivity."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

STUDY=ROOT/'results/simulations/q2_weight_sensitivity_20261110'
FACTORS=[1.,.25,.1,.01]
COLORS={'mfg':'#00856a','tou':'#e39600'}
LABELS={'mfg':'Saved MFG price','tou':'ToU price'}


def load(factor,method):return np.genfromtxt(STUDY/f'cases/weight_{factor}/{method}/trajectory.csv',delimiter=',',names=True)


def draw(axes,factor):
    a=load(factor,'mfg');t=a['hour'];end=np.r_[t,24.]
    axes[0].plot(t,a['baseline'],color='.55',ls='--',lw=.9,label='Without battery operation')
    for method in ['tou','mfg']:
        a=load(factor,method)
        axes[0].plot(t,a['Q'],color=COLORS[method],lw=1.2,label=LABELS[method])
        axes[1].plot(t,a['power'],color=COLORS[method],lw=1.2)
        axes[2].plot(end,np.r_[0.,a['B_end']],color=COLORS[method],lw=1.2)
    for ax in axes:
        ax.set(xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.15)
    for ax in axes[:2]:ax.axhline(0,color='.6',lw=.6)
    axes[-1].set_xlabel('Hour')


def main():
    validation=json.loads((STUDY/'validation.json').read_text());assert validation['passed']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    out=ROOT/'output/figures/q2_weight_sensitivity';out.mkdir(parents=True,exist_ok=True)
    pdf=ROOT/'output/pdf/q2_weight_sensitivity.pdf';pdf.parent.mkdir(exist_ok=True)
    gamma=json.loads((STUDY/'design.json').read_text())['original_gamma']
    with PdfPages(pdf) as pages:
        fig,axes=plt.subplots(3,4,figsize=(14.5,7.2),sharex=True,sharey='row',layout='constrained')
        for col,factor in enumerate(FACTORS):
            draw(axes[:,col],factor)
            axes[0,col].set_title(f'{100*factor:g}% of original weight\n'+rf'$\gamma={factor*gamma:.4f}$',fontsize=10)
        for ax,label in zip(axes[:,0],['Grid exchange\n(kW)','Battery power\n(kW)','Stored energy\n(kWh)']):ax.set_ylabel(label)
        axes[2,0].set_ylim(-.3,10.8)
        fig.suptitle('MFG-price vs ToU operation with smaller exchange penalties',fontsize=14)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=10,
            title='Same household, demand, PV, sizing and price paths; only the quadratic exchange weight changes',title_fontsize=10)
        fig.savefig(out/'overview.png',dpi=180);pages.savefig(fig);plt.close(fig)
        for factor in FACTORS:
            fig,axes=plt.subplots(3,1,figsize=(9,6.3),sharex=True,layout='constrained')
            draw(axes,factor)
            for ax,label in zip(axes,['Grid exchange\n(kW)','Battery power\n(kW)','Stored energy\n(kWh)']):ax.set_ylabel(label)
            axes[-1].set_ylim(-.2,10.8)
            fig.suptitle(f'{100*factor:g}% of original exchange weight: '+rf'$\gamma={factor*gamma:.4f}$',fontsize=13)
            handles,labels=axes[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=9,
                       title='Responses to fixed saved prices; no equilibrium recomputed',title_fontsize=9)
            fig.savefig(out/f'weight_{factor}.png',dpi=180);pages.savefig(fig);plt.close(fig)
    (STUDY/'README.md').write_text('''# Fixed-price exchange-penalty sensitivity

The original medium-PV household and realized demand path (zero-based index 98)
are held fixed, including 10.4178 kWh storage, 5.2089 kW power, empty initial
storage, zero terminal value and 0.003 R$/kWh throughput cost. The original
141-by-141 state grid and 1000 time intervals are used. The same stochastic
HJB is solved; its feedback is replayed on the original demand realization.

Only the q^2 weight is scaled: 1, 0.25, 0.1 and 0.01 times its original value.
MFG and ToU price paths are frozen at the saved values. These are household
best responses to fixed prices, not new mean-field equilibria. The original
weight reproduces both published sample power trajectories within 1e-10.

Run from the project root:
python model_extensions/ons_operator_production/run_q2_weight_sensitivity.py

The PDF contains an overview and one detailed operation plot per weight.
Inputs, source snapshots, physical/Bellman checks, comparisons and protected
file hashes are retained here. The paper and original simulation files are
unchanged. Plot-only revisions can use the runner's --plot-only option.
''')
    print(json.dumps({'pdf':str(pdf),'overview':str(out/'overview.png')},indent=2))


if __name__=='__main__':main()
