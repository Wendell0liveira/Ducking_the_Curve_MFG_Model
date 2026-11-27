"""Operation at the recomputed 10%-weight MFG equilibrium and matched ToU."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.local/python/ons_bess_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

STUDY=ROOT/'results/simulations/q2_equilibrium_10pct_20261110'
SAVED=ROOT/'results/simulations/ons_regional_operator_entropy0125_20261103/pvowner25pct'
COL={'mfg':'#00856a','tou':'#e39600'}


def load(path):return np.genfromtxt(path,delimiter=',',names=True)


def main():
    validation=json.loads((STUDY/'validation.json').read_text());assert validation['passed']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    out=ROOT/'output/figures/q2_equilibrium_10pct';out.mkdir(parents=True,exist_ok=True)
    pdf=ROOT/'output/pdf/q2_equilibrium_10pct.pdf'
    cases={m:load(STUDY/f'cases/weight_0.1/{m}/trajectory.csv') for m in ['mfg','tou']}
    t=cases['mfg']['hour']
    with PdfPages(pdf) as pages:
        fig,axes=plt.subplots(3,1,figsize=(9,6.4),sharex=True,layout='constrained')
        axes[0].plot(t,cases['mfg']['baseline'],color='.55',ls='--',lw=1,label='Without battery operation')
        for method,label in [('tou','ToU'),('mfg','New MFG equilibrium')]:
            a=cases[method]
            axes[0].plot(t,a['Q'],color=COL[method],lw=1.3,label=label)
            axes[1].plot(t,a['power'],color=COL[method],lw=1.3)
            axes[2].plot(np.r_[t,24.],np.r_[0.,a['B_end']],color=COL[method],lw=1.3)
        for ax,label in zip(axes,['Grid exchange\n(kW)','Battery power\n(kW)','Stored energy\n(kWh)']):
            ax.set(ylabel=label,xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.15)
        for ax in axes[:2]:ax.axhline(0,color='.6',lw=.6)
        axes[-1].set(xlabel='Hour',ylim=(-.2,10.8))
        fig.suptitle(r'Full MFG equilibrium vs ToU at 10% exchange weight ($\gamma=0.0650$)',fontsize=12)
        h,l=axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False,fontsize=9,
            title='Same household, demand, PV and battery; both methods use the reduced weight',title_fontsize=9)
        fig.savefig(out/'operation.png',dpi=180);pages.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(10.8,5.5),sharex=True,layout='constrained')
        old=load(SAVED/'mfg/trajectory.csv')
        axes[0].plot(t,old['market_price'],color='#617d9b',ls='--',label='Original MFG equilibrium (100% weight)')
        axes[0].plot(t,cases['mfg']['price'],color=COL['mfg'],label='New MFG equilibrium (10% weight)')
        axes[0].plot(t,cases['tou']['price'],color=COL['tou'],label='Unchanged ToU tariff')
        axes[0].set_ylabel('Household price\n(R$/kWh)')
        axes[0].legend(loc='upper left',bbox_to_anchor=(1.01,1),borderaxespad=0,fontsize=8,frameon=False)
        axes[1].plot(t,old['Q'],color='#617d9b',ls='--',label='Original MFG: 100% weight')
        for method,label in [('mfg','New MFG: 10% weight'),('tou','ToU: 10% weight')]:
            a=load(STUDY/f'population/{method}/trajectory.csv')
            axes[1].plot(t,a['Q'],color=COL[method],label=label)
        axes[1].set(ylabel='Population net demand\n(kW/household)',xlabel='Hour')
        axes[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),borderaxespad=0,fontsize=8,frameon=False)
        for ax in axes:ax.set(xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.15)
        fig.suptitle('The MFG price is recomputed from the full population response',fontsize=12)
        fig.savefig(out/'prices_and_population.png',dpi=180);pages.savefig(fig);plt.close(fig)
    (STUDY/'README.md').write_text('''# Full MFG equilibrium at 10% exchange weight

Population PV adoption is 3.628367% and batteries belong to 25% of PV owners,
matching the published illustrative household. All battery-owning PV types use
10% of their original q^2 coefficient. Demand, PV, sizing, wear, initial storage,
terminal value, grids and operator coefficients are unchanged. Household HJBs
and population propagation are coupled to a fresh full regional dispatch until
the actual price residual is below 1e-6 and the fresh-HJB gap is below 1e-8.

The same medium-PV household and original demand path 98 are then replayed at
the new equilibrium price and the unchanged ToU tariff. Both use the reduced
weight. ToU reproduces the earlier fixed-price 10%-weight response exactly.

The standalone PDF has household operation and a price/population diagnostic.
The manuscript, its figures and the original simulations are unchanged and
protected by file hashes. This experiment does not update the paper.

Reproduce: python model_extensions/ons_operator_production/run_q2_equilibrium.py
Plot only: add --plot-only. Inputs, source snapshots and certificates are saved
in this directory alongside population/ and cases/.
''')
    print(json.dumps({'pdf':str(pdf),'operation':str(out/'operation.png')},indent=2))


if __name__=='__main__':main()
