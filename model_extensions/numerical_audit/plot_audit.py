"""Plot numerical diagnostics without modifying any paper artifact."""
from pathlib import Path
import csv,json,hashlib,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from operator_dispatch import np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'results/checks/numerical_audit_20261006'

def read(path):return list(csv.DictReader(path.open()))

def main():
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,case in zip(axs,('mfg','vpp')):
        for theta in (.25,.5,1.):
            label=f'{case}_theta{str(theta).replace(".","p")}'
            path=OUT/(label+'_history.csv')
            if not path.exists():continue
            rows=read(path)
            ax.semilogy([int(r['iteration']) for r in rows],[float(r['unrelaxed_price_residual_brl_kwh']) for r in rows],label=f'theta={theta}')
        ax.axhline(1e-6,color='k',ls=':',label='Tolerance')
        ax.set(title=case.upper(),xlabel='Fresh HJB iteration',ylabel='Actual signal residual (R$/kWh)')
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Original particle solver: same model, initial signals and grid; Anderson enabled')
    fig.savefig(OUT/'relaxation.png',dpi=160);plt.close(fig)
    path=OUT/'descent_vpp/history.csv'
    if path.exists():
        rows=read(path);i=[int(r['iteration']) for r in rows];cost=np.array([float(r['objective']) for r in rows])
        gap=np.array([float(r['linearized_policy_gap']) for r in rows])
        fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        axs[0].plot(i,cost,'o-');axs[0].set(xlabel='Fresh HJB oracle iteration',ylabel='Collective bill + penalties (R$/hh)')
        axs[0].ticklabel_format(axis='y',style='plain',useOffset=False)
        axs[1].semilogy(i,np.maximum(gap,1e-16),'o-');axs[1].axhline(1e-8,ls=':',color='k')
        axs[1].set(xlabel='Fresh HJB oracle iteration',ylabel='Linearized feasible-policy gap (R$/hh)')
        for ax in axs:ax.grid(alpha=.2)
        fig.suptitle('VPP objective-based solve with Bellman-consistent probability propagation')
        fig.savefig(OUT/'vpp_minimization.png',dpi=160);plt.close(fig)
    verification={}
    for name in ('paper','overleaf'):
        manifest=ROOT/'docs/archive/audits'/f'{name}_before_numerical_audit.json'
        rows=json.loads(manifest.read_text(encoding='utf-8-sig'))
        changed=[r['Path'] for r in rows if hashlib.sha256(Path(r['Path']).read_bytes()).hexdigest().upper()!=r['Hash']]
        verification[name]={'unchanged':not changed,'checked_files':len(rows),'changed_files':changed}
    (OUT/'paper_unchanged.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
