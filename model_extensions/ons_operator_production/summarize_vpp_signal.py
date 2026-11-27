"""Summarize the isolated operator sensitivity audit and fixed-grid metrics."""
from diagnose_vpp_signal import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    reports = [json.loads(p.read_text()) for p in sorted(DEST.glob('p*_n*.json'))]
    benchmark = {}
    for pct in [25, 100]:
        path = DEST/f'lp_{pct}.npz'
        if not path.exists():
            data = np.load(DEST/f'p{pct}_n288_e1_b1.npz')
            op = core.Operator(n=288, blocks=800, regional=True, ramp_mode='hourly_average')
            saved = np.load(SOURCE/f'pvowner{pct}pct/vpp/solution.npz')
            op.seed(dict(hydro=saved['hydro'], hour=op.centers))
            solved = op.solve(op.household_load(data['q'], data['baseline']))
            op.check(solved)
            np.savez_compressed(path, price=solved['price']*2.9606004068267104/1000,
                objective=solved['objective'], balance=solved['balance_error'])
        with np.load(path) as data: benchmark[pct] = data['price'].copy()
    rows = []
    for r in reports:
        with np.load(DEST/(r['name']+'.npz')) as data:
            hour=data['hour']; price=data['price'].copy(); signal=data['signal'].copy()
        base = np.load(DEST/f"p{r['penetration']}_n288_e1_b1.npz")
        if r['n']!=288:
            price=core.average_saved(price, hour, np.linspace(0,24,289))
            signal=core.average_saved(signal, hour, np.linspace(0,24,289))
        rows.append(dict(name=r['name'], penetration=r['penetration'], steps=r['n'],
            entropy_factor=r['entropy_factor'], barrier_factor=r['barrier_factor'],
            price_mae_vs_lp=float(np.mean(abs(price-benchmark[r['penetration']]))),
            price_max_error_vs_lp=float(max(abs(price-benchmark[r['penetration']]))),
            price_mae_vs_current=float(np.mean(abs(price-base['price']))),
            price_max_change_vs_current=float(max(abs(price-base['price']))),
            signal_mae_vs_current=float(np.mean(abs(signal-base['signal']))),
            signal_max_change_vs_current=float(max(abs(signal-base['signal']))),
            signal_total_variation_native=r['signal']['total_variation'],
            signal_total_variation_5min=float(sum(abs(np.diff(signal)))),
            max_signal_jump_native=r['signal']['largest_jump'],
            signal_second_difference_rms=r['signal']['second_difference_rms'],
            same_demand_bill=r['bill'], physical_cost=r['physical_cost'],
            stationarity=r['stationarity'], balance=r['balance']))
    write_rows(DEST/'smoothing_comparison.csv', rows)
    fig, axes=plt.subplots(3, 2, figsize=(11,9), layout='constrained')
    variants=[(1,1,'Current (1/200)', '#7b2cbf'), (5,5,'5 times regularization','#167d9a'),
        (20,20,'20 times regularization','#dc8500'), (1,1000,'Barrier 1000 times','#3b8d48')]
    for col,pct in enumerate([25,100]):
        base=np.load(DEST/f'p{pct}_n288_e1_b1.npz'); hour=base['hour']
        axes[0,col].plot(hour,benchmark[pct],color='.45',ls=':',label='Piecewise-linear LP')
        for ef,bf,label,color in variants:
            path=DEST/f'p{pct}_n288_e{ef}_b{bf}.npz'
            if not path.exists():continue
            data=np.load(path)
            axes[0,col].plot(hour,data['price'],color=color,lw=1.2,label=label)
            axes[1,col].plot(hour,data['signal'],color=color,lw=1.2,label=label)
            axes[2,col].plot(hour,data['signal'],color=color,lw=1.3)
        axes[0,col].set(title=f'{pct}% ownership: settlement price',ylabel='R$ / kWh')
        axes[1,col].set(title='VPP bill-gradient signal',ylabel='R$ / kWh')
        axes[2,col].set(title='Signal detail',ylabel='R$ / kWh',xlim=(15,17.2) if pct==25 else (19,22))
        for row in range(3):
            axes[row,col].set(xlabel='Hour');axes[row,col].grid(alpha=.2)
            if row<2:axes[row,col].set(xlim=(0,24),xticks=[0,6,12,18,24])
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Same saved VPP demands: changing dispatch regularization only\nThese are operator re-solves, not new household equilibria',fontsize=12)
    fig.savefig(DEST/'smoothing_at_fixed_demand.png',dpi=150);plt.close(fig)
    metrics_rows=list(csv.DictReader((DEST/'shape_grid_comparison.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for method,color in [('baseline','.45'),('mfg','#008c73'),('vpp','#7b2cbf')]:
        data=table(SOURCE/f'pvowner100pct/{method}/trajectory.csv')
        if method=='vpp':axes[0].plot(data['hour'],data['Q'],color=color,alpha=.25,lw=.8,label='VPP, 1.44-minute path')
        edges=np.linspace(0,24,289);q=core.average_saved(data['Q'],data['hour'],edges)
        axes[0].plot(edges[:-1],q,color=color,lw=1.5,label={'baseline':'No battery','mfg':'MFG, 5-minute means','vpp':'VPP, 5-minute means'}[method])
    for method,color in [('mfg','#008c73'),('vpp','#7b2cbf')]:
        for steps,style in [('1000','--'),('288','-')]:
            data=[r for r in metrics_rows if r['method']==method and r['steps']==steps]
            axes[1].plot([int(r['penetration']) for r in data],[float(r['recovery']) for r in data],
                color=color,ls=style,marker='o',label=f"{method.upper()}, {'1.44' if steps=='1000' else '5'} minutes")
    axes[0].set(title='Net demand at 100% ownership',xlabel='Hour',ylabel='kW / population household',xlim=(0,24))
    axes[1].set(title='Identical metric, different reporting interval',xlabel='PV owners with batteries (%)',ylabel='Recovery relative to full-ownership BMP (%)')
    axes[1].axhline(0,color='.5',lw=.8)
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(DEST/'net_demand_and_shape_grid.png',dpi=150);plt.close(fig)
    for row in rows:print('COMPARISON',json.dumps(row),flush=True)


if __name__=='__main__':main()
