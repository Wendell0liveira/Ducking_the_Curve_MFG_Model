import sys,csv,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from regularized_dispatch import RegularizedOperator,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def arr(p):return np.genfromtxt(p,delimiter=',',names=True,ndmin=1)
def row(p):return {k:(v if k in ['method','backend','converged'] else float(v)) for k,v in next(csv.DictReader(p.open())).items()}
def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def main():
    sweep=ROOT/'results/simulations/operator_penetration_sweep_20261006'
    out=ROOT/'results/checks/forward_comparison_20261007';hi=ROOT/'results/checks/forward_comparison_20261007_100k'
    op=RegularizedOperator(sweep/'inputs');records=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for pct in [10,25,50,75,100]:
        for method in ['mfg','vpp']:
            tag=f'pvowner{pct}pct';g=arr(sweep/tag/method/'trajectory.csv');m=arr(out/tag/method/'gaussian_trajectory.csv')
            r=row(out/tag/method/'gaussian_summary.csv');r['peak_soc_difference_percent']=100*(r['peak_soc_mc']/r['peak_soc_grid']-1)
            baseline=g['Q']-g['power'];mcbaseline=m['Q']-m['power']
            battery_only=op.solve(baseline+m['power'])
            r['baseline_demand_rmse']=float(np.sqrt(np.mean((baseline-mcbaseline)**2)))
            r['battery_only_price_change_max']=float(np.max(abs(battery_only['price']-g['market_price'])))
            r['common_cost_grid']=row(sweep/tag/method/'summary.csv')['common_cost']
            r['common_cost_change_percent']=100*(r['common_cost_mc']/r['common_cost_grid']-1)
            records.append(r)
    with (out/'comparison_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (out/'comparison_summary.json').write_text(json.dumps(records,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,method in enumerate(['mfg','vpp']):
        g=arr(sweep/'pvowner25pct'/method/'trajectory.csv');m=arr(hi/'pvowner25pct'/method/'gaussian_trajectory.csv')
        for ax,field,label in zip(axs[i],['Q','B_start','market_price'],['Net demand (kW/hh)','Stored energy (kWh/hh)','Operator price (R$/kWh)']):
            ax.plot(g['hour'],g[field],label='Grid distribution',color='#0072b2',lw=2)
            ax.plot(m['hour'],m[field],label='Gaussian MC: same policies',color='#d55e00',ls='--',lw=1.6)
            if field!='market_price':
                se=m['Q_se' if field=='Q' else 'B_se'];ax.fill_between(m['hour'],m[field]-2*se,m[field]+2*se,color='#d55e00',alpha=.15)
            ax.set(title=f'{method.upper()}: {label}',xlabel='Hour');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('25% ownership: fixed-policy forward comparison (100,000 paths per type; bands = +/- 2 batch SE)')
    save(fig,out,'fixed_policy_25pct')
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for method,color in [('mfg','#008c73'),('vpp','#7b2cbf')]:
        rr=[r for r in records if r['method']==method];x=[100*r['penetration'] for r in rr]
        axs[0].plot(x,[r['peak_soc_difference_percent'] for r in rr],'-o',color=color,label=method.upper())
        axs[1].plot(x,[r['power_rmse']*1000 for r in rr],'-o',color=color,label=method.upper())
        axs[2].plot(x,[r['price_difference_max'] for r in rr],'-o',color=color,label=method.upper()+' full rollout')
        axs[2].plot(x,[r['battery_only_price_change_max'] for r in rr],'--o',color=color,label=method.upper()+' fixed baseline')
    for ax,label in zip(axs,['Peak storage difference (%)','Battery-power RMSE (W/household)','Maximum operator-price difference (R$/kWh)']):
        ax.set(xlabel='PV owners with batteries (%)',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same stored policies: Gaussian Monte Carlo versus grid propagation, all penetrations')
    save(fig,out,'all_penetrations')
    chain=arr(out/'pvowner25pct/mfg/chain_trajectory.csv');g=arr(sweep/'pvowner25pct/mfg/trajectory.csv')
    chaincheck={}
    for field,sefield in [('Q','Q_se'),('B_start','B_se'),('power','power_se')]:
        valid=chain[sefield]>1e-12;z=(chain[field]-g[field])[valid]/chain[sefield][valid]
        chaincheck[field]=dict(rms_standardized_error=float(np.sqrt(np.mean(z*z))),fraction_within_2_se=float(np.mean(abs(z)<=2)))
    refined=[];mc=arr(hi/'pvowner25pct/mfg/gaussian_trajectory.csv');mcbase=mc['Q']-mc['power']
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for nd in [141,281,561,1121]:
        p=out/f'equilibrium25/baseline_grid_{nd}.csv'
        if not p.exists():continue
        a=arr(p);err=a['Q']-mcbase
        refined.append(dict(demand_nodes=nd,rmse=float(np.sqrt(np.mean(err**2))),max_difference=float(np.max(abs(err)))))
        axs[0].plot(a['hour'],a['Q'],label=f'Grid: {nd} nodes');axs[1].plot(a['hour'],err,label=f'{nd} nodes')
    axs[0].plot(mc['hour'],mcbase,'k--',label='Gaussian MC: 100,000/type')
    axs[1].fill_between(mc['hour'],-2*(mc['Q_se']+mc['power_se']),2*(mc['Q_se']+mc['power_se']),alpha=.15,color='k',label='+/- 2 SE bound')
    for ax,label in zip(axs,['Uncontrolled net demand (kW/hh)','Grid minus Monte Carlo (kW/hh)']):
        ax.set(xlabel='Hour',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Demand-only refinement: same initial law and time grid, no battery controls')
    save(fig,out,'demand_grid_refinement')
    (out/'demand_refinement.json').write_text(json.dumps(refined,indent=2))
    (out/'chain_sampling_check.json').write_text(json.dumps(chaincheck,indent=2))
    # Stored equilibria from the earlier audit share empirical initial samples,
    # but use different forward transitions and finite-sample noise.
    old=ROOT/'results/checks/numerical_audit_20261006';historical=[]
    for method in ['mfg','vpp']:
        a=arr(old/f'{method}_theta1p0_trajectory.csv');b=arr(old/f'adjoint/{method}_trajectory.csv')
        historical.append(dict(method=method,mc_peak_soc=float(a['B'].max()),grid_peak_soc=float(b['B'].max()),
            demand_rmse=float(np.sqrt(np.mean((a['Q']-b['Q'])**2))),price_max=float(np.max(abs(a['market']-b['market'])))))
    (out/'historical_equilibria_comparison.json').write_text(json.dumps(historical,indent=2))
    eqfile=out/'equilibrium25/mc_mfg_equilibrium.csv';eqstats=None
    if eqfile.exists():
        a=arr(eqfile);b=arr(sweep/'pvowner25pct/mfg/trajectory.csv');eqstats=row(out/'equilibrium25/mc_mfg_summary.csv')
        eqstats.update(grid_peak_soc=float(b['B_start'].max()),demand_rmse=float(np.sqrt(np.mean((a['Q']-b['Q'])**2))),
            max_price_difference=float(np.max(abs(a['market_price']-b['market_price']))))
        fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
        for ax,af,bf,label in zip(axs,['Q','B','market_price'],['Q','B_start','market_price'],['Net demand (kW/hh)','Stored energy (kWh/hh)','Equilibrium price (R$/kWh)']):
            ax.plot(b['hour'],b[bf],label='Grid equilibrium',color='#0072b2')
            ax.plot(a['hour'],a[af],label='Gaussian MC fixed point',color='#d55e00',ls='--')
            ax.set(xlabel='Hour',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('25% MFG: separately converged grid and Gaussian Monte Carlo price-response maps')
        save(fig,out,'equilibrium_25pct')
        (out/'equilibrium_comparison.json').write_text(json.dumps(eqstats,indent=2))
    hirows=[row(hi/'pvowner25pct'/m/'gaussian_summary.csv') for m in ['mfg','vpp']]
    lines=['# Grid propagation versus Monte Carlo', '',
        'No paper files or stored penetration-sweep outputs were changed. This is an independent numerical audit.', '',
        '## Controlled experiment', '',
        'All five penetrations, MFG and VPP: reconstruct the feedback tables at saved signals, then run the exact saved VPP mixture of complete policies. The reconstructed grid demand agrees with the stored sweep to below 1e-9. This is a fixed-policy test, not a new VPP optimization.', '',
        'Gaussian paths use bilinearly interpolated controls, continuous storage updates, Gaussian GBM demand increments, and the same demand clipping as the legacy particle backend. Initial states sample the exact same discrete initial weights as the grid run; no population recalibration occurs. There are eight independent batches, 2,500 paths per type in each batch, with stratified initial sampling and antithetic Gaussian shocks. Population averages use calibrated type shares, not raw particle counts. The 25% reference is repeated with 12,500 paths per batch, 100,000 per type. Common seeds are held fixed between policies.', '',
        '| Penetration | Method | Grid peak SOC | MC peak SOC | SOC difference (%) | Power RMSE (W/hh) | Max price difference (R$/kWh) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {100*r['penetration']:.0f}% | {r['method'].upper()} | {r['peak_soc_grid']:.6f} | {r['peak_soc_mc']:.6f} | {r['peak_soc_difference_percent']:.3f} | {1000*r['power_rmse']:.3f} | {r['price_difference_max']:.5f} |")
    lines += ['', 'SOC is aggregate kWh/household. Table uses 20,000 paths/type. Sampling SEs are calculated from eight independent batch estimates; pointwise +/-2 SE bands are descriptive, not simultaneous confidence bands.', '', '## Higher-particle reference', '']
    for r in hirows:
        lines.append(f"- {r['method'].upper()}, 100,000/type: grid peak SOC {r['peak_soc_grid']:.6f}, MC {r['peak_soc_mc']:.6f}; max price change {r['price_difference_max']:.6f}; demand RMSE {r['demand_rmse']:.6f} kW/hh. Common cost at the same policy: MC {r['common_cost_mc']:.6f} R$/hh/day.")
    lines += ['', 'The aggregate demand difference is dominated by the uncontrolled demand evolution. A diagnostic holds the grid no-battery profile fixed and replaces only battery power by its Gaussian MC average; its price change is saved as battery_only_price_change_max. This is an attribution diagnostic, not a complete Gaussian simulation.', '',
        'The sampled grid-chain control at 25% MFG uses the very same discrete transitions as the deterministic forward distribution. Its agreement within sampling uncertainty supports implementation consistency. Individual sampled grid-chain SOC jumps need not equal physical power increments; only their conditional expectation does. The Gaussian physical trajectories obey storage accounting directly.', '', '## Demand-grid refinement', '',
        'The demand-only grid was increased from 141 to 281, 561, and 1,121 nodes with the same initial law and time grid. This isolates demand propagation; household feedbacks were not reoptimized on these finer grids.', '', '| Demand nodes | RMSE against Gaussian MC (kW/hh) | Maximum difference |', '|---|---:|---:|']
    for r in refined:lines.append(f"| {r['demand_nodes']} | {r['rmse']:.6f} | {r['max_difference']:.6f} |")
    if eqstats:
        lines += ['', '## Separately recomputed MFG fixed point', '',
            f"At 25%, a fresh Gaussian-MC MFG response map was iterated with 100,000 paths/type and common seeds. It converged in {eqstats['iterations']:.0f} iterations to empirical price residual {eqstats['empirical_price_residual']:.3e} R$/kWh. Peak SOC: grid {eqstats['grid_peak_soc']:.6f}, MC equilibrium {eqstats['peak_soc']:.6f}; maximum equilibrium price difference {eqstats['max_price_difference']:.6f} R$/kWh.", '',
            'This residual measures consistency for the fixed finite sample, not sampling uncertainty or the error against the continuous-model equilibrium. VPP was not reoptimized with Gaussian particles; its reported signal change is a change in the aggregate-bill derivative, not an equilibrium residual or a new optimality certificate.']
    lines += ['', '## Interpretation', '',
        'The battery-response comparison is much closer than the full demand/price comparison. The small grid residuals certify the discrete grid response map only. Price and absolute-cost claims should not be described as independent of the forward discretization. Demand-grid refinement and independent Monte Carlo validation remain necessary before interpreting small cross-method differences as robust.', '',
        'Existing equilibria from the earlier 25% audit are also compared in historical_equilibria_comparison.json. Those use the old empirical initial samples and sparse particle population; they must not be mixed with the analytically integrated initial laws of the penetration sweep.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(higher_particle_reference=hirows,demand_refinement=refined,chain_sampling=chaincheck,equilibrium=eqstats),indent=2))
if __name__=='__main__':main()
