"""Validate the complete sweep and make standalone figures, never paper copies."""
import sys,csv,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from operator_dispatch import np,Operator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS=dict(tou='#dc9700',mfg='#008c73',vpp='#7b2cbf',bess='#0072a8',bmp='#cc3311',baseline='#555555')
LABELS=dict(tou='ToU',mfg='MFG',vpp='VPP',bess='BESS',bmp='BMP',baseline='No battery')
MARKERS=dict(tou='o',mfg='D',vpp='^',bess='s',bmp='*')
def records(p):return list(csv.DictReader(p.open()))
def array(p):return np.genfromtxt(p,delimiter=',',names=True,ndmin=1)
def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)

def main():
    out=Path(sys.argv[1]).resolve();fractions=[10,25,50,75,100];methods=['tou','mfg','vpp','bess','bmp']
    paths={p:out/f'pvowner{p}pct' for p in fractions}
    assert all((f/'complete.csv').exists() for f in paths.values()),'Incomplete sweep'
    design=json.loads((out/'design.json').read_text())
    exchange_only=design.get('household_cost_version')=='exchange_only_v2'
    source_manifest=out/('final_source_hashes.json' if (out/'final_source_hashes.json').exists() else 'source_hashes.json')
    for relative,expected in json.loads(source_manifest.read_text()).items() if source_manifest.exists() else []:
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,'Source changed during experiment: '+relative
    if exchange_only:
        for p,folder in paths.items():
            for coefficient in records(folder/'household_coefficients.csv'):
                assert float(coefficient['beta'])==0.0
                P=float(coefficient['power_kw']);gamma=float(coefficient['gamma'])
                expected=.16/(.0362836702330571*p/100)/P**2 if P>0 else 0.
                assert abs(gamma-expected)<=1e-12*max(1.,expected)
    data={};rows=[];baseline=array(paths[10]/'baseline/trajectory.csv')['Q'];dt=24/len(baseline)
    lp=Operator(out/'inputs')
    def shape(q):
        flat=dt*np.sum((q-baseline.mean())**2)
        ramp=2/dt*np.sum(np.diff(np.r_[baseline[0],q])**2)
        return float(flat),float(ramp)
    for p,folder in paths.items():
        probes=records(folder/'vpp_probes.csv')
        assert len(probes)==2 and min(float(x['objective_change']) for x in probes)>=-1e-7
        for s in records(folder/'comparison.csv'):
            method=s['method']
            if exchange_only and method in ('tou','mfg','vpp'):assert float(s['household_beta'])==0.0
            d=array(folder/method/'trajectory.csv');data[p,method]=d
            assert s['converged']=='true'
            if method in ('mfg','bess'):assert float(s['signal_residual'])<=1e-6
            if method in ('mfg','vpp'):assert -1e-9<=float(s['first_order_gap'])<=1e-8
            assert float(s['soc_error'])<1e-8 and float(s['balance_error'])<1e-8
            assert np.max(abs(d['Q']-baseline-d['power']))<1e-9,'Baseline changed between cases'
            if method!='baseline':
                assert abs(float(s['capacity_kwh'])-p/100*.4514143095272578)<1e-10
                assert abs(float(s['power_kw'])-.5*float(s['capacity_kwh']))<1e-12
            flat,ramp=shape(d['Q']);r={k:(v if k in ('method','converged') else float(v)) for k,v in s.items()}
            r.update(penetration_percent=p,flatness=flat,ramp_stress=ramp,shape_stress=flat+ramp,
                peak_load=float(d['Q'].max()),minimum_load=float(d['Q'].min()),
                max_upward_ramp=float(np.max(np.diff(np.r_[baseline[0],d['Q']])/dt)),
                legacy_duck_objective=flat+ramp+.02*r['throughput_kwh'])
            lp_result=lp.dispatch(d['Q']);assert lp_result is not None
            r['same_demand_lp_cost']=lp_result['cost']
            r['physical_cost_excess_vs_lp_percent']=100*(r['physical_cost']/lp_result['cost']-1)
            # Absolute individual power is never replaced by absolute mean power.
            assert np.min(d['absolute_power']-abs(d['power']))>-1e-9
            assert abs(r['common_cost']-r['thermal_cost']-r['water_cost']-r['throughput_cost'])<1e-12
            rows.append(r)
    base=next(r for r in rows if r['method']=='baseline')
    full=next(r for r in rows if r['method']=='bmp' and r['penetration_percent']==100)
    denominator=base['shape_stress']-full['shape_stress'];assert denominator>0
    for r in rows:
        r['recovery_percent']=100*(base['shape_stress']-r['shape_stress'])/denominator
        r['cost_saving_percent']=100*(base['common_cost']-r['common_cost'])/base['common_cost']
        r['legacy_recovery_percent']=100*(base['legacy_duck_objective']-r['legacy_duck_objective'])/(base['legacy_duck_objective']-full['legacy_duck_objective'])
    with (out/'sweep_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'sweep_summary.json').write_text(json.dumps(rows,indent=2))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    for method in methods:
        subset=[r for r in rows if r['method']==method]
        x=[r['common_cost'] for r in subset];y=[r['recovery_percent'] for r in subset]
        shown=4 if method=='tou' and y[-1]<-48 else len(x)
        ax.plot(x[:shown],y[:shown],color=COLORS[method],marker=MARKERS[method],label=LABELS[method],lw=2,
            markersize=9 if method=='bmp' else 7)
        for k,(xx,yy) in enumerate(zip(x[:shown],y[:shown])):
            offset={'tou':(5,-13),'mfg':(5,8),'vpp':(-28,10),'bess':(-30,-13),'bmp':(5,7)}[method]
            positions={('mfg',100):(.857,77),('bess',100):(.848,69),('vpp',100):(.848,91),
                ('bmp',100):(.855,107),('bmp',75):(.857,87),('mfg',75):(.848,47),
                ('bess',75):(.856,51),('vpp',75):(.856,62),('vpp',10):(.888,10),
                ('mfg',10):(.893,12),('mfg',25):(.872,24),('vpp',25):(.878,23)}
            pos=positions.get((method,fractions[k]))
            ax.annotate(f'{fractions[k]}%',(xx,yy),xytext=pos or offset,
                textcoords='data' if pos else 'offset points',fontsize=9,color=COLORS[method],
                arrowprops=dict(arrowstyle='-',color=COLORS[method],lw=.6) if pos else None)
        if shown<len(x):
            ax.scatter([x[-1]],[-41],marker='v',color=COLORS[method],s=70)
            ax.annotate(f'ToU 100%: {y[-1]:.1f}% (off-scale)',(x[-1],-41),xytext=(10,0),textcoords='offset points',fontsize=9,color=COLORS[method])
    ax.scatter([base['common_cost']],[0],marker='*',s=180,color=COLORS['baseline'],label='No battery',zorder=6)
    ax.axhline(100,color='#777',lw=1,label='100% PV-owner BMP');ax.axhline(0,color='#aaa',lw=1)
    ax.set(xlabel='Physical thermal + water opportunity + battery throughput cost (R$/household/day)',
        ylabel='Duck-curve recovery relative to full-flex BMP (%)',title='Battery penetration: operating cost and duck-curve attenuation')
    ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=9,loc='lower right');ax.margins(x=.1);ax.set_ylim(-48,118)
    save(fig,out/'cost_vs_recovery')
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True,sharey=True)
    shades=plt.cm.viridis(np.linspace(.05,.85,5))
    for ax,method in zip(axs.flat,methods):
        for p,color in zip(fractions,shades):
            d=data[p,method];ax.plot(d['hour'],d['Q'],color=color,label=f'{p}%',lw=1.6)
        ax.plot(data[10,'baseline']['hour'],baseline,color='#555',ls='--',lw=1,label='No battery')
        ax.set(title=LABELS[method],xlabel='Hour',ylabel='Net demand (kW/household)');ax.grid(alpha=.2)
    axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center',title='PV owners with batteries')
    fig.suptitle('Daily net-load trajectories as battery ownership increases; alpha = 2 kWh/kWp')
    save(fig,out/'net_load_trajectories')
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True,sharey=True)
    for ax,method in zip(axs.flat,methods):
        for p,color in zip(fractions,shades):
            d=data[p,method];ax.plot(d['hour'],d['B_start'],color=color,label=f'{p}%',lw=1.6)
        ax.set(title=LABELS[method],xlabel='Hour',ylabel='Stored energy (kWh/household)');ax.grid(alpha=.2)
    axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center',title='PV owners with batteries')
    fig.suptitle('Battery storage trajectories; aggregate capacity matched across methods')
    save(fig,out/'storage_trajectories')
    for field,label,filename in [('power','Battery power (kW/household)','control_trajectories'),
            ('market_price','Market price (R$/kWh)','price_trajectories')]:
        fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True,sharey=True)
        for ax,method in zip(axs.flat,methods):
            for p,color in zip(fractions,shades):
                d=data[p,method];ax.plot(d['hour'],d[field],color=color,label=f'{p}%',lw=1.6)
            ax.set(title=LABELS[method],xlabel='Hour',ylabel=label);ax.grid(alpha=.2)
        axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center',title='PV owners with batteries')
        save(fig,out/filename)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for method in methods:
        subset=[r for r in rows if r['method']==method]
        axs[0].plot(fractions,[r['cost_saving_percent'] for r in subset],marker=MARKERS[method],color=COLORS[method],label=LABELS[method])
        axs[1].plot(fractions,[r['recovery_percent'] for r in subset],marker=MARKERS[method],color=COLORS[method],label=LABELS[method])
    axs[0].set(ylabel='Common operating-cost saving (%)',xlabel='Battery ownership among PV owners (%)')
    axs[1].set(ylabel='Common-reference duck-curve recovery (%)',xlabel='Battery ownership among PV owners (%)')
    for ax in axs:ax.grid(alpha=.2);ax.axhline(0,color='#888',lw=1);ax.legend(fontsize=9)
    save(fig,out/'penetration_metrics')
    diagnostics=[]
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for p,color in zip(fractions,shades):
        mh=records(paths[p]/'mfg_history.csv');bh=records(paths[p]/'bess_history.csv')
        vh=records(paths[p]/'vpp_solver/history.csv')
        assert all(float(b['objective'])<=float(a['objective'])+2e-10 for a,b in zip(vh,vh[1:]))
        diagnostics.append(dict(penetration_percent=p,mfg_iterations=len(mh),
            mfg_price_residual=float(mh[-1]['unrelaxed_price_residual_brl_kwh']),
            vpp_iterations=len(vh),vpp_first_order_gap=float(vh[-1]['gap']),
            bess_iterations=len(bh),bess_price_residual=float(bh[-1]['unrelaxed_price_residual_brl_kwh'])))
        for ax,history,field in zip(axs,[mh,vh,bh],['unrelaxed_price_residual_brl_kwh','gap','unrelaxed_price_residual_brl_kwh']):
            ax.semilogy([float(r['iteration']) for r in history],np.maximum(1e-16,[float(r[field]) for r in history]),color=color,label=f'{p}%')
    for ax,title,tolerance in zip(axs,['MFG: actual price residual','VPP: first-order policy gap','BESS: actual price residual'],[1e-6,1e-8,1e-6]):
        ax.axhline(tolerance,color='#555',ls='--',lw=1);ax.set(title=title,xlabel='Iteration');ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,out/'convergence')
    (out/'convergence_summary.json').write_text(json.dumps(diagnostics,indent=2))
    previous=json.loads((out/('paper_before_adoption.json' if (out/'paper_before_adoption.json').exists() else 'paper_before.json')).read_text())
    changed=[p for p,h in previous.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    validation=dict(passed=True,household_cost_version=design.get("household_cost_version","legacy"),household_quadratic_command_removed=exchange_only,exchange_weights_preserved=exchange_only,paper_unchanged=True,matched_capacity=True,identical_exogenous_baseline=True,
        no_battery_common_cost=base['common_cost'],recovery_denominator=denominator,
        recovery_definition='100*(S(no battery)-S(case))/(S(no battery)-S(BMP100)); S=dt sum((Q-mean A)^2)+2/dt sum((Q_n-Q_previous)^2)',
        throughput_counting='Population mean absolute individual battery power, not absolute aggregate power',
        terminal_rule='All start empty. Household/BESS have zero terminal value; BMP has exact zero terminal SOC, as in the previous definitions.',
        vpp_global_optimality_certified=False)
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    lines=['# Full battery penetration sweep','',
        'The paper is unchanged. Penetration is 10/25/50/75/100% of PV owners, not of all households. PV adoption is fixed at 3.6284%; alpha=2 kWh/kWp, C-rate=0.5, 1,000 time intervals and 141 state nodes per dimension.',
        '', 'All models have identical exogenous demand/PV and matched aggregate battery energy and power at each penetration. Type-specific calibrated clipped-lognormal initial laws are integrated analytically onto the demand grid, shared by owners and nonowners, and propagated with the HJB-consistent forward operator. These runs therefore replace the previous sparse particle approximation for this comparison; they are not a reproduction of the old affine-price figure.',
        '', 'The common cost is physical thermal generation plus the original water opportunity cost plus 0.003 R$/kWh of absolute individual battery throughput. It excludes the operator regularizer, retail bills, quadratic exchange and control penalties, capital costs, and fixed-generation cost constants. Those constants do not affect within-day comparisons because fixed generation is unchanged.',
        '', 'Duck attenuation uses flatness plus ramp stress; throughput is excluded from the attenuation axis and charged on the cost axis. The denominator is fixed at the 100% PV-owner BMP improvement. Values are not clipped. The former stress-plus-throughput metric is also saved as legacy_recovery_percent.',
        '', '| Method | 10% | 25% | 50% | 75% | 100% |', '|---|---:|---:|---:|---:|---:|']
    for method in methods:
        subset=[r for r in rows if r['method']==method]
        lines.append('| '+LABELS[method]+' | '+' | '.join(f"{r['common_cost']:.4f} / {r['recovery_percent']:.1f}%" for r in subset)+' |')
    lines += ['',f"Entries are daily common cost (R$/household) / common-reference recovery. No-battery cost: {base['common_cost']:.6f}.",
        '', 'MFG and BESS solve fresh HJB problems at each price update. VPP uses objective-decreasing correction of feasible complete-policy mixtures, with HJB best-response gaps and two perturbation probes per penetration. These verify first-order numerical optimality, not a global VPP optimum. BMP solves its existing convex flatness+ramp+0.02*throughput objective directly as a QP, avoiding its former control-grid approximation.',
        '', 'The household quadratic command penalty is removed (beta=0). Exchange weights are preserved using the independent scale chi=0.16/battery-owner population share and gamma_k=chi/P_k^2. The aggregate BESS effort weight remains 0.16. These optimization incentives do not enter the common physical-cost axis.' if exchange_only else 'Historical exchange and command penalties are retained.',
        '', 'Terminal treatment remains as previously defined: initial storage is zero; household/BESS terminal value is zero; BMP has hard zero terminal storage. Terminal energy is explicitly reported. This is a comparison of the specified incentive structures, not identical objective functions or a global-efficiency theorem.',
        '', 'Figures: cost_vs_recovery.png, net_load_trajectories.png, storage_trajectories.png, penetration_metrics.png. Full dispatch/price/control trajectories and convergence records are stored under each penetration folder.']
    lines += ['', '## Convergence', '', '| PV owners with batteries | MFG iterations / price residual | VPP iterations / policy gap | BESS iterations / price residual |', '|---|---:|---:|---:|']
    for r in diagnostics:
        lines.append(f"| {r['penetration_percent']}% | {r['mfg_iterations']} / {r['mfg_price_residual']:.2e} | {r['vpp_iterations']} / {r['vpp_first_order_gap']:.2e} | {r['bess_iterations']} / {r['bess_price_residual']:.2e} |")
    lines += ['', 'Price residuals are unrelaxed residuals in R$/kWh; policy gaps are in R$/household. All VPP accepted objectives were nonincreasing. The two perturbation probes passed at each penetration. These are finite-grid numerical checks, not proofs of continuous-model convergence or global VPP optimality.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    snapshot=out/('source_snapshot_final' if (out/'final_source_hashes.json').exists() else 'source_snapshot');snapshot.mkdir(exist_ok=True)
    for file in Path(__file__).parent.iterdir():
        if file.suffix in ('.py','.jl','.md'):shutil.copyfile(file,snapshot/file.name)
    shutil.copyfile(ROOT/'model_extensions/numerical_audit/adjoint_forward.jl',snapshot/'adjoint_forward.jl')
    print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
