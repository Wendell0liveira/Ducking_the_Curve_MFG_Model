"""Validate the regional campaign and regenerate its main paper figures."""
from campaign import *
from reporting import average as report_average,terms as report_terms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL=dict(tou='#dc9700',mfg='#008c73',vpp='#7b2cbf',bess='#0072a8',bmp='#cc3311',baseline='#555555')
LAB=dict(tou='ToU',mfg='MFG',vpp='VPP',bess='BESS',bmp='BMP',baseline='No battery')
METHODS=['baseline','tou','mfg','vpp','bess','bmp'];PCTS=[10,25,50,75,100]
def arr(path):return np.genfromtxt(path,delimiter=',',names=True,ndmin=1)
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def reference_figures(require_saved_validation=True):
    """Compact paired trajectory figures from the certified saved campaign."""
    if require_saved_validation:assert json.loads((OUT/'validation.json').read_text())['passed']
    plt.rcParams.update({'font.size':10,'axes.titlesize':10,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42})
    shades=plt.cm.viridis(np.linspace(.05,.85,5));hours=np.arange(REPORT_STEPS)*REPORT_DT
    for field,ylabel,name in [('Q','Net demand (kW / household)','net_load_trajectories'),
            ('price','Operator price (R$ / kWh)','price_trajectories')]:
        fig,axs=plt.subplots(2,3,figsize=(8.3,3.65),sharex=True,sharey=True,layout='constrained')
        filename='trajectory.csv' if field=='Q' else 'dispatch.csv'
        base=arr(OUT/'pvowner10pct/baseline'/filename)
        basevalues=report_average(base['Q'],base['hour']) if field=='Q' else base['price']
        for ax,method in zip(axs.flat,METHODS[1:]):
            for pct,color in zip(PCTS,shades):
                source=OUT/f'pvowner{pct}pct'/method/filename
                if field=='price' and not source.exists():continue
                d=arr(source)
                values=report_average(d['Q'],d['hour']) if field=='Q' else d['price']
                ax.plot(hours,values,color=color,lw=1.3,label=f'{pct}%')
            ax.plot(hours,basevalues,color='.4',ls='--',lw=1,label='No battery')
            ax.set(title=LAB[method],xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.18)
        axs.flat[-1].axis('off')
        axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center',
            title='PV owners with batteries',frameon=False,fontsize=8,title_fontsize=8)
        if field=='Q':axs[0,0].set_ylim(bottom=min(0,axs[0,0].get_ylim()[0]))
        fig.supxlabel('Hour',fontsize=10);fig.supylabel(ylabel,fontsize=10)
        save(fig,name)

def main():
    if '--figures-only' in sys.argv:
        reference_figures();return
    assert all((OUT/f'pvowner{p}pct/complete.json').exists() for p in PCTS),'Campaign not complete'
    design=json.loads((OUT/'design.json').read_text());n=design['operator_intervals']
    op=core.Operator(n=n,blocks=800,regional=True,ramp_mode='hourly_average')
    baseline=arr(OUT/'pvowner10pct/baseline/trajectory.csv')['Q'];dt=.024
    q0=core.average_saved(baseline,np.arange(1000)*dt,op.edges)
    report_baseline=report_average(baseline,np.arange(HOUSEHOLD_STEPS)*dt)
    rows=[];data={};lpchecks=[];numerical=[]
    for pct in PCTS:
        folder=OUT/f'pvowner{pct}pct'
        for method in METHODS:
            row=next(csv.DictReader((folder/method/'summary.csv').open()))
            row={k:(v if k in ['method','converged'] else float(v)) for k,v in row.items()}
            assert row['converged'].lower()=='true'
            for key,expected in dict(entropy=ENTROPY,barrier=BARRIER,operator_steps=OPERATOR_STEPS,
                    household_steps=HOUSEHOLD_STEPS,Nb=NB,Nd=ND,reporting_steps=REPORT_STEPS).items():
                assert row[key]==expected,(pct,method,key,row[key],expected)
            d=arr(folder/method/'trajectory.csv');data[pct,method]=d
            assert len(d)==HOUSEHOLD_STEPS and max(abs(d['hour']-np.arange(HOUSEHOLD_STEPS)*dt))<1e-11
            assert max(abs(d['Q']-baseline-d['power']))<1e-9
            assert max(abs(d['B_end']-d['B_start']-dt*d['power']))<1e-8
            assert min(d['B_start'])>-1e-9 and max(d['B_end'])<row['capacity_kwh']+1e-8
            assert max(abs(d['power']))<row['power_kw']+1e-8
            assert min(d['absolute_power']-abs(d['power']))>-1e-9
            assert row['balance_error']<1e-8 and row['operator_stationarity']<1e-8
            assert row['reserve_margin_gw']>0
            assert abs(row['common_cost']-row['physical_cost']-row['throughput_cost'])<1e-10
            assert abs(row['physical_cost']-row['thermal_cost']-row['water_cost']-row['hydro_flexibility_cost'])<1e-10
            assert abs(row['collective_bill_objective']-(dt*d['market_price']@d['Q']+row['local_penalty']))<1e-8
            dispatch=arr(folder/method/'dispatch.csv')
            assert len(dispatch)==OPERATOR_STEPS and max(abs(dispatch['hour']-op.edges[:-1]))<1e-11
            assert max(abs(dispatch['national_grid_requirement_gw']-dispatch['hydro_gw']-
                           dispatch['thermal_gw']-dispatch['wind_gw']-dispatch['solar_gw']))<1e-8
            if method=='baseline':
                assert max(abs(d['market_price']-data[10,'baseline']['market_price']))<1e-6
                assert abs(row['physical_cost']-float(next(csv.DictReader((OUT/'pvowner10pct/baseline/summary.csv').open()))['physical_cost']))<1e-8
            if method in ['mfg','vpp','bess']:
                cert=json.loads((folder/method/'summary.json').read_text())
                assert cert['converged'] and cert['fresh_hjb_gap']<=1e-8
                if method!='vpp':assert cert['signal_residual']<=1e-6
                numerical.append(dict(penetration=pct,method=method,iterations=cert['iterations'],
                    residual=cert['signal_residual'],fresh_hjb_gap=cert['fresh_hjb_gap']))
                physical=np.load(folder/method/'solution.npz')
                qop=core.average_saved(d['Q'],d['hour'],op.edges)
                supply=physical['hydro']+op.fixed+physical['wind']+physical['solar']+op.incidence@physical['flow']
                for region in range(4):supply[region]+=physical['thermal'][op.plant_regions==region].sum(axis=0)
                assert np.max(abs(supply-op.household_load(qop,q0)))<1e-8
                resource=np.vstack([physical['hydro'],physical['thermal']])
                assert np.max(resource-op.caps)<1e-8 and np.min(resource-op.lower)>-1e-8
                hourly=resource@op.hour_average.T;cap_hour=op.caps@op.hour_average.T
                change=np.diff(np.c_[op.initial,hourly],axis=1)
                previous=np.c_[np.maximum(op.initial,cap_hour[:,0]),cap_hour[:,:-1]]
                assert np.max(change-op.up[:,None])<1e-8
                assert np.max(-change-np.maximum(op.down[:,None],previous-cap_hour))<1e-8
                assert np.min(physical['reservoir'])>-1e-8
                assert np.max(abs(physical['flow'])-op.flow_caps[:,None])<1e-8
            q=core.average_saved(d['Q'],d['hour'],op.edges)
            lp=op.solve(op.household_load(q,q0));op.check(lp)
            price=arr(folder/method/'dispatch.csv')['price']
            exact=lp['price']*2.9606004068267104/1000
            lpchecks.append(dict(penetration=pct,method=method,price_mae=float(np.mean(abs(price-exact))),
                price_max_error=float(max(abs(price-exact))),smooth_physical_cost=row['physical_cost'],
                lp_cost=float(lp['objective']/op.cfg['households']*1e6),
                signed_cost_difference_pct=float(100*(row['physical_cost']/(lp['objective']/(op.cfg['households']/1e6))-1))))
            row.update(penetration_percent=pct,metric_minutes=60*REPORT_DT,
                **report_terms(report_average(d['Q'],d['hour']),report_baseline))
            if method=='bmp':
                qp=json.loads((folder/'bmp_qp_diagnostics.json').read_text())
                assert qp['reporting_steps']==REPORT_STEPS and qp['household_steps']==HOUSEHOLD_STEPS
                assert abs(qp['objective']-row['shape_stress']-.02*dt*sum(abs(d['power'])))<1e-8
            rows.append(row)
            print('CHECKED',pct,method,flush=True)
    base=next(r for r in rows if r['method']=='baseline')
    full=next(r for r in rows if r['method']=='bmp' and r['penetration_percent']==100)
    denominator=base['shape_stress']-full['shape_stress'];assert denominator>0
    for row in rows:
        row['recovery_percent']=100*(base['shape_stress']-row['shape_stress'])/denominator
        row['cost_saving_percent']=100*(base['common_cost']-row['common_cost'])/base['common_cost']
    savecsv(OUT/'sweep_summary.csv',rows);(OUT/'sweep_summary.json').write_text(json.dumps(rows,indent=2))
    savecsv(OUT/'same_demand_lp.csv',lpchecks);savecsv(OUT/'convergence_summary.csv',numerical)
    from plot_cost import plot_cost
    plot_cost(rows,OUT,COL,LAB)
    reference_figures(require_saved_validation=False)
    shades=plt.cm.viridis(np.linspace(.05,.85,5))
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,method in zip(axes,['mfg','vpp','bess']):
        if method=='vpp':
            rr=[r for r in numerical if r['method']=='vpp']
            ax.semilogy([r['penetration'] for r in rr],[max(1e-17,r['fresh_hjb_gap']) for r in rr],marker='o',color=COL['vpp'])
            ax.axhline(1e-8,color='.4',ls='--',lw=.7)
            ax.set(title='VPP final first-order checks',xlabel='PV owners with batteries (%)',ylabel='Fresh-HJB gap (R$ / household)')
            ax.grid(alpha=.16);continue
        for pct,c in zip(PCTS,shades):
            h=list(csv.DictReader((OUT/f'pvowner{pct}pct/{method}/history.csv').open()))
            ax.semilogy([float(r['iteration']) for r in h],[max(1e-12,float(r['residual'])) for r in h],color=c,label=f'{pct}%')
        ax.axhline(1e-6,color='.4',ls='--',lw=.7);ax.set(title=LAB[method],xlabel='Fresh response iteration',ylabel='Unrelaxed signal residual (R$ / kWh)');ax.grid(alpha=.16)
    axes[-1].legend(fontsize=7);save(fig,'convergence')
    validation=dict(passed=True,cases=len(rows),household_quadratic_command_removed=True,household_cost_version='exchange_only_v2',
        operator='regional_ons_smooth',operator_steps=n,household_steps=1000,
        common_configuration=configuration(),configuration_signature=signature(),
        identical_case_discretizations=True,reporting_grid_minutes=5,bmp_uses_reporting_metric=True,
        maximum_balance_error=max(r['balance_error'] for r in rows),maximum_stationarity=max(r['operator_stationarity'] for r in rows),
        minimum_reserve_margin_gw=min(r['reserve_margin_gw'] for r in rows),
        maximum_price_mae_vs_lp=max(r['price_mae'] for r in lpchecks),maximum_price_error_vs_lp=max(r['price_max_error'] for r in lpchecks),
        maximum_absolute_cost_difference_pct=max(abs(r['signed_cost_difference_pct']) for r in lpchecks),
        note='Same-demand LP comparison, not a comparison of independently solved LP equilibria; finite secant cost and smooth physical curve are distinguished.')
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
