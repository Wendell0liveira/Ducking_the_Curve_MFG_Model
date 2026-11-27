"""Summarize successful tightened-smoothing runs; do not hide missing certificates."""
from pathlib import Path
import csv,json,sys
import run as base
np=base.np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=base.ROOT/'results/simulations/mfg_smoothing_tight_sweep_20261101'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
PCTS=[10,25,50,75,100]
CASES=['current','one_fifth','one_fiftieth','one_hundredth','one_twohundredth','original_lp']
LABELS=dict(zip(CASES,['Former setting','1/5','1/50','1/100','1/200','Original LP']))
COLORS={'current':'#bc4044','one_fiftieth':'#e39d34','one_hundredth':'#2877ba','one_twohundredth':'#079078','original_lp':'#222831'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'legend.frameon':False})

def main():
    rows=[];comparisons=[];type_rows=[];missing=[];data={}
    for pct in PCTS:
        folder=OUT/f'pvowner{pct}pct'
        for c in CASES:
            sf=folder/c/'summary.json'
            if not sf.exists():missing.append(dict(penetration=pct,case=c));continue
            s=json.loads(sf.read_text());assert s['converged'] and s['max_type_regret']<1e-8
            assert s['balance_error']<1e-8 and s['soc_error']<1e-8
            if c=='original_lp':assert s['price_support_gap']<1e-8
            else:assert s['residual']<1e-6
            rows.append(s);data[pct,c]=np.load(folder/c/'equilibrium.npz')
        if (pct,'original_lp') not in data:continue
        lp=data[pct,'original_lp'];slp=json.loads((folder/'original_lp/summary.json').read_text())
        tlp={r['type']:r for r in csv.DictReader((folder/'original_lp/types.csv').open())}
        for c in CASES[:-1]:
            if (pct,c) not in data:continue
            r=base.distance_to_lp(folder,c);r['penetration']=pct
            s=json.loads((folder/c/'summary.json').read_text())
            r.update(throughput_change_pct=100*(s['throughput']/slp['throughput']-1),
                peak_soc_change_pct=100*(s['peak_soc']/slp['peak_soc']-1),bill_delta=s['population_bill']-slp['population_bill'],
                price_residual=s['residual'],max_type_regret=s['max_type_regret'],iterations=s['iterations'])
            comparisons.append(r)
            for typ in csv.DictReader((folder/c/'types.csv').open()):
                t=typ['type'];P=float(typ['P']);a=data[pct,c]['type_'+t];b=lp['type_'+t]
                type_rows.append(dict(penetration=pct,case=c,type=t,bill=float(typ['bill']),lp_bill=float(tlp[t]['bill']),
                    bill_delta=float(typ['bill'])-float(tlp[t]['bill']),
                    power_rms_pct_limit=100*np.sqrt(np.mean((a[:,3]-b[:,3])**2))/P if P else 0.,
                    expected_charge_kwh=.012*np.sum(a[:,5]+a[:,3]),expected_discharge_kwh=.012*np.sum(a[:,5]-a[:,3])))
    if rows:base.savecsv(OUT/'equilibrium_summary.csv',rows)
    if comparisons:base.savecsv(OUT/'distance_to_lp.csv',comparisons)
    if type_rows:base.savecsv(OUT/'type_comparison.csv',type_rows)
    validation=dict(completed=len(rows),expected=30,missing=missing,all_converged=len(rows)==30,
       maximum_balance_error=max(r['balance_error'] for r in rows),maximum_type_regret=max(r['max_type_regret'] for r in rows),
       scope='Fixed numerical grid, original physical model; original LP and five smoothing strengths at five ownership levels')
    for c in ['one_hundredth','one_twohundredth']:
        subset=[r for r in comparisons if r['case']==c]
        validation[c]={'completed_comparisons':len(subset),'all_pass_screen':len(subset)==5 and all(r['screen_passed'] for r in subset),
          'max_price_mae':max((r['price_mae'] for r in subset),default=None),
          'max_population_bill_error_pct':max((r['population_bill_error_pct'] for r in subset),default=None),
          'max_type_bill_error_pct':max((r['max_type_bill_error_pct'] for r in subset),default=None),
          'max_type_mean_power_rms_pct_limit':max((r['max_type_mean_power_rms_pct_limit'] for r in subset),default=None)}
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))
    def plot_lines(ax,pct,field,include_current=True):
        for c in (['current'] if include_current else [])+['one_hundredth','one_twohundredth','original_lp']:
            if (pct,c) in data:
                a=data[pct,c];ax.plot(a['hour'],field(a),label=LABELS[c],color=COLORS[c],lw=1.6,ls='--' if c=='original_lp' else '-')
        ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.set_xlabel('Hour')
    fig,axs=plt.subplots(3,2,figsize=(11,6.7),layout='constrained')
    for pct,ax in zip(PCTS,axs.flat):
        plot_lines(ax,pct,lambda a:a['price']);ax.set(title=f'{pct}% of PV owners with batteries',ylabel='Price (R$ / kWh)')
    axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center')
    fig.savefig(FIG/'prices.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(3,2,figsize=(11,6.7),layout='constrained')
    for pct,ax in zip(PCTS,axs.flat):
        plot_lines(ax,pct,lambda a:a['aggregate'][:,3]);ax.set(title=f'{pct}% of PV owners with batteries',ylabel='Power (kW / population household)')
        ax.axhline(0,color='#aaa',lw=.6)
    axs.flat[-1].axis('off');axs.flat[-1].legend(*axs.flat[0].get_legend_handles_labels(),loc='center')
    fig.savefig(FIG/'aggregate_controls.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(5,3,figsize=(12,12),layout='constrained')
    for i,pct in enumerate(PCTS):
        for j,t in enumerate(['small_pv_battery','medium_pv_battery','large_pv_battery']):
            plot_lines(axs[i,j],pct,lambda a:a['type_'+t][:,3]);axs[i,j].set_ylabel(f'{pct}%: power (kW / owner)')
            if i==0:axs[i,j].set_title(['Small PV','Medium PV','Large PV'][j])
    axs[0,0].legend(fontsize=7)
    fig.savefig(FIG/'controls.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,6.4),layout='constrained')
    fields=[('price_mae','Mean absolute price error (R$ / kWh)'),('population_bill_error_pct','Population bill error (%)'),
      ('max_type_mean_power_rms_pct_limit','Largest type power RMS / power limit (%)'),('max_type_bill_error_pct','Largest type bill error (%)')]
    for ax,(key,label) in zip(axs.flat,fields):
        for c in ['current','one_fiftieth','one_hundredth','one_twohundredth']:
            rr=sorted([r for r in comparisons if r['case']==c],key=lambda r:r['penetration'])
            if rr:ax.semilogy([r['penetration'] for r in rr],[max(1e-9,r[key]) for r in rr],marker='o',color=COLORS[c],label=LABELS[c])
        ax.set(xlabel='PV owners with batteries (%)',ylabel=label);ax.set_xticks(PCTS)
    axs[0,0].legend(fontsize=8)
    fig.savefig(FIG/'errors.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
