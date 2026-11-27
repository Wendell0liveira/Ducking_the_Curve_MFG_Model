"""Plot raw LP prices as steps and report all data-resolution qualifications."""
from run import *
import html

COL={'fine':'#c45a15','old':'#886298','current':'#007d73','hourly':'#979da4','demand':'#344957','five':'#287ea2'}
def load(label,method='tou',pct=25):return np.load(OUT/f'{label}_{method}_{pct}.npz')
def price(ax,d,color,label,lw=1.6,ls='-'):
    ax.stairs(d['price']*SCALE/1000,d['edges'],baseline=None,color=color,lw=lw,ls=ls,label=label)
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=180);fig.savefig(OUT/f'{name}.svg');plt.close(fig)
def style(ax):ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.grid(alpha=.16)

def main():
    plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    summary=json.loads((OUT/'hourly_envelope_summary.json').read_text())
    old=np.genfromtxt(PREVIOUS/'example_full_resolution.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    results=[];csvrows=[]
    for pct,method in [(25,'tou'),(100,'mfg'),(100,'vpp')]:
        current=read(pct,method);former=old[(old['ownership_pct']==pct)&(old['method']==method)]
        fine=load('hramp_1000_800',method,pct);five=load('hramp_288_800',method,pct)
        hourly=np.genfromtxt(PREVIOUS/'hourly_comparison.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
        h=hourly[(hourly['ownership_pct']==pct)&(hourly['method']==method)]
        fig,ax=plt.subplots(2,1,figsize=(10,7.8),sharex=True)
        fig.subplots_adjust(left=.11,right=.97,top=.90,bottom=.23,hspace=.33)
        fig.suptitle(f'{method.upper()} | {pct}% of PV owners have batteries',weight='bold',fontsize=15)
        ax[0].plot(current['hour'],current['Q'],color=COL['demand'],lw=2)
        ax[0].set(title='Saved demand and battery controls held fixed',ylabel='Net demand\n(kW / household)')
        ax[1].plot(former['hour'],former['former_operator_same_demand_brl_kwh'],color=COL['old'],ls='--',lw=1.7,label='Former broad smoothing, same demand')
        ax[1].plot(current['hour'],current['market_price'],color=COL['current'],lw=1.5,label='Current simple operator (1/200)')
        ax[1].stairs(h['richer_scaled_price_brl_kwh'],np.arange(25),baseline=None,color=COL['hourly'],lw=1.3,label='Previous richer hourly LP')
        price(ax[1],fine,COL['fine'],'Regional exact LP: 1,000 time steps',2)
        ax[1].set(title='Finer time grid + finer cost blocks + four interconnected subsystems',ylabel='Comparable price signal\n(R$ / kWh)',xlabel='Hour')
        for a in ax:style(a)
        hh,ll=ax[1].get_legend_handles_labels();fig.legend(hh,ll,loc='lower center',bbox_to_anchor=(.53,.045),ncol=2,fontsize=8.8)
        fig.text(.5,.017,'Exact LP prices; no smoothing. Subhourly power is reconstructed from hourly ONS inputs. Same price multiplier 2.9606.',ha='center',fontsize=8)
        save(fig,f'comparison_{method}_{pct}')
        results.append(dict(case=f'{method.upper()} {pct}%',low=float(min(fine['price'])*SCALE/1000),high=float(max(fine['price'])*SCALE/1000)))
        for t in range(1000):
            csvrows.append(dict(case=method,ownership_pct=pct,hour_start=fine['edges'][t],duration_hours=.024,
                saved_household_demand_kw=float(current['Q'][t]),current_price=float(current['market_price'][t]),
                former_price_same_demand=float(former['former_operator_same_demand_brl_kwh'][t]),
                fine_regional_price=float(fine['price'][t]*SCALE/1000),wholesale_brl_mwh=float(fine['price'][t]),
                north_brl_mwh=float(fine['price_regions'][0,t]),northeast_brl_mwh=float(fine['price_regions'][1,t]),
                southeast_brl_mwh=float(fine['price_regions'][2,t]),south_brl_mwh=float(fine['price_regions'][3,t])))
    csvwrite('comparison_1000_steps.csv',csvrows)
    # Three independent sources of discreteness, using the same regional model.
    fig,axes=plt.subplots(3,1,figsize=(11,10.2),sharex=True,layout='constrained')
    for label,c,l in [('hramp_24_80','#9299a2','24 steps (hourly)'),('hramp_48_80','#a078ab','48 steps (30 min)'),('hramp_288_80','#197d90','288 steps (5 min)')]:
        price(axes[0],load(label),c,l)
    axes[0].set_title('1. Refine time only: 80 hydro cost segments per subsystem')
    for label,c,l in [('hramp_288_80','#9299a2','80 cost segments'),('hramp_288_800',COL['fine'],'800 cost segments')]:price(axes[1],load(label),c,l)
    axes[1].set_title('2. Refine cost blocks only: fixed 5-minute grid')
    for label,c,l in [('hramp_288_800',COL['five'],'288 steps (5 min)'),('hramp_1000_800',COL['fine'],'1,000 steps (1.44 min)')]:price(axes[2],load(label),c,l)
    axes[2].set_title('3. Check time refinement: fixed 800 cost segments per subsystem')
    for ax in axes:style(ax);ax.set_ylabel('R$ / kWh');ax.legend(fontsize=9,ncol=3)
    axes[-1].set_xlabel('Hour');save(fig,'why_it_was_stepped')
    # Display ramp interpretation sensitivity explicitly; do not clip spikes.
    fig,axs=plt.subplots(2,1,figsize=(11,7.5),sharex=True,layout='constrained')
    for ax,(pct,method) in zip(axs,[(25,'tou'),(100,'mfg')]):
        price(ax,load('regional_1000_800',method,pct),'#a078ab','Hourly changes extrapolated to minute ramp limits',1.1)
        price(ax,load('hramp_1000_800',method,pct),COL['fine'],'Hourly empirical limits applied to hourly averages',1.8)
        ax.set(title=f'{method.upper()}, {pct}% ownership — same 1,000-step grid',ylabel='R$ / kWh');style(ax);ax.legend(fontsize=9)
    axs[-1].set_xlabel('Hour');save(fig,'ramp_interpretation_sensitivity')
    # Native measured half-hourly prices need not resemble a smooth daily curve.
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),sharey=True,layout='constrained')
    regional_data=json.loads((HERE/'data/regional.json').read_text())
    for ax,day in zip(axes,['2024-09-05','2024-09-21','2024-09-28']):
        p=OUT/f'validation_hourly_{day}.npz'
        observed=np.array(regional_data['household_region_weights'])@np.array(regional_data['days'][day]['cmo_brl_mwh'])
        ax.stairs(observed,np.linspace(0,24,49),baseline=None,color='#304a78',label='Observed ONS CMO (30 min)',lw=1.5)
        if p.exists():
            d=np.load(p)
            ax.stairs(d['model'],np.linspace(0,24,49),baseline=None,color=COL['fine'],label='Regional LP baseline',lw=1.5)
        else:ax.text(.5,.65,'Model infeasible under\nempirical operating envelopes',transform=ax.transAxes,ha='center',color='#a34c28',fontsize=10)
        ax.set_title(day+(' (original fit period)' if day.endswith('05') else ' (outside fit period)'));style(ax);ax.set_xlabel('Hour')
    axes[0].set_ylabel('Raw wholesale price (R$ / MWh)');axes[0].legend(fontsize=8)
    save(fig,'ons_native_price_validation')
    fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
    d=load('hramp_1000_800');colors=['#289b8f','#dba735','#8549a8','#2870a5']
    for r,(name,color) in enumerate(zip(['North','Northeast','Southeast / Centre-West','South'],colors)):
        ax.stairs(d['price_regions'][r],d['edges'],baseline=None,color=color,label=name,lw=1.2)
    ax.set(title='Regional wholesale prices, same ToU demand (25% ownership)',ylabel='R$ / MWh',xlabel='Hour');style(ax);ax.legend(fontsize=9,ncol=2)
    save(fig,'regional_prices')
    # All saved mechanisms, same more finely resolved model.
    fig,axes=plt.subplots(5,5,figsize=(16,12),sharex=True,sharey=True)
    fig.subplots_adjust(left=.07,right=.98,top=.92,bottom=.08,hspace=.23,wspace=.15)
    for i,method in enumerate(METHODS[1:]):
        for j,pct in enumerate(PCTS):
            ax=axes[i,j];current=read(pct,method)
            ax.plot(current['hour'],current['market_price'],color=COL['current'],lw=1)
            price(ax,load('hramp_288_800',method,pct),COL['fine'],'Regional 5-minute LP',1.2)
            style(ax)
            if i==0:ax.set_title(f'{pct}% ownership',fontsize=10)
            if j==0:ax.set_ylabel(method.upper()+'\nR$ / kWh')
            if i==4:ax.set_xlabel('Hour')
    fig.suptitle('Same saved demands: current price (green) and finer regional LP (orange)',fontsize=15)
    fig.text(.5,.02,'All ownership percentages refer to PV owners. These are fixed-demand dispatch replays, not new equilibria.',ha='center',fontsize=10)
    save(fig,'all_mechanisms_5min')
    # Short local reading page, with links to reproducible model and data.
    ranges=''.join(f"<tr><td>{r['case']}</td><td>{r['low']:.3f}–{r['high']:.3f}</td></tr>" for r in results)
    validation=''.join((f"<tr><td>{v['day']}</td><td>{v['rmse_brl_mwh']:.1f}</td><td>{v['observed_peak']:.1f}</td><td>{v['model_peak']:.1f}</td></tr>"
                       if v['feasible'] else f"<tr><td>{v['day']}</td><td colspan='3'>Infeasible under empirical operating envelopes</td></tr>") for v in summary['validation'])
    refinements=''.join(f"<li>{r['method'].upper()} {r['ownership']}%: {r['a']} → {r['b']}: hourly price MAE {r['price_hourly_mae_brl_mwh']:.3f} R$/MWh; objective change {r['objective_relative_change_pct']:.5f}%.</li>" for r in summary['comparisons'])
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finer ONS-informed dispatch comparison</title><style>
body{{font:17px/1.55 system-ui,sans-serif;color:#223743;background:#f1f4f5;margin:0}}main{{max-width:1100px;background:white;margin:auto;padding:35px 5% 70px}}
h1{{font-size:37px;line-height:1.15}}h2{{margin-top:36px}}img{{width:100%;height:auto}}a{{color:#087e78}}figure{{margin:28px 0}}
figcaption,.small{{font-size:14px;color:#5c6973}}table{{border-collapse:collapse;width:100%;font-size:15px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dbe3e7}}
.note{{background:#edf5f3;padding:18px;border-left:4px solid #087e78}}summary{{cursor:pointer;color:#087e78}}</style><main>
<p class="small">Separate experiment · 2 November 2026 · Saved household policies and paper unchanged</p>
<h1>Time steps, cost blocks, and the shape of dispatch prices</h1>
<p class="note">The previous staircase had three causes: hourly time steps, finite marginal-cost blocks,
and switches in binding operating constraints. Finer time steps reduce the first. More cost blocks reduce
the second. Neither guarantees continuous prices or reproduces the former entropy-smoothed economics.</p>
<p>The new test uses four interconnected Brazilian subsystems, four aggregate reservoirs, 42 flexible thermal plants,
800 hydro cost segments per subsystem and 64 water-cost segments per reservoir. Prices come directly from an
LP on a <b>1,000-step grid (1.44 minutes)</b>, with a 5-minute comparison and a 30-minute data check.</p>
<figure><img src="comparison_tou_25.png"><figcaption>Orange is the finer regional LP. Gray is the previous hourly richer LP.
Purple is the former broad smoothing repriced at the same demand; green is the current simple operator.</figcaption></figure>
<figure><img src="comparison_mfg_100.png"></figure>
<table><tr><th>Saved case</th><th>Fine LP price signal (R$/kWh)</th></tr>{ranges}</table>
<p>The national comparison uses a fixed weighted average of regional marginal prices and the same price
multiplier 2.9606. Regional allocation weights are based on training-period load shares, not measured household
counts. Raw wholesale units are supplied separately. No price series is interpolated or filtered.</p>
<h2>Separate the effects</h2><img src="why_it_was_stepped.png">
<ul>{refinements}</ul>
<h2>What was improved using ONS data</h2>
<p>Public ONS records now define regional stored energy, generation, availability and the four major interchange
corridors. Regional demand is generation plus observed net imports, with the saved household-demand change
distributed by fixed regional weights. The network uses an empirical envelope of historical flows; those bounds
are not official transmission ratings. Hydro utilization/water-value coefficients remain reduced-form proxies
from the earlier national fit, not official DECOMP future-cost cuts.</p>
<img src="regional_prices.png">
<h2>Why the ramp interpretation matters at fine resolution</h2>
<p>The inherited ramp parameters were measured from <b>hourly average generation changes</b>. Extrapolating
them as continuous minute-by-minute engineering ramp limits created very short spikes around tariff-driven
demand jumps. The main result enforces those empirical bounds on hourly averages, matching their measurement
scale. It does not claim knowledge of actual unit-level minute ramp rates. Both interpretations are shown below,
without clipping spikes. This is a change in constraint interpretation, not just a finer plotting grid.</p>
<img src="ramp_interpretation_sensitivity.png">
<h2>What remains inferred between observations</h2>
<p>Generation/load inputs in the archive are hourly. The public half-hourly verified-load API returned no
records for the September 2024 reference date. Fine-time power profiles are therefore reconstructed by
interpolating cumulative energy and differencing over each target interval. This preserves native hourly energy
at its knots and daily energy exactly; it adds no new observations. Availability remains at its observed hourly
resolution. Actual CMO is available at half-hour resolution.</p>
<p>Thus a visually continuous fine-grid price is partly the response to a reconstructed continuous physical
input curve. It is not empirical evidence that the official dispatch prices are smooth. The original 1,000-step
household demand itself is retained; tariff-driven demand jumps are not erased.</p>
<h2>Actual ONS prices and the remaining model mismatch</h2>
<p>CEPEL documents half-hour dispatch intervals and piecewise-linear/integer optimization in DESSEM. Official
prices can jump. The plots below compare the no-battery model against native half-hourly CMO, including two days
outside the original fitting period. No parameter was tuned against these comparison days.</p>
<img src="ons_native_price_validation.png">
<table><tr><th>Date</th><th>RMSE (R$/MWh)</th><th>Observed peak</th><th>Model peak</th></tr>{validation}</table>
<p><b>The added out-of-fit check on 21 September was infeasible under the empirical hourly envelopes.</b>
Those bounds were not relaxed to force a successful validation. All 30 requested saved-demand cases use
the original reference day and are feasible; this separate-day failure limits generalization.</p>
<p>The model is still an approximation: it omits individual hydro cascades, inflows and productivity functions,
binary unit commitment, detailed transmission security and the official multidimensional future-cost function.
The added regional structure alone does not establish better out-of-sample price accuracy.</p>
<h2>All saved cases and checks</h2><img src="all_mechanisms_5min.png">
<p>All {summary['regional_5min_cases']} saved demand cases were replayed at 5-minute resolution. The three principal
examples were also solved on the original 1,000-step grid. Independent power, energy, capacity, reserve and hourly
ramp checks passed. The {summary['price_checks']} one-sided marginal-price checks include the interval-duration
factor and demand-dependent reserve requirement. Maximum balance error: {summary['max_balance_error']:.2e} GW.</p>
<p><a href="comparison_1000_steps.csv">Full-resolution comparison data</a> · <a href="hourly_envelope_summary.json">Checks and sensitivity results</a> ·
<a href="methodology.md">Detailed model specification</a> · <a href="comparison_vpp_100.png">VPP example</a></p>
<p>Primary sources: <a href="https://dados.ons.org.br/dataset/intercambio-nacional">ONS interchange</a>,
<a href="https://dados.ons.org.br/dataset/ear-diario-por-subsistema">ONS regional stored energy</a>,
<a href="https://dados.ons.org.br/dataset/cmo-semi-horario">ONS half-hourly CMO</a>,
<a href="https://www.see.cepel.br/manual/libs/latest/modelos_computacionais/modelo_dessem.html">CEPEL DESSEM</a>,
<a href="https://see.cepel.br/manual/libs/latest/acoplamento_modelos/acoplamento_modelos.html">CEPEL future-cost coupling</a>.</p>
</main></html>'''
    (OUT/'report.html').write_text(page,encoding='utf-8')
    (OUT/'display_ranges.json').write_text(json.dumps(results,indent=2))
    if (HERE/'README.md').exists():(OUT/'methodology.md').write_text((HERE/'README.md').read_text(encoding='utf-8'),encoding='utf-8')
    print('PLOTS AND REPORT READY',OUT/'report.html',flush=True)

if __name__=='__main__':main()
