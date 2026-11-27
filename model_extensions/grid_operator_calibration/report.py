"""Generate static research figures and an offline, self-contained report."""
from pathlib import Path
import base64
import csv
import html
import json
import sys

ROOT=Path(__file__).resolve().parent
try:
    import matplotlib
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2] / ".local/python/solar_plot_dependencies"))
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from dispatch import GridOperator
from run import old_model

OUT=ROOT/'output'
BLUE='#2372a8';TEAL='#138474';ORANGE='#c87529';RED='#b44848';INK='#233448';GRAY='#7c8796'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True,
    'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


def step(ax,values,label,color,**kw):
    ax.stairs(values,np.arange(25),baseline=None,label=label,color=color,lw=1.8,**kw)


def main():
    s=json.loads((OUT/'summary.json').read_text());checks=json.loads((OUT/'verification.json').read_text())
    if not checks['passed']:raise ValueError('Verification must pass before reporting')
    op=GridOperator();r=op.solve();old=old_model(op.day)
    fig,axs=plt.subplots(2,2,figsize=(13,8.2),layout='constrained')
    for ax,key,obs,title in [(axs[0,0],'hydro','hydro_mw','Hydro generation'),(axs[0,1],'thermal','thermal_mw','Thermal generation')]:
        step(ax,np.array(op.data[obs])/1000,'ONS observed',INK)
        values=r[key] if key=='hydro' else r[key].sum(axis=0)+r['fixed']
        step(ax,values,'Revised operator',BLUE)
        step(ax,old[key],'Earlier operator',ORANGE,ls='--')
        ax.set(title=title,ylabel='GW',xlabel='Hour');ax.legend(fontsize=8)
    ax=axs[1,0]
    step(ax,op.data['cmo_brl_mwh'],'ONS load-weighted CMO',INK)
    step(ax,r['price'],'Revised wholesale price',BLUE)
    step(ax,old['price'],'Earlier operator',ORANGE,ls='--')
    ax.set(title='Prices vary, but observed spikes remain missing',ylabel='R$/MWh',xlabel='Hour');ax.legend(fontsize=8)
    coupling=np.genfromtxt(OUT/'household_grid_coupling.csv',delimiter=',',names=True)
    ax=axs[1,1]
    step(ax,r['load'],'Reference central grid requirement',INK)
    step(ax,coupling['baseline_kw_per_household']*op.cfg['households']/1e6,'Residential net exchange',TEAL)
    step(ax,coupling['background_grid_requirement_gw'],'Reconciled background',GRAY,ls='--')
    ax.set(title='Households embedded in the wider grid',ylabel='GW',xlabel='Hour');ax.legend(fontsize=8)
    fig.suptitle('Brazilian operator calibration | 5 September 2024',fontsize=17,fontweight='bold')
    save(fig,'reference_dispatch')
    hourly=np.genfromtxt(OUT/'hourly_validation.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    held=hourly[hourly['date']>='2024-09-21'];xx=np.arange(len(held))/24+21
    fig,axs=plt.subplots(2,1,figsize=(13,7.3),sharex=True,layout='constrained')
    for col,label,color in [('observed_hydro_gw','ONS hydro',INK),('hydro_gw','Revised hydro',BLUE)]:
        axs[0].plot(xx,held[col],label=label,color=color,lw=1.5)
    axs[0].set(ylabel='Hydro (GW)',title='Hourly hydro tracks the observed daily cycle');axs[0].legend()
    axs[1].plot(xx,held['observed_cmo_brl_mwh'],label='ONS load-weighted CMO',color=INK,lw=1.5)
    axs[1].plot(xx,held['wholesale_brl_mwh'],label='Revised price',color=BLUE,lw=1.5)
    axs[1].set(ylabel='R$/MWh',xlabel='September 2024 — evaluation days',title='Large price events remain outside this aggregate model')
    axs[1].legend();axs[1].set_xticks(np.arange(21,31));axs[1].set_xlim(21,31)
    fig.suptitle('Chronological evaluation | coefficients fitted on 1–20 September',fontsize=16,fontweight='bold')
    save(fig,'holdout_validation')
    scenarios=np.genfromtxt(OUT/'scenario_trajectories.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    base=scenarios[scenarios['case']=='baseline'];batt=scenarios[scenarios['case']=='storage_12_gwh_90pct_roundtrip']
    fig,axs=plt.subplots(3,1,figsize=(11.5,9),sharex=True,layout='constrained')
    step(axs[0],base['grid_requirement_gw'],'Baseline',INK)
    step(axs[0],batt['grid_requirement_gw'],'With illustrative storage schedule',TEAL)
    axs[0].set(ylabel='Grid load (GW)',title='12 GWh charged at midday; 10.8 GWh returned in the evening');axs[0].legend()
    step(axs[1],batt['hydro_gw']-base['hydro_gw'],'Hydro response',BLUE)
    step(axs[1],batt['thermal_gw']-base['thermal_gw'],'Thermal response',ORANGE)
    axs[1].axhline(0,color=GRAY,lw=.7);axs[1].set(ylabel='Generation change (GW)',title='Hydro supplies most of the short-run adjustment');axs[1].legend()
    step(axs[2],base['wholesale_brl_mwh'],'Baseline',INK)
    step(axs[2],batt['wholesale_brl_mwh'],'With storage',TEAL)
    axs[2].set(ylabel='R$/MWh',xlabel='Hour',title='Redispatch and prices respond to the shifted load');axs[2].legend()
    fig.suptitle('Storage response | fixed supply parameters',fontsize=17,fontweight='bold')
    save(fig,'storage_response')
    metrics=s['holdout']
    rows=[('Daily hydro energy MAPE',f"{metrics['old_hydro_daily_mape_percent']:.2f}%",f"{metrics['hydro_daily_mape_percent']:.2f}%"),
          ('Hourly hydro MAE',f"{metrics['old_hydro_hourly_mae_gw']:.2f} GW",f"{metrics['hydro_hourly_mae_gw']:.2f} GW"),
          ('Hourly CMO RMSE',f"{metrics['old_cmo_rmse_brl_mwh']:.1f} R$/MWh",f"{metrics['cmo_rmse_brl_mwh']:.1f} R$/MWh")]
    table=''.join('<tr>'+''.join(f'<td>{html.escape(x)}</td>' for x in row)+'</tr>' for row in rows)
    def picture(name,alt):
        data=base64.b64encode((OUT/(name+'.png')).read_bytes()).decode()
        return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{data}"></figure>'
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Brazilian grid operator — calibration and validation</title><style>
body{{font-family:system-ui,sans-serif;margin:0;color:#233448;background:#edf2f6;line-height:1.6}}
main{{max-width:1120px;margin:30px auto;background:white;padding:44px;border-radius:12px}}
h1{{font-size:34px;line-height:1.2}}h2{{margin-top:36px;font-size:23px}}p{{max-width:950px}}
.tag{{color:#138474;font-weight:650;letter-spacing:.06em;font-size:13px}}.note{{background:#fff5e8;border-left:4px solid #c87529;padding:15px 20px}}
table{{border-collapse:collapse;width:100%;margin:22px 0}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #dce3ea}}th{{background:#f0f4f7}}
figure{{margin:25px 0}}img{{width:100%;height:auto}}a{{color:#2372a8}}code{{font-size:13px}}li{{margin:7px 0}}
@media(max-width:700px){{main{{padding:20px;margin:0}}h1{{font-size:28px}}}}
</style><main><div class="tag">MODEL REVISION · CONDITIONAL ONS BACKTEST · SEPTEMBER 2024</div>
<h1>A more realistic operator for the household flexibility model</h1>
<p>The revised operator embeds household net exchange in the national central-generation requirement, uses 42 thermal plants with hourly availability and applicable weekly costs, and limits output changes across hours. It substantially improves the observed hydro/thermal split. Price spikes remain a clear limitation.</p>
<table><thead><tr><th>Ten-day evaluation metric</th><th>Earlier operator</th><th>Revised operator</th></tr></thead><tbody>{table}</tbody></table>
<p>Fit: 1–20 September. Evaluation: 21–30 September, with frozen fitted coefficients and operating-envelope parameters. The earlier comparator is the historical national version of the three-block operator, without its residential rescaling or retail multiplier. A previous-day hourly CMO predictor has RMSE {metrics['persistence_cmo_rmse_brl_mwh']:.1f} R$/MWh; the price improvement over that simple benchmark is small. The feasibility formulation was debugged against this replay, so it is not a pristine prospective test.</p>
<div class="note"><strong>Interpretation:</strong> this is a conditional historical replay, using observed availability, renewable production and the unmodeled thermal residual. It is not a day-ahead forecast, a transmission model, or a newly solved household equilibrium. The current manuscript equilibrium figures still use the earlier operator.</div>
<h2>What changed</h2><ul>
<li><strong>Consistent grid scale.</strong> The same household count converts both power and energy. Background grid requirement is held fixed when household storage changes net exchange. Existing rooftop PV is not subtracted twice.</li>
<li><strong>Plant detail.</strong> Individual CVUs replace three averaged thermal costs. Hourly availability replaces constant mean capacity. The flexible matched basket covers {100*metrics['matched_thermal_energy_fraction']:.1f}% of held-out thermal energy; the remaining observed thermal output is fixed.</li>
<li><strong>Operating continuity.</strong> Training-derived ramp and minimum-output envelopes include the starting dispatch. A previously offline/reduced unit is not forced to restart at a training minimum. These are empirical approximations, not plant engineering specifications or binary unit commitment.</li>
<li><strong>Hydro opportunity cost.</strong> A nonnegative fit to hourly CMO depends on hydro utilization and prior-day reservoir depletion. No observed daily hydro-energy equality or fitted release kink is imposed. Its components are reduced-form costs, not separately identified physical water values.</li>
<li><strong>Reserve and prices.</strong> Reserve must have both headroom and 15-minute deliverability. The 3% requirement is a scenario assumption; it does not set baseline prices. The old 2.9606 retail-scale multiplier is removed from wholesale prices.</li></ul>
{picture('reference_dispatch','Observed and modeled dispatch, wholesale prices and household embedding on the reference day')}
<h2>Validation against real grid behavior</h2>
<p>Hydro follows most of the daily adjustment while thermal output moves more slowly. Thermal and hydro aggregate errors are algebraically linked by the common power balance, so they are not independent validation statistics. The late-month high-price events remain poorly represented by a national model without transmission or detailed commitment constraints.</p>
<p><strong>A harder benchmark:</strong> yesterday's same-hour thermal output has aggregate MAE {metrics['persistence_thermal_hourly_mae_gw']:.2f} GW, below this model's {metrics['thermal_hourly_mae_gw']:.2f} GW. Individual matched-plant normalized absolute error is {100*metrics['plant_normalized_absolute_error']:.1f}%. Thus better aggregate agreement against the earlier operator does not establish accurate plant schedules or a better thermal forecast.</p>
{picture('holdout_validation','Held-out hourly hydro and marginal costs, September 21 to 30')}
<h2>What storage does to the operator</h2>
<p>The illustrative schedule charges at 2 GW for six midday hours and discharges at 2.7 GW for four evening hours, with 90% round-trip efficiency. The same fleet is redispatched throughout. A separate replay also accepts the existing saved household BESS trajectory; neither test changes household calibration.</p>
{picture('storage_response','Operator generation and wholesale-price response to a fixed storage schedule')}
<h2>Checks and remaining identification gaps</h2>
<p>All 30 daily dispatches are feasible. {checks['marginal_price_checks']} one-sided marginal-price checks and {checks['convex_support_and_monotonicity_checks']} convexity/monotonicity checks pass, including a scarcity case where the reserve constraint affects marginal prices. Maximum daily balance residual is {s['numerical_checks']['balance_error_gw']:.2g} GW. The price is the derivative of the complete objective, including demand-dependent reserve requirements.</p>
<p>The 5% fast-reserve sensitivity is infeasible under the fitted ramp envelope and is reported as such. This diagnoses the scenario/envelope combination; it is not evidence that the real SIN cannot supply 5% reserves. Doubling the hydro segments checks the piecewise-linear approximation. Water costs at 80% and 120%, minima removed and ramps removed are included in the saved sensitivity table.</p>
<p>A training-only search for a cost of departing from the prior-day thermal schedule reduces individual-plant error in a sensitivity case to {100*metrics['commitment_proxy_plant_normalized_absolute_error']:.1f}%. But its optimum lies at the upper search boundary (1,600 R$/MWh), so that coefficient is not identified and is <strong>excluded from the main calibration</strong>. The saved experiment points to missing commitment information; it does not justify inventing a large physical adjustment cost.</p>
<p>Next physical data needed: subsystem transfer limits and congestion; plant commitment and engineering ramps; uncurtailed renewable potential; and official DECOMP future-cost information. A full seasonal sample is also needed. Renewable cuts here mean additional cuts from observed output. Uncosted fixed thermal generation is excluded from reported cost levels; hydro opportunity costs are not fuel expenditures.</p>
<h2>Sources and reproduction</h2>
<p>Archived ONS inputs are hash-verified. Sources: <a href="https://dados.ons.org.br/dataset/balanco-energia-subsistema">hourly energy balance</a>, <a href="https://dados.ons.org.br/dataset/geracao-usina-2">plant generation</a>, <a href="https://dados.ons.org.br/dataset/disponibilidade_usina">plant availability</a>, <a href="https://dados.ons.org.br/dataset/cvu-usitermica">thermal CVU</a>, <a href="https://dados.ons.org.br/dataset/ear-diario-por-ree-reservatorio-equivalente-de-energia">stored energy</a>, and <a href="https://dados.ons.org.br/dataset/cmo-semi-horario">semi-hourly CMO</a>. <a href="https://www.cepel.br/linhas-de-pesquisa/dessem/">CEPEL's DESSEM description</a> provides the operational context for ramping, commitment, reserves and network constraints; this reduced model implements only a subset.</p>
<p>Run <code>prepare.py → run.py → verify.py → report.py</code> in <code>model_extensions/grid_operator_calibration</code>. Model equations, units, data roles, API and integration boundary are in the accompanying README. CSV results, parameter files and verification records are saved beside this report.</p>
</main></html>'''
    (OUT/'report.html').write_text(doc,encoding='utf-8')
    print(OUT/'report.html')


if __name__=='__main__':main()
