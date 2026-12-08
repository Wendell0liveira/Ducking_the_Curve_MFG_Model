"""Read-only diagnostics for the existing new-PV attachment experiment.

No household or dispatch solves are run. All MFG curves use saved certified
solutions; the continuous ToU optimum is an explicitly analytical result.
"""
from new_pv_battery_threshold import *
from analyze import COL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ANALYSIS=EXPERIMENT/'analysis'
FIGURES=ANALYSIS/'figures'
DT=1/12
HOURS=np.arange(288)*DT
TRANSITIONS=np.array([5+40/60,7,17,18,21,22])
INPUTS={}


def track(path):
    path=Path(path).resolve()
    key=str(path.relative_to(ROOT));digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if key in INPUTS:assert INPUTS[key]==digest,(key,'Input changed during analysis')
    INPUTS[key]=digest
    return path


def read(path):return loadcsv(track(path))


def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(FIGURES/f'{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def quadratic_parts(q0,d):
    z=q0-q0.mean();v=d-d.mean();l=np.diff(q0);w=np.diff(d)
    flat=np.array([DT*v@v,2*DT*z@v,DT*z@z])
    ramp=np.array([2/DT*w@w,4/DT*l@w,2/DT*l@l])
    return flat,ramp


def passing_interval(A,B,C,target):
    discriminant=B*B-4*A*(C-target)
    if discriminant<0:return []
    roots=sorted(((-B-np.sqrt(discriminant))/(2*A),(-B+np.sqrt(discriminant))/(2*A)))
    lo,hi=max(0.,roots[0]),min(1.,roots[1])
    return [[float(lo),float(hi)]] if lo<=hi else []


def curve_axes(ax):
    ax.set(xlim=(0,24),xticks=[0,6,12,18,24],xlabel='Hour')
    ax.grid(alpha=.15)


def generate(*, legacy_narrative=True):
    INPUTS.clear()
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'legend.fontsize':8})
    ANALYSIS.mkdir(exist_ok=True);FIGURES.mkdir(exist_ok=True)
    for path in [EXPERIMENT/'design.json',ROOT/'src/calibration.jl',ROOT/'src/household_costs.jl',
            HERE/'settings.py',HERE/'smooth_dispatch.py',HERE/'household_worker.jl',
            HERE/'../ons_fine_dispatch/data/regional.json',
            HERE/'../grid_operator_calibration/data/parameters.json']:
        track(path)
    prior=json.loads(track(EXPERIMENT/'validation.json').read_text())
    assert prior['passed'] and prior['complete_campaign']
    rows=json.loads(track(EXPERIMENT/'summary.json').read_text())
    base=read(location(P0,25,'baseline')/'trajectory.csv')
    qref=average(base['Q'],base['hour']);ref=score(qref);target=ref['score']
    profiles={};decomposition=[];events=[];certs=[];errors=[]
    for row in rows:
        s,r,method=row['pv_share'],row['attachment_percent'],row['method']
        folder=case(s,r);a=read(folder/method/'trajectory.csv')
        q=average(a['Q'],a['hour']);profiles[s,r,method]=(a,q)
        terms=score(q)
        errors.extend(abs(terms[k]-row[k]) for k in ('flatness','ramping','score'))
        assert abs(terms['flatness']+terms['ramping']-terms['score'])<1e-12
        if r>0:
            cfg=np.loadtxt(track(folder/'households_production/household_config.csv'),delimiter=',')
            assert abs(cfg[3]-CHI)<1e-12 and abs(cfg[0]/cfg[1]-2)<1e-12
            population=np.loadtxt(track(folder/'households_production/population.csv'),delimiter=',',skiprows=1)
            owners=population[population[:,2]>0]
            assert max(abs(owners[:,2]-2*owners[:,1]))<1e-12
        if method=='mfg' and r>0:
            cert=json.loads(track(folder/method/'summary.json').read_text())
            assert cert['converged'] and cert['signal_residual']<1e-6 and cert['fresh_hjb_gap']<1e-8
            certs.append(cert)
        changes=np.diff(q);weights=2/DT*changes**2
        distances=np.min(abs(HOURS[1:,None]-TRANSITIONS[None,:]),axis=1)
        near=distances<=1/6+1e-10
        decomposition.append(dict(pv_share=s,attachment_percent=r,method=method,
            flatness=terms['flatness'],weighted_ramping=terms['ramping'],combined_score=terms['score'],
            flatness_pct_reference_combined=100*terms['flatness']/target,
            ramping_pct_reference_combined=100*terms['ramping']/target,
            combined_pct_reference=100*terms['score']/target,
            flatness_change_percentage_points=100*(terms['flatness']-ref['flatness'])/target,
            ramping_change_percentage_points=100*(terms['ramping']-ref['ramping'])/target,
            combined_change_percent=100*(terms['score']/target-1),
            ramping_share_near_tariff_steps_pct=float(100*weights[near].sum()/weights.sum())))
        item=decomposition[-1]
        item['dominant_excess_component']=('no net deterioration' if item['combined_change_percent']<=0 else
            'flatness' if item['flatness_change_percentage_points']>item['ramping_change_percentage_points'] else 'ramping')
        power=average(a['power'],a['hour'])
        for index in np.argsort(weights)[-5:][::-1]:
            events.append(dict(pv_share=s,attachment_percent=r,method=method,
                hour=float(HOURS[index+1]),net_demand_change_kw=float(changes[index]),
                battery_power_change_kw=float(np.diff(power)[index]),
                nonstorage_demand_change_kw=float(changes[index]-np.diff(power)[index]),
                ramp_kw_per_hour=float(changes[index]/DT),
                ramping_contribution_pct_reference=float(100*weights[index]/target),
                distance_to_tariff_step_hours=float(distances[index])))
    assert max(errors)<1e-9
    savecsv(ANALYSIS/'shape_decomposition.csv',decomposition)
    savecsv(ANALYSIS/'largest_ramp_events.csv',events)

    quadratics=[];affine_errors=[];polynomial_errors=[]
    for s in FUTURE:
        q0=profiles[s,0.,'tou'][1];d=profiles[s,100.,'tou'][1]-q0
        flat,ramp=quadratic_parts(q0,d);A,B,C=flat+ramp
        assert A>0
        unconstrained=-B/(2*A);opt=float(np.clip(unconstrained,0,1))
        minimum=float(np.polyval([A,B,C],opt));intervals=passing_interval(A,B,C,target)
        selected=[row for row in rows if row['pv_share']==s and row['method']=='tou']
        for row in selected:
            a=row['attachment_percent']/100;q=profiles[s,row['attachment_percent'],'tou'][1]
            affine_errors.append(float(max(abs(q-(q0+a*d)))))
            polynomial_errors.append(abs(score(q)['score']-np.polyval([A,B,C],a)))
        assert minimum<=min(row['score'] for row in selected)+1e-10
        quadratics.append(dict(pv_share=s,A=float(A),B=float(B),C=float(C),
            flatness_A=float(flat[0]),flatness_B=float(flat[1]),flatness_C=float(flat[2]),
            ramping_A=float(ramp[0]),ramping_B=float(ramp[1]),ramping_C=float(ramp[2]),
            unconstrained_attachment_fraction=float(unconstrained),optimal_attachment_fraction=opt,
            optimal_attachment_percent=100*opt,minimum_score=minimum,
            minimum_pct_reference=100*minimum/target,minimum_change_percent=100*(minimum/target-1),
            optimum_flatness_pct_reference=float(100*np.polyval(flat,opt)/target),
            optimum_ramping_pct_reference=float(100*np.polyval(ramp,opt)/target),
            passing_intervals=intervals,
            passing_intervals_percent=[[100*lo,100*hi] for lo,hi in intervals]))
    assert max(affine_errors)<1e-10 and max(polynomial_errors)<1e-10
    (ANALYSIS/'tou_quadratics.json').write_text(json.dumps(quadratics,indent=2))
    savecsv(ANALYSIS/'tou_quadratics.csv',[dict(x,passing_intervals=json.dumps(x['passing_intervals']),
        passing_intervals_percent=json.dumps(x['passing_intervals_percent'])) for x in quadratics])

    operations=[];prices={};flows={};profile_rows=[]
    for s in FUTURE:
        q0=profiles[s,0.,'tou'][1]
        for method in ('tou','mfg'):
            a,q=profiles[s,100.,method]
            power=average(a['power'],a['hour']);absolute=average(a['absolute_power'],a['hour'])
            charge=(absolute+power)/2;discharge=(absolute-power)/2
            assert min(charge)>-1e-12 and min(discharge)>-1e-12
            assert max(abs(q-q0-power))<1e-9
            assert abs(DT*sum(charge-discharge)-a['B_end'][-1])<1e-8
            flows[s,method]=(power,charge,discharge)
            cfg=np.loadtxt(track(case(s,100)/'households_production/household_config.csv'),delimiter=',')
            window=lambda lo,hi:(HOURS>=lo)&(HOURS<hi)
            record=dict(pv_share=s,method=method,capacity_kwh_per_household=float(cfg[0]),
                power_capacity_kw_per_household=float(cfg[1]),
                charged_kwh_per_household=float(DT*charge.sum()),
                discharged_kwh_per_household=float(DT*discharge.sum()),
                terminal_soc_kwh_per_household=float(a['B_end'][-1]),
                peak_charge_kw=float(max(charge)),peak_charge_hour=float(HOURS[np.argmax(charge)]),
                peak_discharge_kw=float(max(discharge)),peak_discharge_hour=float(HOURS[np.argmax(discharge)]),
                peak_charge_fraction_power_capacity=float(max(charge)/cfg[1]),
                peak_discharge_fraction_power_capacity=float(max(discharge)/cfg[1]),
                mean_charge_hour=float(HOURS@charge/charge.sum()),
                mean_discharge_hour=float(HOURS@discharge/discharge.sum()),
                charge_09_16_kwh=float(DT*charge[window(9,16)].sum()),
                discharge_17_22_kwh=float(DT*discharge[window(17,22)].sum()),
                maximum_net_battery_ramp_kw_per_hour=float(max(abs(np.diff(power)))/DT),
                price_mean=None,price_min=None,price_min_hour=None,price_max=None,price_max_hour=None,
                price_09_16_mean=None,price_17_22_mean=None)
            if method=='mfg':
                price=read(case(s,100)/method/'dispatch.csv')['price'];assert len(price)==288
                prices[s]=price
                with np.load(track(case(s,100)/method/'solution.npz')) as sol:
                    assert max(abs(price-sol['price']))<1e-9
                # dispatch.csv is authoritative: averaging its 1000-step
                # display resampling back to 288 steps would smooth price jumps.
                record.update(price_mean=float(price.mean()),price_min=float(min(price)),
                    price_min_hour=float(HOURS[np.argmin(price)]),price_max=float(max(price)),
                    price_max_hour=float(HOURS[np.argmax(price)]),
                    price_09_16_mean=float(price[window(9,16)].mean()),
                    price_17_22_mean=float(price[window(17,22)].mean()))
            operations.append(record)
        for i,t in enumerate(HOURS):
            profile_rows.append(dict(pv_share=s,hour=float(t),reference_Q=float(qref[i]),
                no_battery_Q=float(q0[i]),tou_Q=float(profiles[s,100.,'tou'][1][i]),
                mfg_Q=float(profiles[s,100.,'mfg'][1][i]),mfg_price=float(prices[s][i]),
                tou_power=float(flows[s,'tou'][0][i]),tou_charge=float(flows[s,'tou'][1][i]),
                tou_discharge=float(flows[s,'tou'][2][i]),mfg_power=float(flows[s,'mfg'][0][i]),
                mfg_charge=float(flows[s,'mfg'][1][i]),mfg_discharge=float(flows[s,'mfg'][2][i])))
    savecsv(ANALYSIS/'full_attachment_operation.csv',operations)
    savecsv(ANALYSIS/'five_minute_profiles.csv',profile_rows)
    plot_profiles(profiles,qref)
    plot_decomposition(decomposition,ref)
    plot_prices_and_flows(prices,flows)
    plot_tou_optimum(quadratics,target)
    if legacy_narrative:report(ref,decomposition,quadratics,operations,events)
    assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in INPUTS.items())
    check=dict(passed=True,no_simulations_run=True,model_parameters_changed=False,
        input_files_unchanged=True,method_records=len(rows),saved_mfg_certificates=len(certs),
        reference_flatness=ref['flatness'],reference_weighted_ramping=ref['ramping'],reference_combined=target,
        maximum_score_reconstruction_error=max(errors),maximum_tou_affine_error=max(affine_errors),
        maximum_tou_polynomial_error=float(max(polynomial_errors)),
        gross_flow_identity='charge=(mean absolute power+mean power)/2; discharge=(mean absolute power-mean power)/2',
        operator_price_source='Saved 288-interval dispatch.csv, without resampling',
        input_sha256=INPUTS,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ANALYSIS/'validation.json').write_text(json.dumps(check,indent=2))
    with zipfile.ZipFile(ANALYSIS/'numerical_analysis_bundle.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ANALYSIS.rglob('*')):
            if path.is_file() and path.suffix in ('.pdf','.csv','.json','.md'):
                archive.write(path,path.relative_to(ANALYSIS))
        archive.write(Path(__file__),'analyze_new_pv_attachment.py')
    print(json.dumps(dict(analysis=str(ANALYSIS),
        tou_optima=[{k:r[k] for k in ('pv_share','optimal_attachment_percent','minimum_pct_reference','passing_intervals_percent')} for r in quadratics],
        validation={k:v for k,v in check.items() if k not in ('input_sha256','script_sha256')}),indent=2))
    return dict(reference=ref,decomposition=decomposition,quadratics=quadratics,operations=operations)


def plot_profiles(profiles,qref):
    fig,axes=plt.subplots(1,3,figsize=(8.3,2.9),sharex=True,sharey=True,layout='constrained')
    allvalues=[qref]
    for ax,s in zip(axes,FUTURE):
        curves=[(qref,COL['baseline'],'--','Today: 3.63% PV, no batteries'),
            (profiles[s,0.,'tou'][1],'#999999','-','Higher PV, no batteries'),
            (profiles[s,100.,'tou'][1],COL['tou'],'-','All new PV with batteries: ToU'),
            (profiles[s,100.,'mfg'][1],COL['mfg'],'-','All new PV with batteries: MFG')]
        for q,color,style,label in curves:
            allvalues.append(q);ax.plot(HOURS,q,color=color,ls=style,lw=1.4,label=label)
        ax.axhline(0,color='.65',lw=.6);curve_axes(ax);ax.set_title(f'{100*s:g}% PV')
    lo=min(min(q) for q in allvalues);hi=max(max(q) for q in allvalues);pad=.06*(hi-lo)
    axes[0].set_ylim(lo-pad,hi+pad)
    axes[0].set_ylabel('Net demand (kW / household)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False,fontsize=8)
    save(fig,'01_net_demand_profiles')


def plot_decomposition(rows,ref):
    get=lambda s,r,m:next(x for x in rows if x['pv_share']==s and x['attachment_percent']==r and x['method']==m)
    fig,axes=plt.subplots(1,3,figsize=(8.3,3.25),sharey=True,layout='constrained')
    positions=np.arange(len(POLICY_RATES));width=.36
    for ax,s in zip(axes,FUTURE):
        for method,offset in [('tou',-.19),('mfg',.19)]:
            flat=[get(s,r,method)['flatness_pct_reference_combined'] for r in POLICY_RATES]
            ramp=[get(s,r,method)['ramping_pct_reference_combined'] for r in POLICY_RATES]
            ax.bar(positions+offset,flat,width,color=COL[method],alpha=.3)
            ax.bar(positions+offset,ramp,width,bottom=flat,color=COL[method])
        ax.axhline(100,color='.25',ls='--',lw=.9)
        ax.set(title=f'{100*s:g}% PV',xticks=positions,xticklabels=POLICY_RATES,
            xlabel='New PV with batteries (%)',ylim=(0,255))
        ax.tick_params(axis='x',labelsize=7.5);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel("Contribution / today's combined score (%)")
    handles=[Patch(color=COL[m],alpha=a,label=f'{label}: {part}')
        for m,label in [('tou','ToU'),('mfg','MFG')] for part,a in [('flatness',.3),('weighted ramps',1.)]]
    fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False,fontsize=8)
    save(fig,'02_shape_components_by_attachment')

    fig,ax=plt.subplots(figsize=(8.3,2.9),layout='constrained')
    f0=100*ref['flatness']/ref['score'];r0=100*ref['ramping']/ref['score']
    ax.bar([0],[f0],.45,color=COL['baseline'],alpha=.3)
    ax.bar([0],[r0],.45,bottom=[f0],color=COL['baseline'])
    ax.text(0,102,'100.0',ha='center',fontsize=8)
    ticks=[0];labels=['Today\n3.63% PV']
    for j,s in enumerate(FUTURE,1):
        ticks.append(j);labels.append(f'{100*s:g}% PV')
        for method,offset in [('tou',-.17),('mfg',.17)]:
            r=get(s,100,method);x=j+offset;f=r['flatness_pct_reference_combined'];z=r['ramping_pct_reference_combined']
            ax.bar([x],[f],.3,color=COL[method],alpha=.3)
            ax.bar([x],[z],.3,bottom=[f],color=COL[method])
            ax.text(x,f+z+2,f'{f+z:.1f}',ha='center',fontsize=8)
    ax.axhline(100,color='.25',ls='--',lw=.9)
    ax.set(xticks=ticks,xticklabels=labels,ylabel="Contribution / today's combined score (%)",ylim=(0,190))
    ax.set_title('All new PV installations include batteries')
    ax.grid(axis='y',alpha=.15)
    fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False,fontsize=8)
    save(fig,'02b_full_attachment_components')


def plot_prices_and_flows(prices,flows):
    fig,ax=plt.subplots(figsize=(8.3,2.9),layout='constrained')
    for s,color in zip(FUTURE,['#78b7a3',COL['mfg'],'#004d40']):
        ax.step(np.r_[HOURS,24],np.r_[prices[s],prices[s][-1]],where='post',color=color,label=f'{100*s:g}% PV',lw=1.6)
    curve_axes(ax);ax.set_ylabel('MFG price (R$ / kWh)')
    ax.set_title('MFG equilibrium prices: all new PV with batteries')
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    save(fig,'03_mfg_equilibrium_prices')
    fig,axes=plt.subplots(1,3,figsize=(8.3,3.),sharex=True,sharey=True,layout='constrained')
    for ax,s in zip(axes,FUTURE):
        for method,label in [('tou','ToU'),('mfg','MFG')]:
            _,charge,discharge=flows[s,method]
            ax.plot(HOURS,charge,color=COL[method],lw=1.5,label=label+' charging')
            ax.plot(HOURS,-discharge,color=COL[method],lw=1.5,ls='--',label=label+' discharging')
        ax.axhline(0,color='.6',lw=.7);curve_axes(ax);ax.set_title(f'{100*s:g}% PV')
    axes[0].set_ylabel('Battery power (kW / household)')
    fig.suptitle('Full attachment: charging (+) and discharging (-)',fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=8)
    save(fig,'04_battery_charging_discharging')


def plot_tou_optimum(rows,target):
    fig,ax=plt.subplots(figsize=(8.3,2.9),layout='constrained');a=np.linspace(0,1,401)
    for r,color in zip(rows,['#f0c772',COL['tou'],'#9d6500']):
        ax.plot(100*a,100*np.polyval([r['A'],r['B'],r['C']],a)/target,color=color,lw=1.7,label=f'{100*r["pv_share"]:g}% PV')
        ax.scatter([r['optimal_attachment_percent']],[r['minimum_pct_reference']],color=color,s=25,zorder=3)
    ax.axhline(100,color='.25',ls='--',lw=1)
    ax.set(xlim=(-1,101),xticks=[0,25,50,75,100],xlabel='New PV installations with batteries (%)',
        ylabel="ToU score / today's score (%)")
    ax.set_title('Analytical ToU score; markers show constrained minima')
    ax.grid(alpha=.15);ax.legend(frameon=False)
    save(fig,'05_analytical_tou_optimum')


def report(ref,decomp,quadratics,operations,events):
    lines=['# Numerical findings for Section 7.3','',
        'All results below reuse the saved attachment experiment. No model, preference, calibration, operator or battery input is changed. No new equilibrium is claimed.',
        '',f"Reference score: {ref['score']:.12f}; flatness {ref['flatness']:.12f} ({100*ref['flatness']/ref['score']:.4f}% of reference total), weighted ramping {ref['ramping']:.12f} ({100*ref['ramping']/ref['score']:.4f}%).",'',
        'All profiles use exact five-minute aggregate averages. F = dt * sum((Q-mean(Q))^2); R = (2/dt) * sum(diff(Q)^2); D = F+R. R includes the weight 2. Contributions below are percentages of the reference combined score, not component-specific percentage changes.',
        '', '## Full battery attachment to new PV','',
        '| PV | Method | Flatness (% reference D) | Weighted ramps (% reference D) | Combined (% reference D) | Ramps near tariff steps (%) |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in decomp:
        if r['attachment_percent']==100:
            lines.append(f"| {100*r['pv_share']:g}% | {r['method'].upper()} | {r['flatness_pct_reference_combined']:.4f} | {r['ramping_pct_reference_combined']:.4f} | {r['combined_pct_reference']:.4f} | {r['ramping_share_near_tariff_steps_pct']:.4f} |")
    lines += ['', 'The flatness contribution under full-attachment ToU at 7.5% and 10% PV is lower than in the reference. Its increased ramp contribution therefore accounts for the entire net deterioration in the combined score; the flatness improvement offsets part of that increase.',
        'The tariff-step statistic is the share of the weighted ramping component within +/-10 minutes of 05:40, 07:00, 17:00, 18:00, 21:00 and 22:00. It describes timing concentration, not an independent causal identification.',
        '', 'At low attachment, residual flatness deterioration can dominate. The following table uses changes from the reference components, in percentage points of reference D, to distinguish the sources of the excess score at 10% PV.', '',
        '| New PV with batteries | Flatness increment (pp) | Weighted-ramp increment (pp) | Combined deterioration (%) | Larger excess component |',
        '| --- | ---: | ---: | ---: | --- |']
    for a in POLICY_RATES:
        r=next(r for r in decomp if r['pv_share']==.1 and r['attachment_percent']==a and r['method']=='tou')
        lines.append(f"| {a}% | {r['flatness_change_percentage_points']:.4f} | {r['ramping_change_percentage_points']:.4f} | {r['combined_change_percent']:.4f} | {r['dominant_excess_component']} |")
    optimal=quadratics[-1]
    df=optimal['optimum_flatness_pct_reference']-100*ref['flatness']/ref['score']
    dr=optimal['optimum_ramping_pct_reference']-100*ref['ramping']/ref['score']
    lines += ['',f"At the constrained ToU optimum at 10% PV ({optimal['optimal_attachment_percent']:.6f}% attachment), flatness adds {df:.6f} percentage points and weighted ramps add {dr:.6f}; together they give the {optimal['minimum_change_percent']:.6f}% deterioration. Thus ramping dominates at that optimum too, while both components exceed their reference contributions.",
        '', '## Exact ToU quadratic and constrained optimum','',
        'For attachment fraction a in [0,1], Q(a)=q0+a*d, d=Q(1)-Q(0). The exact score is A*a^2+B*a+C. With centered vectors z=q0-mean(q0), v=d-mean(d):',
        'A=dt*(v dot v)+(2/dt)*(diff(d) dot diff(d)); B=2*dt*(z dot v)+(4/dt)*(diff(q0) dot diff(d)); C=D(q0). The constrained minimizer is clip(-B/(2*A),0,1).',
        '', '| PV | A | B | C | Best attachment (%) | Minimum D (% reference) | Passing attachment interval (%) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in quadratics:
        interval=', '.join(f'[{lo:.6f}, {hi:.6f}]' for lo,hi in r['passing_intervals_percent']) or 'None'
        lines.append(f"| {100*r['pv_share']:g}% | {r['A']:.12f} | {r['B']:.12f} | {r['C']:.12f} | {r['optimal_attachment_percent']:.6f} | {r['minimum_pct_reference']:.6f} | {interval} |")
    lines += ['', 'The coefficients include the ramp weight 2. Their separate flatness and ramp coefficients are exported in tou_quadratics.csv. The continuous ToU optimum is analytical; it is verified against every available saved ToU solution and is not presented as an additional numerical equilibrium.',
        '', '## Full-attachment battery response','',
        'Positive and negative gross flows are reconstructed as (mean absolute power +/- mean signed power)/2. This preserves simultaneous charging/discharging across different households; it does not take the positive part of population mean power.',
        '', '| PV | Method | Charge (kWh/household) | Discharge (kWh/household) | Peak charge (kW; hour) | Peak discharge (kW; hour) | Mean charge hour | Mean discharge hour |',
        '| --- | --- | ---: | ---: | --- | --- | ---: | ---: |']
    for r in operations:
        lines.append(f"| {100*r['pv_share']:g}% | {r['method'].upper()} | {r['charged_kwh_per_household']:.6f} | {r['discharged_kwh_per_household']:.6f} | {r['peak_charge_kw']:.6f}; {r['peak_charge_hour']:.6f} | {r['peak_discharge_kw']:.6f}; {r['peak_discharge_hour']:.6f} | {r['mean_charge_hour']:.6f} | {r['mean_discharge_hour']:.6f} |")
    lines += ['', 'Absolute population battery flows grow with the battery fleet. full_attachment_operation.csv additionally reports peaks divided by fleet power capacity, window-specific energies, terminal storage, and maximum changes in population net battery power.',
        '', '## MFG equilibrium prices at full attachment','',
        'These are the authoritative 288-interval prices from dispatch.csv; resampling 1000-step display prices back to five minutes would smooth interval boundaries.',
        '', '| PV | Mean price | Minimum (hour) | Maximum (hour) | Mean 09:00-16:00 | Mean 17:00-22:00 |',
        '| --- | ---: | --- | --- | ---: | ---: |']
    for r in operations:
        if r['method']=='mfg':
            lines.append(f"| {100*r['pv_share']:g}% | {r['price_mean']:.6f} | {r['price_min']:.6f} ({r['price_min_hour']:.6f}) | {r['price_max']:.6f} ({r['price_max_hour']:.6f}) | {r['price_09_16_mean']:.6f} | {r['price_17_22_mean']:.6f} |")
    first=next(r for r in operations if r['pv_share']==FUTURE[0] and r['method']=='mfg')
    last=next(r for r in operations if r['pv_share']==FUTURE[-1] and r['method']=='mfg')
    tou_first=next(r for r in operations if r['pv_share']==FUTURE[0] and r['method']=='tou')
    tou_last=next(r for r in operations if r['pv_share']==FUTURE[-1] and r['method']=='tou')
    peak=next(r for r in events if r['pv_share']==.1 and r['attachment_percent']==100 and r['method']=='tou')
    assert all(abs(r['price_min_hour']-12-25/60)<1e-10 and abs(r['price_max_hour']-18-35/60)<1e-10
        for r in operations if r['method']=='mfg')
    assert all(r['distance_to_tariff_step_hours']<1e-10
        for r in events if r['pv_share']==.1 and r['attachment_percent']==100 and r['method']=='tou')
    lines += ['',
        f"From 5% to 10% PV, mean full-attachment MFG price falls from {first['price_mean']:.4f} to {last['price_mean']:.4f} R$/kWh. The daily minimum falls from {first['price_min']:.4f} to {last['price_min']:.4f}; the maximum falls from {first['price_max']:.4f} to {last['price_max']:.4f}. Minima occur at 12:25 and maxima at 18:35 at all three PV levels.",
        f"The MFG energy-weighted mean charging hour remains about {last['mean_charge_hour']:.2f}; ToU remains about {tou_last['mean_charge_hour']:.2f}. MFG mean discharging hour moves from {first['mean_discharge_hour']:.2f} to {last['mean_discharge_hour']:.2f}, compared with {tou_first['mean_discharge_hour']:.2f} to {tou_last['mean_discharge_hour']:.2f} for ToU. Peak-hour and energy-weighted mean-hour statistics measure different features and are reported separately.",
        f"MFG peak population discharge rises from {first['peak_discharge_kw']:.6f} to {last['peak_discharge_kw']:.6f} kW/household as the fleet grows; divided by fleet power it falls from {100*first['peak_discharge_fraction_power_capacity']:.2f}% to {100*last['peak_discharge_fraction_power_capacity']:.2f}%. ToU peak population discharge rises from {tou_first['peak_discharge_kw']:.6f} to {tou_last['peak_discharge_kw']:.6f} kW/household, with normalized peaks {100*tou_first['peak_discharge_fraction_power_capacity']:.2f}% and {100*tou_last['peak_discharge_fraction_power_capacity']:.2f}%.",
        f"At 10% PV, the largest full-attachment ToU net-demand jump is at {peak['hour']:.2f} h: {peak['net_demand_change_kw']:.6f} kW/household. It decomposes exactly into {peak['battery_power_change_kw']:.6f} battery power and {peak['nonstorage_demand_change_kw']:.6f} non-storage demand. The largest five saved ToU events at that penetration all coincide with tariff boundaries."]
    lines += ['', 'Prices are in R$/kWh. The price and flow figures describe changes in timing and magnitude; they do not identify which dispatch constraints cause those price changes.',
        '', '## Optional sizing sensitivity','',
        'Not run in this revision. The required diagnostics use existing outputs and do not require changing battery specifications. Feasibility and attachment thresholds for 1 or 1.5 kWh/kWp cannot be inferred from the 2 kWh/kWp results.',
        'If that separate sensitivity is run, maintain gamma_k=chi/P_k^2 at its current value. With energy/power both scaled by lambda relative to the existing battery, the worker exchange_scale must be chi*lambda^2, not chi; otherwise changing power silently changes the actual preference coefficient. For 1 and 1.5 kWh/kWp, lambda is 0.5 and 0.75. All convergence and physical checks must be repeated.',
        '', '## Outputs','',
        '- figures/: six vector PDF figures and PNG previews.',
        '- shape_decomposition.csv: every saved PV/attachment/method case.',
        '- tou_quadratics.csv/json: full coefficients, constrained optima and complete passing intervals.',
        '- five_minute_profiles.csv: reference, no-storage, ToU and MFG profiles, authoritative MFG prices and gross battery flows.',
        '- full_attachment_operation.csv: full numerical timing and magnitude statistics.',
        '- largest_ramp_events.csv: five largest events in each saved case, including battery and non-storage contributions.',
        '- validation.json: read-only input hashes, analytical checks and certificate checks.']
    (ANALYSIS/'NUMERICAL_FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    generate()
