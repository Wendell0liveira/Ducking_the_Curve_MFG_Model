"""Independently check saved physical witnesses and write the BESS diagnosis."""
from diagnose_high_pv_bess import *
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCES={
    'aemo_msl':'https://www.aemo.com.au/-/media/files/initiatives/der/managing-msl/fact-sheet-spring-2026-updated-msl-procedure-overview.pdf',
    'wa_management':'https://www.wa.gov.au/organisation/energy-policy-wa/how-will-emergency-solar-management-be-used',
    'sa_dynamic_exports':'https://www.energymining.sa.gov.au/consumers/solar-and-batteries/dynamic-solar-exports',
    'cec_2025':'https://cleanenergycouncil.org.au/news-resources/record-home-battery-surge-charges-up-australia-s-biggest-power-station-on-aussie-rooftops',
}


def verify(rows):
    checks=[]
    for row in rows:
        if not row['feasible']:
            assert row['solver_status']==2
            continue
        kwargs={k:row[k] for k in ['share','energy_factor','power_factor','relax','outlet','capacity_scale','peak_energy_cap'] if k in row}
        p=assemble(**kwargs);op=p['op'];st=p['storage'];pop=p['population']
        a=np.load(DIAG/(row['case']+'.npz'));x=a['x'];dispatch=x[:op.nv]
        power=a['storage_power'];soc=a['storage_soc']
        dynamics=float(max(abs(soc-np.cumsum(power)*.024)))
        scale=row.get('minimum_multiplier',1.)
        E=st.E*(scale if p['scale'] in ['both','energy'] else 1.)
        P=st.P*(scale if p['scale'] in ['both','power'] else 1.)
        storage=max(dynamics,max(0.,-min(soc)),max(0.,max(soc)-E),max(0.,max(abs(power))-P))
        power5=core.average_saved(power,np.arange(1000)*.024,op.edges)
        extra=a['extra_gw'] if 'extra_gw' in a.files else np.zeros_like(p['load'])
        load=p['load']+op.weights[:,None]*pop*power5+extra
        rhs=np.r_[(load-p['fixed']).ravel(),np.zeros(op.nr)]
        balance=float(max(abs(op.eq@dispatch-rhs)))
        upperrhs=op.rhs.copy();upperrhs[op.reserve_rows]=-op.rho*load.sum(axis=0)
        keep=np.ones(len(op.rhs),dtype=bool)
        relax=row.get('relax',[])
        if 'ramps' in relax:keep &= ~np.isin(op.labels,['hourly_up','hourly_down'])
        if 'reserve' in relax:keep &= op.labels!='reserve'
        inequality=float(max(0,max((op.upper@dispatch-upperrhs)[keep])))
        bounds=p['bounds'][:op.nv]
        bound_error=max([0.]+[max(0.,l-dispatch[i]) for i,(l,u) in enumerate(bounds) if l is not None]
                        +[max(0.,dispatch[i]-u) for i,(l,u) in enumerate(bounds) if u is not None])
        assert max(storage,balance,inequality,bound_error)<3e-7,row['case']
        if row.get('outlet')=='rooftop_curtailment':
            assert min(extra.ravel())>-1e-8
            assert max((extra-op.weights[:,None]*p['rooftop5']).ravel())<1e-7
            assert abs(extra.sum()/12-row['extra_energy_gwh'])<1e-7
        checks.append(dict(case=row['case'],balance_error=balance,storage_error=storage,
                           inequality_error=inequality,bound_error=float(bound_error)))
    report=dict(passed=True,witnesses=len(checks),cases=len(rows),records=checks,
                maximum_balance_error=max(r['balance_error'] for r in checks),
                maximum_storage_error=max(r['storage_error'] for r in checks))
    (DIAG/'independent_validation.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    rows=json.loads((DIAG/'counterfactuals.json').read_text())
    assert json.loads((DIAG/'validation.json').read_text())['passed'] and len(rows)==18
    validation=verify(rows)
    certificates=json.loads((DIAG/'national_certificates.json').read_text())
    base=next(r for r in certificates if r['pv_share']==.4)
    values={r['case']:r for r in rows}
    curtail=values['bounded_rooftop_curtailment_40']
    peak=values['bounded_rooftop_curtailment_40_minimum_peak']
    both=values['minimum_both_multiplier']['minimum_multiplier']
    em=values['minimum_energy_multiplier']['minimum_multiplier']
    pm=values['minimum_power_multiplier']['minimum_multiplier']
    # A separate national balance/cumulative-energy certificate pins down the
    # cause without relying on which dual constraints the LP happened to select.
    assert abs(curtail['extra_energy_gwh']-base['energy_capacity_shortfall_gwh'])<1e-6
    assert abs(base['battery_power_gw']*pm-base['peak_required_charging_gw'])<1e-6
    a=np.load(DIAG/'national_certificate_40.npz')
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    axes[0].plot(a['hour'],a['net'],color='#777777',label='Requirement before BESS',lw=1.8)
    ceiling=a['net']+base['battery_power_gw']
    axes[0].plot(a['hour'],ceiling,color='#157fa3',label='Requirement + maximum charging',lw=1.8)
    axes[0].plot(a['hour'],a['floor'],color='#424242',label='Minimum conventional generation',lw=1.6)
    axes[0].fill_between(a['hour'],ceiling,a['floor'],where=ceiling<a['floor'],
                         color='#dfac8b',alpha=.55,label='Balance cannot be satisfied')
    axes[0].axhline(0,color='.7',lw=.6)
    axes[0].set(title='(a) Charging power is insufficient',xlabel='Hour',ylabel='GW',xlim=(6,18))
    axes[0].legend(frameon=False,fontsize=7.5,loc='lower right')
    cumulative=np.cumsum(a['necessary_charging'])/12
    axes[1].plot(a['hour'],cumulative,color='#b66a42',lw=2,label='Required accumulated net charging')
    axes[1].axhline(base['battery_energy_gwh'],color='#157fa3',lw=1.7,label='Available BESS energy capacity')
    axes[1].set(title='(b) Energy capacity is insufficient',xlabel='Hour',ylabel='GWh',xlim=(6,18))
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.savefig(DIAG/'bess_infeasibility.png',dpi=200,bbox_inches='tight');plt.close(fig)
    table=[]
    labels=[('relax_ramps','Remove hourly ramps'),('relax_reserve','Remove reserve requirement'),
            ('relax_transmission','Unlimited internal transmission'),('relax_hydro_minimum','Hydro generation minimum = 0'),
            ('relax_flexible_thermal_minimum','Flexible thermal minimum = 0'),
            ('relax_fixed_thermal','Fixed thermal generation = 0')]
    for key,label in labels:table.append(f"| {label} | {values[key]['extra_energy_gwh']:.2f} |")
    text=f'''# High-PV BESS infeasibility diagnosis

The high-PV case is infeasible because compulsory solar output and minimum
conventional output exceed what the system can consume or store. Both BESS
charging power and energy capacity are independently insufficient. This is a
feasibility property of the chosen Brazilian day and model assumptions, not
evidence that 40% household PV adoption is intrinsically impossible.

## Exact benchmark and balance certificate

The case has 40% household PV and batteries in 15% of PV-owning households,
or 6% of all households. The calibrated household count is 82,682,000;
mean PV-owner size is {base['mean_owner_pv_kwp']:.3f} kWp. This implies
{base['modeled_rooftop_capacity_gw']:.2f} GWp of rooftop PV. The matched
aggregate BESS has **{base['battery_power_gw']:.2f} GW / {base['battery_energy_gwh']:.2f} GWh**.
It starts empty and can finish at any charge level; an empty/full initial
condition or a hard terminal return is not causing the failure.

At approximately 12:13, the remaining system requirement before batteries
is {base['minimum_net_requirement_gw']:.2f} GW. Conventional generation
cannot fall below {base['unavoidable_generation_at_peak_gw']:.2f} GW:

| Component | Minimum output at the critical time (GW) |
|---|---:|
| Aggregate hydro minimum | {base['minimum_hydro_at_peak_gw']:.2f} |
| Fixed thermal background | {base['fixed_thermal_at_peak_gw']:.2f} |
| Flexible-plant thermal minima | {base['minimum_flexible_thermal_at_peak_gw']:.2f} |

Summing regional balances cancels internal interchanges. If L is system
requirement after rooftop PV and F is unavoidable conventional generation,
then feasible battery charging must satisfy **P_charge >= F - L**.
At the critical time this requires {base['peak_required_charging_gw']:.2f} GW,
against only {base['battery_power_gw']:.2f} GW available: a
{base['instantaneous_power_shortfall_gw']:.2f} GW power deficit. Even setting
all conventional floors to zero cannot fix the original case: 41.35 GW of
charging is still needed at that time, above the 30.86 GW BESS limit.

From 07:45 to 15:20 every five-minute interval requires positive net charging.
The integral is **{base['minimum_energy_in_one_charge_window_gwh']:.2f} GWh**.
Since batteries cannot discharge during this forced-charge window without
increasing the surplus elsewhere, their {base['battery_energy_gwh']:.2f} GWh
capacity leaves **{base['energy_capacity_shortfall_gwh']:.2f} GWh** unabsorbable.
This national lower bound matches the independent dispatch LP's minimum
extra-absorption objective to within 1e-6 GWh.

![Separate power and energy infeasibility certificates](bess_infeasibility.png)

The maximum-charging line is an instantaneous upper bound, not a feasible
all-day BESS schedule. The cumulative curve is a necessary charging
requirement, not a simulated feasible dispatch.

## Which constraints matter?

These one-at-a-time counterfactuals minimize a separate extra-absorption
outlet. A positive optimum means the original no-outlet model remains
infeasible. Baseline residual absorption is {curtail['extra_energy_gwh']:.2f} GWh.

| Relaxation | Minimum remaining extra absorption (GWh) |
|---|---:|
{chr(10).join(table)}

Ramps, reserve and internal transmission do not explain the national daily
surplus in this case. They may bind at other times or affect optimal costs;
the tests do not claim they are never binding. Water constraints are upper
limits on hydro release and cannot explain compulsory minimum generation;
the feasible curtailment witness satisfies those constraints unchanged.

The largest conventional restriction is the 20.01 GW hydro floor. Its
origin matters: `model_extensions/ons_fine_dispatch/prepare.py` defines
regional minima as 0.9 times the first percentile of training-period hydro
output. Flexible thermal minima are built similarly in
`model_extensions/grid_operator_calibration/prepare.py`. These are empirical
operating envelopes, not engineering minimum-output or environmental-flow
requirements. Holding them fixed under a very different PV fleet is a
strong counterfactual assumption. The fixed thermal background also cannot
be shut down by this model. Central wind and solar already permit output
down to zero; rooftop PV has no such curtailment decision in the original model.

## Storage and curtailment counterfactuals

Ten times the original energy with original power is still infeasible.
Ten times the original power with original energy is also infeasible.
Increasing both tenfold is feasible. Optimizing the bounds directly gives:

- Minimum energy multiplier with power relaxed tenfold: {em:.6f}, or
  {em*base['battery_energy_gwh']:.2f} GWh.
- Minimum power multiplier with energy relaxed tenfold: {pm:.6f}, or
  {pm*base['battery_power_gw']:.2f} GW.
- Minimum common multiplier on both energy and power: {both:.6f}.

The separate minima are not a jointly certified feasible capacity pair.
These are storage-size counterfactuals with the ownership fraction held at
15%, not adoption scenarios exceeding that ownership limit.

A physically bounded rooftop-PV curtailment variable, with curtailment
between zero and the available regional rooftop generation, restores
feasibility while retaining all original BESS and operator constraints.
Minimum curtailed energy is {curtail['extra_energy_gwh']:.2f} GWh, or
{100*curtail['curtailed_share']:.2f}% of the modeled day's rooftop generation
({curtail['rooftop_generation_gwh']:.2f} GWh). At 30% PV the corresponding
minimum is {values['bounded_rooftop_curtailment_30']['extra_energy_gwh']:.2f} GWh
({100*values['bounded_rooftop_curtailment_30']['curtailed_share']:.2f}%); at 20% PV it is zero.
Among schedules whose daily curtailment is within 1e-7 GWh of the minimum,
the least peak curtailment is {peak['peak_outlet_gw']:.2f} GW. Peaks in the
other energy-only LP witnesses are not minimized and must not be read as
minimum required curtailment power.

These LPs minimize curtailed energy, with a secondary peak minimization
in one case. They do not minimize the paper's nonlinear common-cost BESS
objective and do not establish tariffs or MFG equilibria.

## Why Australia can operate with high household PV uptake

Household adoption, instantaneous PV share and annual electricity share
are different quantities. The [Clean Energy Council]({SOURCES['cec_2025']})
reports rooftop PV supplied 14.2% of Australia's electricity in 2025.
An adoption percentage alone does not transfer the country's consumption,
solar sizes, generation fleet, weather or operating flexibility into this
Brazilian calibration. Our 40% scenario scales a 6.22 kWp mean owner system
to 82.7 million households, retains one common Rio solar profile, a fixed
reference-day fleet and historical conventional generation floors.

Australia also uses controls absent here. AEMO's
[Minimum System Load procedure, effective September 2026]({SOURCES['aemo_msl']})
coordinates battery and pumping loads and can direct inflexible generating
units to zero when security and reliability permit; battery charging is
managed with attention to remaining state-of-charge headroom. The
[WA Government]({SOURCES['wa_management']}) describes reducing large-scale
coal/gas generation first and remotely reducing rooftop solar as a last
resort, and encourages shifting hot water, appliances, EV charging and
battery charging into solar hours. [South Australia]({SOURCES['sa_dynamic_exports']})
uses dynamic solar exports that adjust to available network capacity.
Australia therefore also faces minimum-load problems and manages them;
its high adoption does not require accepting every available solar kWh.

For this project, the supported next model revision is explicit, bounded
PV curtailment with reported curtailed energy, together with a review of
empirical hydro floors and fixed thermal treatment for adoption scenarios.
Reducing those floors needs a defensible operating/commitment treatment;
setting them to zero indiscriminately is only a diagnostic. The BESS
comparison should then include curtailment and storage under a common
objective before extending the MFG comparison. These tests leave the
canonical paper and production model unchanged.

## Reproduction and checks

```powershell
python model_extensions/ons_operator_production/diagnose_high_pv_bess.py
python model_extensions/ons_operator_production/report_high_pv_bess.py
```

There are {len(rows)} LP counterfactuals. Independent reconstruction checks
{validation['witnesses']} feasible witnesses, including energy dynamics,
physical bounds, regional balances, operator inequalities and bounded
curtailment. Maximum balance error is
{validation['maximum_balance_error']:.3e} GW; maximum storage error is
{validation['maximum_storage_error']:.3e} kWh per household. Solver
primal-dual gaps and infeasibility statuses are retained in
`counterfactuals.json`. Web sources were accessed on 2026-11-09.
'''
    (DIAG/'REPORT.md').write_text(text,encoding='utf-8')
    sources=[Path(__file__),HERE/'diagnose_high_pv_bess.py',HERE/'bess_common_cost.py',
             ROOT/'model_extensions/ons_fine_dispatch/dispatch.py',
             ROOT/'model_extensions/ons_fine_dispatch/prepare.py',
             STUDY/'pv40_pvowner15.npz',
             ROOT/'data/processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv']
    (DIAG/'provenance.json').write_text(json.dumps(dict(accessed='2026-11-09',web_sources=SOURCES,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    print(json.dumps(dict(report=str(DIAG/'REPORT.md'),cases=len(rows),passed=True,
                          minimum_curtailment_gwh=curtail['extra_energy_gwh'],
                          minimum_peak_curtailment_gw=peak['peak_outlet_gw']),indent=2))


if __name__=='__main__':main()
