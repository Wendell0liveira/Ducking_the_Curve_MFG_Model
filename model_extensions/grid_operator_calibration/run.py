"""Frozen-parameter chronological backtest, ablations, and household coupling."""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
from dispatch import GridOperator, ROOT

OUT=ROOT/'output'
ARCHIVE=ROOT.parent/'brazil_operator_calibration'


def write_csv(path, records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def old_model(day):
    # The old *historical-shape* model, without the incompatible residential
    # peak scaling or retail multiplier. Compare against the same national day.
    spec=importlib.util.spec_from_file_location('archived_operator',ARCHIVE/'run.py')
    module=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(ARCHIVE));spec.loader.exec_module(module);sys.path.pop(0)
    cfg=json.loads((ARCHIVE/'output/historical_operator_parameters.json').read_text())
    factor=1/cfg['energy_scale']/1000
    for key in ['hydro_power_mw','initial_hydro_storage_mwh','hydro_storage_capacity_mwh','water_knot_release_mwh']:
        cfg[key]*=factor
    cfg['thermal_capacities_mw']=(np.array(cfg['thermal_capacities_mw'])*factor).tolist()
    v=json.loads((ARCHIVE/'data/processed/reference.json').read_text())['dates'][day]
    b=np.array(v['balance']);wind=b[:,2]/1000;solar=(b[:,3]-v['distributed_solar'])/1000
    load=(b[:,:4].sum(axis=1)-v['distributed_solar'])/1000;fixed=np.array(v['other_thermal'])/1000
    r=module.solve(load,1.,cfg,wind,solar,fixed)
    return dict(hydro=r['v'][0],thermal=r['v'][1:4].sum(axis=0)+fixed,price=r['price'])


def records_for(op,r,case):
    d=op.data
    return [dict(case=case,date=op.day,hour=t,grid_requirement_gw=r['load'][t],
        hydro_gw=r['hydro'][t],thermal_gw=r['thermal'][:,t].sum()+r['fixed'][t],
        wind_gw=r['wind'][t],utility_solar_gw=r['solar'][t],reserve_gw=r['reserve'][t],
        wholesale_brl_mwh=r['price'][t],observed_hydro_gw=d['hydro_mw'][t]/1000,
        observed_thermal_gw=d['thermal_mw'][t]/1000,observed_cmo_brl_mwh=d['cmo_brl_mwh'][t]) for t in range(24)]


def main():
    OUT.mkdir(exist_ok=True)
    cfg=GridOperator().cfg
    scores=[];paths=[];plant_paths=[];maxchecks=dict(balance_error_gw=0.,inequality_violation_gw=0.,bound_violation_gw=0.,primal_dual_gap_million_brl=0.)
    previous=None;previous_thermal=None
    for day in cfg['training_dates']+cfg['holdout_dates']:
        op=GridOperator(day);r=op.solve();old=old_model(day);d=op.data
        commitment=GridOperator(day,schedule_penalty=cfg['thermal_schedule_penalty_candidate_brl_mwh']).solve()
        observed_h=np.array(d['hydro_mw'])/1000;observed_t=np.array(d['thermal_mw'])/1000;observed_p=np.array(d['cmo_brl_mwh'])
        thermal=r['thermal'].sum(axis=0)+r['fixed']
        observed_plants=np.array(d['thermal_observed_mw'])/1000
        for j,plant in enumerate(cfg['plants']):
            for t in range(24):
                plant_paths.append(dict(date=day,hour=t,ons_id=plant['ons_id'],
                    observed_gw=observed_plants[j,t],model_gw=r['thermal'][j,t],
                    prior_day_schedule_gw=op.schedule[j,t],available_gw=op.tcap[j,t]))
        row=dict(date=day,split='training' if day in cfg['training_dates'] else 'holdout',
            hydro_daily_error_percent=100*(r['hydro'].sum()/observed_h.sum()-1),
            old_hydro_daily_error_percent=100*(old['hydro'].sum()/observed_h.sum()-1),
            hydro_hourly_mae_gw=float(np.mean(abs(r['hydro']-observed_h))),
            old_hydro_hourly_mae_gw=float(np.mean(abs(old['hydro']-observed_h))),
            thermal_hourly_mae_gw=float(np.mean(abs(thermal-observed_t))),
            old_thermal_hourly_mae_gw=float(np.mean(abs(old['thermal']-observed_t))),
            cmo_mse=float(np.mean((r['price']-observed_p)**2)),
            old_cmo_mse=float(np.mean((old['price']-observed_p)**2)),
            persistence_cmo_mse=float(np.mean((previous-observed_p)**2)) if previous is not None else None,
            persistence_thermal_hourly_mae_gw=float(np.mean(abs(previous_thermal-observed_t))) if previous_thermal is not None else None,
            plant_absolute_error_gwh=float(np.abs(r['thermal']-observed_plants).sum()),
            commitment_proxy_plant_absolute_error_gwh=float(np.abs(commitment['thermal']-observed_plants).sum()),
            plant_observed_gwh=float(observed_plants.sum()),
            observed_mean_cmo=float(observed_p.mean()),model_mean_cmo=float(r['price'].mean()),
            max_model_cmo=float(max(r['price'])),max_observed_cmo=float(max(observed_p)),
            matched_thermal_energy_fraction=d['matched_thermal_energy_fraction'],
            ramp_binding_constraints=r['ramp_binding_constraints'],reserve_priced_hours=r['reserve_priced_hours'])
        scores.append(row);paths.extend(records_for(op,r,'revised'))
        for key in maxchecks:maxchecks[key]=max(maxchecks[key],r[key])
        previous=observed_p;previous_thermal=observed_t
    write_csv(OUT/'daily_validation.csv',scores);write_csv(OUT/'hourly_validation.csv',paths)
    write_csv(OUT/'plant_validation.csv',plant_paths)
    hold=[r for r in scores if r['split']=='holdout']
    summary=dict(model_version=cfg['model_version'],training_days=20,holdout_days=10,flexible_thermal_plants=len(cfg['plants']),
        coefficients=cfg['coefficients'],thermal_schedule_penalty_brl_mwh=cfg['thermal_schedule_penalty_brl_mwh'],numerical_checks=maxchecks,
        holdout=dict(hydro_daily_mape_percent=float(np.mean([abs(r['hydro_daily_error_percent']) for r in hold])),
            old_hydro_daily_mape_percent=float(np.mean([abs(r['old_hydro_daily_error_percent']) for r in hold])),
            hydro_hourly_mae_gw=float(np.mean([r['hydro_hourly_mae_gw'] for r in hold])),
            old_hydro_hourly_mae_gw=float(np.mean([r['old_hydro_hourly_mae_gw'] for r in hold])),
            thermal_hourly_mae_gw=float(np.mean([r['thermal_hourly_mae_gw'] for r in hold])),
            old_thermal_hourly_mae_gw=float(np.mean([r['old_thermal_hourly_mae_gw'] for r in hold])),
            cmo_rmse_brl_mwh=float(np.mean([r['cmo_mse'] for r in hold])**.5),
            old_cmo_rmse_brl_mwh=float(np.mean([r['old_cmo_mse'] for r in hold])**.5),
            persistence_cmo_rmse_brl_mwh=float(np.mean([r['persistence_cmo_mse'] for r in hold])**.5),
            persistence_thermal_hourly_mae_gw=float(np.mean([r['persistence_thermal_hourly_mae_gw'] for r in hold])),
            plant_normalized_absolute_error=float(sum(r['plant_absolute_error_gwh'] for r in hold)/sum(r['plant_observed_gwh'] for r in hold)),
            commitment_proxy_plant_normalized_absolute_error=float(sum(r['commitment_proxy_plant_absolute_error_gwh'] for r in hold)/sum(r['plant_observed_gwh'] for r in hold)),
            matched_thermal_energy_fraction=float(np.mean([r['matched_thermal_energy_fraction'] for r in hold]))))
    op=GridOperator();base=op.solve()
    experiments=[];scenario_paths=[]
    def add_case(name,operator,load=None):
        try:
            r=operator.solve(load)
            experiments.append(dict(case=name,status='feasible',hydro_gwh=float(r['hydro'].sum()),
                thermal_gwh=float(r['thermal'].sum()+r['fixed'].sum()),
                renewable_cut_gwh=float((operator.wind+operator.solar-r['wind']-r['solar']).sum()),
                mean_price_brl_mwh=float(r['price'].mean()),max_price_brl_mwh=float(max(r['price'])),
                objective_million_brl=r['objective_million_brl'],reserve_priced_hours=r['reserve_priced_hours']))
            scenario_paths.extend(records_for(operator,r,name))
        except ValueError as e:
            experiments.append(dict(case=name,status=str(e),**{k:None for k in ['hydro_gwh','thermal_gwh','renewable_cut_gwh','mean_price_brl_mwh','max_price_brl_mwh','objective_million_brl','reserve_priced_hours']}))
    add_case('baseline',op)
    add_case('commitment_proxy_candidate',GridOperator(schedule_penalty=cfg['thermal_schedule_penalty_candidate_brl_mwh']))
    add_case('half_commitment_proxy_candidate',GridOperator(schedule_penalty=cfg['thermal_schedule_penalty_candidate_brl_mwh']/2))
    add_case('no_ramps',GridOperator(ramps=False))
    add_case('no_minimum_output',GridOperator(minima=False))
    add_case('no_reserve',GridOperator(reserve_fraction=0))
    add_case('reserve_5_percent',GridOperator(reserve_fraction=.05))
    add_case('water_80_percent',GridOperator(water_multiplier=.8))
    add_case('water_120_percent',GridOperator(water_multiplier=1.2))
    add_case('hydro_80_segments',GridOperator(hydro_segments=80))
    # Explicit illustrative storage schedule: 12 GWh charged, 10.8 GWh exported.
    # This is not a new household equilibrium or a calibrated battery adoption.
    shift=np.zeros(24);shift[10:16]=2.;shift[18:22]=-2.7
    add_case('storage_12_gwh_90pct_roundtrip',op,op.reference_load+shift)
    extra=np.zeros(24);extra[18:22]=5.
    add_case('evening_load_plus_5gw',op,op.reference_load+extra)
    # Replay the actual saved household BESS path, without modifying households.
    source=ROOT.parents[1]/'results/simulations/bess_25pct_pvowner/bess_alpha2_pvowner25pct_trajectory.csv'
    data=np.genfromtxt(source,delimiter=',',names=True)
    def average(col):
        result=[]
        for t in range(24):
            nodes=np.r_[t,data['hour'][(data['hour']>t)&(data['hour']<t+1)],t+1]
            result.append(np.trapz(np.interp(nodes,data['hour'],data[col]),nodes))
        return np.array(result)
    q0=average('baseline_Q_kw_per_household');q=average('Q_kw_per_household')
    replay=op.solve_household_exchange(q,q0)
    add_case('saved_household_bess_ex_post',op,replay['load'])
    background=op.reference_load-q0*cfg['households']/1e6
    write_csv(OUT/'household_grid_coupling.csv',[dict(hour=t,baseline_kw_per_household=q0[t],exchange_kw_per_household=q[t],
        background_grid_requirement_gw=background[t],reference_grid_requirement_gw=op.reference_load[t],
        controlled_grid_requirement_gw=replay['load'][t],wholesale_brl_kwh=replay['price'][t]/1000) for t in range(24)])
    summary['household_replay']=dict(source=str(source.relative_to(ROOT.parents[1])),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        interpretation='Ex post replay under revised supply, not a recomputed equilibrium',
        minimum_background_requirement_gw=float(background.min()),
        total_cost_change_million_brl=replay['objective_million_brl']-base['objective_million_brl'])
    summary['assumptions']=dict(reserve=cfg['reserve_status'],scope=cfg['validation_scope'],
        limitations='Single-month copperplate model; empirical thermal envelopes, no binary commitment/network/cascades/forecast uncertainty; observed renewable output is a conditional ceiling; hydro cost is an effective CMO fit; unknown fixed thermal costs excluded')
    summary['artifacts_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'prepare.py',ROOT/'dispatch.py',ROOT/'run.py',ROOT/'data/parameters.json',ROOT/'data/days.json']}
    write_csv(OUT/'sensitivity.csv',experiments);write_csv(OUT/'scenario_trajectories.csv',scenario_paths)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary['holdout'],indent=2))


if __name__=='__main__':main()
