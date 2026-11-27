"""Build a conditional SIN dispatch backtest from the archived ONS sources.

Only 1--20 September observations identify coefficients or operating envelopes.
21--30 September is held out. No data from a battery scenario enters fitting.
"""
from pathlib import Path
import csv
import hashlib
import json
import importlib.util
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / 'brazil_operator_calibration'
_spec = importlib.util.spec_from_file_location('ons_original_prepare', ARCHIVE/'prepare.py')
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
ALIASES, norm = _original.ALIASES, _original.norm
open_source,source_digest=_original.open_source,_original.source_digest

RAW = ARCHIVE / 'data/raw'
OUT = ROOT / 'data'
HOUSEHOLDS = 82_682_000


def rows(name):
    with open_source(RAW / (name + '.csv'),encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f, delimiter=';')


def write_csv(path, records):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def main():
    OUT.mkdir(exist_ok=True)
    # Verify every archived source before using it.
    manifest = json.loads((RAW / 'manifest.json').read_text())
    for m in manifest:
        digest = source_digest(RAW / m['file'])
        if digest != m['sha256']:
            raise ValueError(f"Changed raw source: {m['file']}")
    ref_path = ARCHIVE / 'data/processed/reference.json'
    ref = json.loads(ref_path.read_text())['dates']
    dates = sorted(ref)
    train = [d for d in dates if int(d[-2:]) <= 20]
    test = [d for d in dates if int(d[-2:]) > 20]
    gen = defaultdict(lambda: defaultdict(lambda: np.zeros(24)))
    cap = defaultdict(lambda: defaultdict(lambda: np.zeros(24)))
    seen_g = defaultdict(lambda: defaultdict(set))
    seen_c = defaultdict(lambda: defaultdict(set))
    names, fuels = {}, {}
    missing_generation_rows = missing_availability_rows = 0
    for r in rows('generation'):
        d, hour, key = r['din_instante'][:10], int(r['din_instante'][11:13]), r['id_ons']
        if d not in ref or norm(r['nom_tipousina']) not in ('TERMICA', 'NUCLEAR'):
            continue
        names[key], fuels[key] = r['nom_usina'], norm(r['nom_tipocombustivel'])
        if not r['val_geracao']:
            missing_generation_rows += 1
            continue
        gen[d][key][hour] += float(r['val_geracao'])
        seen_g[d][key].add(hour)
    for r in rows('availability'):
        d, hour, key = r['din_instante'][:10], int(r['din_instante'][11:13]), r['id_ons']
        if d not in ref or r['id_tipousina'] != 'UTE':
            continue
        if not r['val_dispoperacional']:
            missing_availability_rows += 1
            continue
        cap[d][key][hour] += float(r['val_dispoperacional'])
        seen_c[d][key].add(hour)
    cvu_rows = list(rows('cvu'))
    costs = {}
    for d in dates:
        matches = defaultdict(list)
        for r in cvu_rows:
            if r['dat_iniciosemana'] <= d <= r['dat_fimsemana']:
                key = ALIASES.get(norm(r['nom_usina']), norm(r['nom_usina']))
                matches[key].append(float(r['val_cvu']))
        costs[d] = {k: v[0] for k, v in matches.items() if len(v) == 1 and v[0] > 0}
    # Selection uses training only. No changing the plant basket on the holdout.
    plants = sorted(k for k in names if fuels[k] != 'NUCLEAR'
                    and all(norm(names[k]) in costs[d] and len(seen_c[d][k]) == 24
                            and len(seen_g[d][k]) == 24 for d in train))
    if not plants:
        raise ValueError('No complete matched training fleet')
    for d in test:
        for k in plants:
            if len(seen_c[d][k]) != 24 or len(seen_g[d][k]) != 24 or norm(names[k]) not in costs[d]:
                raise ValueError(f'Incomplete holdout inputs: {d} {k}; do not silently drop plants')
    storage = defaultdict(lambda: np.zeros(2))
    for r in rows('storage'):
        storage[r['ear_data'][:10]] += [float(r['ear_verif_ree_mwmes']), float(r['ear_max_ree'])]
    # Prior-day EAR is known at dispatch start; same-day end storage is not a feature.
    day_data, X, y = {}, [], []
    audit = []
    for j, k in enumerate(plants):
        series = np.concatenate([gen[d][k] for d in train])
        differences = np.diff(series)
        maxcap = max(max(cap[d][k]) for d in train)
        # Effective historical operating envelopes, NOT engineering ratings.
        floor = max(0., float(np.quantile(series, .01))) * .9
        up = max(float(np.max(differences)), .02 * maxcap) * 1.10
        down = max(float(np.max(-differences)), .02 * maxcap) * 1.10
        audit.append(dict(ons_id=k,plant=names[k],fuel=fuels[k],minimum_mw=floor,
                          ramp_up_mw_h=up,ramp_down_mw_h=down,
                          training_generation_mwh=float(series.sum())))
    hydro_series = np.concatenate([np.array(ref[d]['balance'])[:, 0] for d in train])
    dh = np.diff(hydro_series)
    hydro_envelope = dict(minimum_mw=float(np.quantile(hydro_series, .01)) * .9,
                          ramp_up_mw_h=float(max(dh)) * 1.10,
                          ramp_down_mw_h=float(max(-dh)) * 1.10)
    for d in dates:
        v = ref[d]; b = np.array(v['balance'])
        previous = (date.fromisoformat(d) - timedelta(days=1)).isoformat()
        s = storage[previous]
        if s[1] <= 0:
            raise ValueError(f'Missing initial EAR: {previous}')
        hcap = np.asarray(v['hydro_available'])
        cmo = np.asarray(v['cmo_weighted']).reshape(24, 2).mean(axis=1)
        g = np.array([gen[d][k] for k in plants])
        c = np.array([cap[d][k] for k in plants])
        fixed = b[:, 1] - g.sum(axis=0)
        solar = b[:, 3] - np.asarray(v['distributed_solar'])
        if min(fixed.min(), solar.min(), c.min()) < -1e-6:
            raise ValueError(f'Invalid residual/availability on {d}')
        initial_h = float(np.array(ref[previous]['balance'])[-1, 0]) if previous in ref else float(b[0, 0])
        initial_g = [float(gen[previous][k][-1]) if previous in ref else float(gen[d][k][0]) for k in plants]
        day_data[d] = dict(hydro_mw=b[:, 0].tolist(), thermal_mw=b[:, 1].tolist(),
            hydro_capacity_mw=hcap.tolist(), thermal_capacity_mw=c.tolist(),
            thermal_observed_mw=g.tolist(), thermal_cost_brl_mwh=[costs[d][norm(names[k])] for k in plants],
            prior_day_thermal_schedule_mw=[gen[previous][k].tolist() if previous in ref else [initial_g[j]]*24 for j,k in enumerate(plants)],
            fixed_thermal_mw=fixed.tolist(), wind_mw=b[:, 2].tolist(), solar_mw=solar.tolist(),
            central_requirement_mw=(b[:, :4].sum(axis=1)-np.array(v['distributed_solar'])).tolist(),
            reported_load_mw=b[:, 4].tolist(), mmgd_solar_mw=v['distributed_solar'],
            cmo_brl_mwh=cmo.tolist(), initial_hydro_mw=initial_h, initial_thermal_mw=initial_g,
            initial_storage_mwh=float(s[0]*720), storage_capacity_mwh=float(s[1]*720),
            initial_storage_fraction=float(s[0]/s[1]),
            matched_thermal_energy_fraction=float(g.sum()/b[:, 1].sum()))
        if d in train:
            X.extend(np.column_stack([np.ones(24), b[:, 0]/hcap, np.full(24, 1-s[0]/s[1])]))
            y.extend(cmo)
    coefficients, _ = nnls(np.asarray(X), np.asarray(y))
    fitted = np.asarray(X) @ coefficients
    config = dict(model_version='sin_conditional_dispatch_v2', households=HOUSEHOLDS,
        training_dates=train, holdout_dates=test, reference_day='2024-09-05',
        coefficients=dict(intercept_brl_mwh=float(coefficients[0]),
                          hydro_utilization_brl_mwh=float(coefficients[1]),
                          reservoir_depletion_brl_mwh=float(coefficients[2])),
        fit_rmse_brl_mwh=float(np.mean((fitted-y)**2)**.5),
        fit_design_condition_number=float(np.linalg.cond(X)),
        hydro_envelope=hydro_envelope, plants=audit,
        hydro_segments=40, reserve_fraction=0.03, reserve_response_hours=0.25,
        reserve_status='Scenario assumption; 3% demand deliverable within 15 min, not an ONS-calibrated requirement',
        price_multiplier=1.0, price_units='BRL/MWh wholesale; divide by 1000 for BRL/kWh',
        identification='Nonnegative hourly CMO regression on hydro utilization and prior-day reservoir depletion; reduced-form opportunity/flexibility cost, not a DECOMP future-cost function',
        operating_envelopes='Training 1st percentile times 0.9 for minima; max observed positive/negative ramp times 1.1; thermal floor on ramp rate is 2% of maximum training capacity per hour',
        validation_scope='Conditional replay: same-day availability, renewables, weekly CVU and uncosted thermal residual are exogenous observed inputs. Prior-hour dispatch initializes ramps. No forecast accuracy claim.',
        source_manifest=manifest, processed_reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        missing_generation_rows=missing_generation_rows, missing_availability_rows=missing_availability_rows,
        missing_data_policy='Only complete training plants enter the flexible basket; missing readings are not interpreted as zero; aggregate remaining thermal production is the observed fixed residual')
    (OUT/'parameters.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (OUT/'days.json').write_text(json.dumps(day_data, indent=2), encoding='utf-8')
    write_csv(OUT/'plant_operating_envelopes.csv', audit)
    # Estimate an effective cost of departing from a known prior-day thermal
    # schedule. It stands in for omitted commitments, not measured startup costs.
    # Day 1 has no previous-day hourly schedule and is excluded from this fit.
    from dispatch import GridOperator
    friction_fit=[]
    for penalty in [0.,10.,25.,50.,100.,200.,400.,800.,1600.]:
        absolute=energy=0.
        for d in train[1:]:
            op=GridOperator(d,schedule_penalty=penalty)
            result=op.solve()
            observed=np.asarray(day_data[d]['thermal_observed_mw'])/1000
            absolute+=np.abs(result['thermal']-observed).sum()
            energy+=observed.sum()
        friction_fit.append(dict(schedule_penalty_brl_mwh=penalty,training_plant_normalized_absolute_error=float(absolute/energy)))
    selected=min(friction_fit,key=lambda x:x['training_plant_normalized_absolute_error'])
    config['thermal_schedule_penalty_candidate_brl_mwh']=selected['schedule_penalty_brl_mwh']
    # An optimum at the upper search boundary does not identify an adjustment
    # cost. Preserve the physical-cost baseline and expose this as sensitivity.
    config['thermal_schedule_penalty_brl_mwh']=0. if selected['schedule_penalty_brl_mwh']==1600. else selected['schedule_penalty_brl_mwh']
    config['thermal_schedule_identification']='Discrete training-only minimum of normalized absolute plant-generation error on days 2--20; prior-day hourly output is the schedule proxy, not a known future commitment; effective adjustment cost, not measured startup cost'
    config['schedule_penalty_at_search_boundary']=selected['schedule_penalty_brl_mwh'] in (0.,1600.)
    config['schedule_penalty_status']='Upper-bound fit rejected as an identified cost; candidate retained only as commitment-proxy sensitivity' if selected['schedule_penalty_brl_mwh']==1600. else 'Interior training fit (or zero penalty selected)'
    config['schedule_penalty_fit']=friction_fit
    (OUT/'parameters.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    write_csv(OUT/'schedule_penalty_fit.csv',friction_fit)
    print('SCHEDULE FIT',selected,flush=True)
    print(json.dumps({k: config[k] for k in ['coefficients','fit_rmse_brl_mwh','fit_design_condition_number']}))
    print(f'{len(plants)} thermal plants; {len(train)} training days; {len(test)} held-out days')


if __name__ == '__main__':
    main()
