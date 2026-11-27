"""Validate PV-growth trajectories and the extended MFG ownership sweep."""
from results_study import *


def main():
    rows=[];checks=[];certificates=[]
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    reference=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    before=json.loads((STUDY/'before_hashes.json').read_text())
    unchanged={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
        for name,digest in before.items() if name.replace('\\','/').startswith('results/')}
    assert all(unchanged.values()),[n for n,v in unchanged.items() if not v]
    for solar in SOLARS:
        common_baseline=None
        for pct in MFG_OWNERSHIP:
            source=case_dir(solar,pct)
            baseline_data=loadcsv(source/'baseline/trajectory.csv')
            baseline=average(baseline_data['Q'],baseline_data['hour'])
            if common_baseline is None:common_baseline=baseline.copy()
            else:assert max(abs(baseline-common_baseline))<1e-10
            config=np.loadtxt(source/'households_production/household_config.csv',delimiter=',')
            assert abs(config[2]-solar*pct/100)<1e-12
            assert abs(config[3]-.16/(REFERENCE_SHARE*pct/100))<1e-9
            for method in METHODS if pct==25 else ['baseline','mfg']:
                dest=location(solar,pct,method)
                raw=next(csv.DictReader((dest/'summary.csv').open()))
                row={k:(v if k in ['method','converged'] else float(v)) for k,v in raw.items()}
                a=loadcsv(dest/'trajectory.csv');assert len(a)==1000
                assert max(abs(a['hour']-np.arange(1000)*.024))<1e-11
                assert max(abs(a['Q']-baseline_data['Q']-a['power']))<1e-9
                assert max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-8
                assert abs(a['B_start'][0])<1e-10
                E=row['capacity_kwh'];P=row['power_kw']
                assert min(a['B_start'])>-1e-8 and max(a['B_end'])<E+1e-8
                assert max(abs(a['power']))<P+1e-8
                if method!='baseline':assert max(abs(config[:2]-[E,P]))<1e-12
                assert min(a['absolute_power']-abs(a['power']))>-1e-8
                assert abs(row['throughput_cost']-.003*.024*sum(a['absolute_power']))<1e-9
                assert abs(row['common_cost']-row['physical_cost']-row['throughput_cost'])<1e-9
                assert row['balance_error']<1e-8 and row['operator_stationarity']<1e-8 and row['reserve_margin_gw']>0
                q=average(a['Q'],a['hour'])
                if method in ['mfg','vpp','bess']:
                    if method=='bess':
                        cert=json.loads((dest/'certificate.json').read_text())
                        assert cert['passed'] and cert['linear_oracle_gap']<1e-8
                    else:
                        cert=json.loads((dest/'summary.json').read_text())
                        assert cert['converged'] and cert['fresh_hjb_gap']<1e-8
                        if method=='mfg':assert cert['signal_residual']<1e-6
                        elif solar!=REFERENCE_SHARE:
                            additional=json.loads((dest/'adoption_certificate.json').read_text())
                            assert additional['passed'] and all(p['passed'] for p in additional['probe_checks'])
                            fd=json.loads((dest/'bill_derivative_check.json').read_text())
                            assert fd['passed'] and fd['solution_sha256']==hashlib.sha256((dest/'solution.npz').read_bytes()).hexdigest()
                    certificates.append(dict(pv_share=solar,ownership=pct,method=method,certificate=cert))
                    solution=np.load(dest/'solution.npz');assert max(abs(solution['q']-q))<1e-9
                    supply=solution['hydro']+op.fixed+solution['wind']+solution['solar']+op.incidence@solution['flow']
                    for region in range(4):supply[region]+=solution['thermal'][op.plant_regions==region].sum(axis=0)
                    load=op.household_load(q,reference)
                    balance=float(max(abs(supply-load).ravel()));assert balance<1e-8
                    resource=np.vstack([solution['hydro'],solution['thermal']])
                    assert np.min(resource-op.lower)>-1e-8 and np.max(resource-op.caps)<1e-8
                    hourly=resource@op.hour_average.T;caps=op.caps@op.hour_average.T
                    change=np.diff(np.c_[op.initial,hourly],axis=1)
                    previous=np.c_[np.maximum(op.initial,caps[:,0]),caps[:,:-1]]
                    assert np.max(change-op.up[:,None])<1e-8
                    assert np.max(-change-np.maximum(op.down[:,None],previous-caps))<1e-8
                    assert np.max(abs(solution['flow'])-op.flow_caps[:,None])<1e-8
                    assert np.min(solution['reservoir'])>-1e-8
                    deliverable=np.minimum(op.caps-resource,op.up[:,None]*op.cfg['reserve_response_hours'])
                    reserve=float(np.min(deliverable.sum(axis=0)-op.rho*load.sum(axis=0)));assert reserve>0
                    H=solution['hydro'];energy=H.sum(axis=1)*op.dt
                    physical=(np.sum(solution['thermal']*np.array(op.data['thermal_cost_brl_mwh'])[:,None])*op.dt+
                        np.sum(.5*op.kappa*H*H/op.hcap)*op.dt+
                        np.sum(op.a*energy+.5*op.beta/op.Smax*energy**2))/(1000*(op.cfg['households']/1e6))
                    cost_error=abs(physical-row['physical_cost']);assert cost_error<1e-8
                    checks.append(dict(pv_share=solar,ownership=pct,method=method,balance_error=balance,
                                       physical_cost_error=cost_error,reserve_margin=reserve))
                if 'dispatch.csv' in [p.name for p in dest.iterdir()]:
                    dispatch=loadcsv(dest/'dispatch.csv')
                    if 'national_grid_requirement_gw' in dispatch.dtype.names:
                        assert max(abs(dispatch['national_grid_requirement_gw']-op.household_load(q,reference).sum(axis=0)))<1e-8
                row.update(pv_share=solar,battery_ownership=pct,
                    export_energy_kwh=float(np.maximum(-q,0).sum()/12),
                    export_hours=float(np.count_nonzero(q < -1e-9)/12),
                    minimum_control_load=float(a['Q'].min()),**terms(q,baseline))
                rows.append(row)
        subset=[r for r in rows if r['pv_share']==solar]
        base=next(r for r in subset if r['method']=='baseline')
        bmp=next(r for r in subset if r['method']=='bmp' and r['battery_ownership']==25)
        denominator=base['shape_stress']-bmp['shape_stress'];assert denominator>0
        for r in subset:
            r.update(recovery_percent=100*(base['shape_stress']-r['shape_stress'])/denominator,
                     cost_saving_percent=100*(base['common_cost']-r['common_cost'])/base['common_cost'])
        table={r['method']:r for r in subset if r['battery_ownership']==25}
        assert table['bess']['common_cost']<=min(table[m]['common_cost'] for m in ['mfg','vpp'])+1e-8
    assert len(rows)==len(SOLARS)*(len(METHODS)+2*(len(MFG_OWNERSHIP)-1))
    assert len(certificates)==len(SOLARS)*(len(MFG_OWNERSHIP)+2)
    (STUDY/'summary.json').write_text(json.dumps(rows,indent=2))
    fields=['pv_share','battery_ownership','method','common_cost','cost_saving_percent','recovery_percent','maximum_absolute_ramp','minimum_load','minimum_control_load','export_energy_kwh','export_hours','capacity_kwh','power_kw']
    savecsv(STUDY/'summary.csv',[{k:r[k] for k in fields} for r in rows])
    savecsv(STUDY/'physical_checks.csv',checks)
    diagnostics=[{k:r[k] for k in ['pv_share','battery_ownership','minimum_load','minimum_control_load','export_energy_kwh','export_hours']}
                 for r in rows if r['method']=='mfg']
    savecsv(STUDY/'ownership_diagnostics.csv',diagnostics)
    validation=dict(passed=True,total_records=len(rows),optimizer_certificates=len(certificates),
        max_balance_error=max(c['balance_error'] for c in checks),
        max_physical_cost_error=max(c['physical_cost_error'] for c in checks),
        max_mfg_price_residual=max(c['certificate']['signal_residual'] for c in certificates if c['method']=='mfg'),
        max_mfg_gap=max(c['certificate']['fresh_hjb_gap'] for c in certificates if c['method']=='mfg'),
        max_vpp_gap=max(c['certificate']['fresh_hjb_gap'] for c in certificates if c['method']=='vpp'),
        max_bess_gap=max(c['certificate']['linear_oracle_gap'] for c in certificates if c['method']=='bess'),
        reused_source_files_unchanged=len(unchanged),growth_battery_cap=1.,
        table_ownership=.25,diagnostic_ownership=[pct/100 for pct in MFG_OWNERSHIP],
        plot_ownership=[pct/100 for pct in PLOT_OWNERSHIP],
        recovery_reference='Own-PV no battery and BMP at 25% conditional ownership')
    (STUDY/'validation.json').write_text(json.dumps(validation,indent=2))
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
