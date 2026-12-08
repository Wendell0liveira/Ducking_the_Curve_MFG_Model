"""Independent checks for every scenario in the revised reduced-weight paper."""
from paper_weight70 import *
from reporting import average,terms
import time


def main(*, price_transform=None, previous_study=None):
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
    ref=np.loadtxt(OUT/'pvowner10pct/households_production/baseline.csv',delimiter=',')
    rows=[];certs=[];physical=[];lpchecks=[];reuse=[];bmpchecks=[];infeasible=[];qualified=[];touchecks=[]
    for s,p in cases():
        folder=case_dir(s,p)
        if args.partial and not case_complete(s,p):continue
        if args.partial and full_case(s,p) and not (folder/'benchmarks_refreshed.json').exists():continue
        while args.wait and not case_complete(s,p):time.sleep(2)
        assert case_complete(s,p),str(folder)
        config=np.loadtxt(folder/'households_production/household_config.csv',delimiter=',')
        assert abs(config[3]-gamma_config(s,p))<1e-12
        baseline=loadcsv(folder/'baseline/trajectory.csv')
        methods=METHODS if full_case(s,p) else (['baseline','mfg','tou'] if tou_case(s,p) else ['baseline','mfg'])
        for method in methods:
            dest=location(s,p,method);a=loadcsv(dest/'trajectory.csv')
            raw=next(csv.DictReader((dest/'summary.csv').open()))
            r={k:(v if k in ['method','converged','operator_feasible','household_feasible'] else float(v)) for k,v in raw.items()}
            unavailable=(dest/'infeasibility.json').exists()
            adoption=dest/'adoption_certificate.json'
            unconverged=(method=='vpp' and (dest/'optimization_status.json').exists() and
                         not (adoption.exists() and json.loads(adoption.read_text()).get('passed',False)))
            if unconverged:assert s==.1 and p==10
            if method!='bess':
                assert r['converged'].lower()==('false' if unavailable or unconverged else 'true')
                for key,expected in dict(entropy=ENTROPY,barrier=BARRIER,operator_steps=288,
                        household_steps=1000,Nb=141,Nd=141,reporting_steps=288).items():
                    assert r[key]==expected,(s,p,method,key)
            if method!='baseline':
                assert abs(r['capacity_kwh']-config[0])<1e-9 and abs(r['power_kw']-config[1])<1e-9
            assert len(a)==1000 and max(abs(a['hour']-np.arange(1000)*.024))<1e-11
            assert max(abs(a['Q']-baseline['Q']-a['power']))<1e-9
            assert max(abs(a['B_end']-a['B_start']-.024*a['power']))<1e-8
            assert min(a['B_start'])>-1e-8 and max(a['B_end'])<r['capacity_kwh']+1e-8
            assert max(abs(a['power']))<r['power_kw']+1e-8
            assert min(a['absolute_power']-abs(a['power']))>-1e-8
            assert abs(r['throughput_cost']-.003*.024*sum(a['absolute_power']))<1e-9
            q=average(a['Q'],a['hour']);base=average(baseline['Q'],baseline['hour'])
            if method=='tou':
                assert tou_complete(s,p)
                expected=core.average_saved(tou_tariff(np.linspace(0,24,289)),np.arange(288)/12,np.arange(1001)*.024)
                assert max(abs(a['signal']-expected))<1e-12
                assert r['bellman_error']<1e-8 and r['mass_error']<1e-8
                from australia_adoption import physical_problem
                check,_=physical_problem(op,op.household_load(q,ref))
                assert check['feasible'] != unavailable
                touchecks.append(dict(pv_share=s,battery_ownership=p,tariff_shift=TOU_SHIFT,**check))

            if unavailable:
                assert method=='tou'
                from australia_adoption import physical_problem
                certificate=json.loads((dest/'infeasibility.json').read_text())
                load=op.household_load(q,ref)
                independent,_=physical_problem(op,load)
                assert not independent['feasible'] and independent['solver_status']==2
                floor=op.fixed+op.lower[:op.nr]
                for region in range(op.nr):floor[region]+=op.lower[op.nr:][op.plant_regions==region].sum(axis=0)
                margin=load.sum(axis=0)-floor.sum(axis=0)
                assert abs(min(margin)-certificate['minimum_national_floor_margin_gw'])<1e-7
                if certificate['national_floor_witness']:assert min(margin)<-1e-7
                witness=np.load(dest/'infeasibility_witness.npz');x=witness['dispatch_variables'];extra=witness['extra_absorption_gw']
                assert max(abs(witness['load']-load).ravel())<1e-8
                assert max(abs(op.eq@x-np.r_[(load+extra-op.fixed).ravel(),np.zeros(op.nr)]))<2e-7
                rhs=op.rhs.copy();rhs[op.reserve_rows]=-op.rho*(load+extra).sum(axis=0)
                assert max(op.upper@x-rhs)<2e-7 and min(x-op.lb)>-2e-7 and max(x-op.ub)<2e-7
                assert min(extra.ravel())>-2e-7 and r['bellman_error']<1e-8 and r['mass_error']<1e-8
                assert abs(r['local_penalty']-.024*sum(a['local_penalty']))<1e-8
                r.update(operator_feasible=False,common_cost=None,physical_cost=None,pv_share=s,battery_ownership=p,
                    optimizer_target_met=True,excluded_from_published_comparisons=False,
                    penetration_percent=p,minimum_control_load=float(min(a['Q'])),
                    export_energy_kwh=float(np.maximum(-q,0).sum()/12),**terms(q,base))
                rows.append(r);infeasible.append(dict(pv_share=s,battery_ownership=p,method=method,certificate=certificate))
                continue
            assert r['balance_error']<1e-8 and r['operator_stationarity']<1e-8 and r['reserve_margin_gw']>0
            assert abs(r['common_cost']-r['physical_cost']-r['throughput_cost'])<1e-9
            if method!='bess':
                assert abs(r['physical_cost']-r['thermal_cost']-r['water_cost']-r['hydro_flexibility_cost'])<1e-8
                assert abs(r['local_penalty']-.024*sum(a['local_penalty']))<1e-8
                assert abs(r['collective_bill_objective']-(.024*a['market_price']@a['Q']+r['local_penalty']))<1e-8
            dispatch=loadcsv(dest/'dispatch.csv')
            assert len(dispatch)==288
            if method!='bess':
                assert max(abs(dispatch['national_grid_requirement_gw']-dispatch['hydro_gw']-
                    dispatch['thermal_gw']-dispatch['wind_gw']-dispatch['solar_gw']))<1e-8
            if method in ['bess','bmp']:
                source=original_location(s,p,method)
                fresh=json.loads((folder/'benchmarks_refreshed.json').read_text())
                assert fresh['passed']
                assert hashlib.sha256((dest/'trajectory.csv').read_bytes()).hexdigest()==fresh[method+'_trajectory_sha256']
                reuse.append(dict(pv_share=s,battery_ownership=p,method=method,
                    warm_start_source=str(source.relative_to(ROOT)),
                    fresh_optimization='reused_from' not in fresh, certified_source=fresh.get('reused_from')))
                if method=='bmp':
                    diagnostic=folder/'bmp_qp_diagnostics.json'
                    shutil.copyfile(diagnostic,dest/'bmp_qp_diagnostics.json')
                    qp=json.loads(diagnostic.read_text())
                    assert qp['status'] in ['Solved','AlmostSolved']
                    assert qp['household_steps']==1000 and qp['reporting_steps']==288
                    assert max(qp['primal_residual'],qp['dual_residual'],abs(qp['unscaled_primal_dual_gap']))<1e-8
                    assert abs(qp['objective']-terms(q,base)['shape_stress']-.02*.024*sum(a['absolute_power']))<1e-8
                    bmpchecks.append(qp)
            if method in ['mfg','vpp','bess']:
                certificate=json.loads((dest/('certificate.json' if method=='bess' else 'summary.json')).read_text())
                if unconverged:
                    assert not certificate['converged'] and certificate['fresh_hjb_gap']>1e-8
                    assert certificate['excluded_from_published_comparisons']
                    qualified.append(dict(pv_share=s,battery_ownership=p,method=method,certificate=certificate))
                elif method=='bess':
                    assert certificate['passed'] and certificate['linear_oracle_gap']<1e-8
                    assert certificate['entropy']==ENTROPY and certificate['barrier']==BARRIER
                    assert certificate['control_steps']==1000 and certificate['operator_steps']==288 and certificate['reporting_minutes']==5
                else:
                    assert certificate['converged'] and certificate['fresh_hjb_gap']<1e-8
                    if method=='mfg':assert certificate['signal_residual']<1e-6
                    else:
                        extra=json.loads((dest/'adoption_certificate.json').read_text())
                        assert extra['passed'] and all(v['passed'] for v in extra['probe_checks'])
                        assert abs(extra['preference_scale']-config[3]) < 1e-12
                        derivative=json.loads((dest/'bill_derivative_check.json').read_text())
                        assert derivative['passed'] and derivative['solution_sha256']==hashlib.sha256((dest/'solution.npz').read_bytes()).hexdigest()
                if not unconverged:certs.append(dict(pv_share=s,battery_ownership=p,method=method,certificate=certificate))
                sol=np.load(dest/'solution.npz');assert max(abs(sol['q']-q))<1e-9
                supply=sol['hydro']+op.fixed+sol['wind']+sol['solar']+op.incidence@sol['flow']
                for k in range(4):supply[k]+=sol['thermal'][op.plant_regions==k].sum(axis=0)
                balance=float(max(abs(supply-op.household_load(q,ref)).ravel()));assert balance<1e-8
                resource=np.vstack([sol['hydro'],sol['thermal']])
                assert np.min(resource-op.lower)>-1e-8 and np.max(resource-op.caps)<1e-8
                for name,available in [('wind',op.wind),('solar',op.solar)]:
                    assert np.min(sol[name])>-1e-8 and np.max(sol[name]-available)<1e-8
                hourly=resource@op.hour_average.T;caps=op.caps@op.hour_average.T
                change=np.diff(np.c_[op.initial,hourly],axis=1);previous=np.c_[np.maximum(op.initial,caps[:,0]),caps[:,:-1]]
                assert np.max(change-op.up[:,None])<1e-8
                assert np.max(-change-np.maximum(op.down[:,None],previous-caps))<1e-8
                assert np.max(abs(sol['flow'])-op.flow_caps[:,None])<1e-8 and np.min(sol['reservoir'])>-1e-8
                reserve=float(np.min(np.minimum(op.caps-resource,op.up[:,None]*op.cfg['reserve_response_hours']).sum(axis=0)-op.rho*op.household_load(q,ref).sum(axis=0)))
                assert reserve>0
                H=sol['hydro'];energy=H.sum(axis=1)*op.dt
                assert np.max(abs(sol['reservoir']-(op.S0[:,None]-np.cumsum(H,axis=1)*op.dt)))<1e-8
                cost=(np.sum(sol['thermal']*np.array(op.data['thermal_cost_brl_mwh'])[:,None])*op.dt+
                    np.sum(.5*op.kappa*H*H/op.hcap)*op.dt+
                    np.sum(op.a*energy+.5*op.beta/op.Smax*energy**2))/(1000*(op.cfg['households']/1e6))
                error=abs(cost-r['physical_cost']);assert error<1e-8
                physical.append(dict(pv_share=s,battery_ownership=p,method=method,balance_error=balance,cost_error=error,reserve_margin=reserve))
            r.update(operator_feasible=True,pv_share=s,battery_ownership=p,penetration_percent=p,
                excluded_from_published_comparisons=bool(unconverged),optimizer_target_met=not unconverged,
                minimum_control_load=float(min(a['Q'])),export_energy_kwh=float(np.maximum(-q,0).sum()/12),**terms(q,base))
            rows.append(r)
            if not args.partial and s==REFERENCE_SHARE and p in PCTS:
                lp=op.solve(op.household_load(q,ref));op.check(lp)
                price=loadcsv(dest/'dispatch.csv')['price'];exact=lp['price']*2.9606004068267104/1000
                if price_transform is not None:exact=price_transform(exact)
                lpchecks.append(dict(penetration=p,method=method,price_mae=float(np.mean(abs(price-exact))),
                    price_max_error=float(max(abs(price-exact))),smooth_physical_cost=r['physical_cost'],
                    lp_cost=float(lp['objective']/(op.cfg['households']/1e6)),
                    signed_cost_difference_pct=float(100*(r['physical_cost']/(lp['objective']/(op.cfg['households']/1e6))-1))))
        if full_case(s,p):
            compared={r['method']:r for r in rows if r['pv_share']==s and r['battery_ownership']==p}
            assert compared['bess']['common_cost']<=min(compared[m]['common_cost'] for m in ['mfg','vpp'])+1e-8,(s,p,'BESS benchmark requires refinement')
        print('VALIDATED',100*s,p,flush=True)
    if args.partial:
        report=dict(passed=True,complete_campaign=False,checked_records=len(rows),
            optimizer_certificates=len(certs),physical_reconstructions=len(physical),weight_factor=FACTOR)
        (STUDY/'partial_validation.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True);return
    for s in SOLARS:
        data=[r for r in rows if r['pv_share']==s];base=next(r for r in data if r['method']=='baseline')
        bmp25=next(r for r in data if r['method']=='bmp' and r['battery_ownership']==25)
        bmp100=next((r for r in data if r['method']=='bmp' and r['battery_ownership']==100),None)
        for r in data:
            r['cost_saving_percent']=(100*(base['common_cost']-r['common_cost'])/base['common_cost'] if r['operator_feasible'] else None)
            r['recovery_percent']=100*(base['shape_stress']-r['shape_stress'])/(base['shape_stress']-bmp25['shape_stress'])
            r['recovery_full_percent']=(100*(base['shape_stress']-r['shape_stress'])/
                (base['shape_stress']-bmp100['shape_stress']) if bmp100 is not None else None)
    assert len(rows)==120 and len(certs)==59-len(qualified)
    reported_vpp={(REFERENCE_SHARE,p) for p in PCTS}|{(s,25) for s in SOLARS}|{(.05,100),(.1,100)}
    assert all((r['pv_share'],r['battery_ownership']) not in reported_vpp for r in qualified)
    (STUDY/'qualified_optimizers.json').write_text(json.dumps(qualified,indent=2))
    (STUDY/'summary.json').write_text(json.dumps(rows,indent=2))
    fields=['pv_share','battery_ownership','method','operator_feasible','optimizer_target_met','excluded_from_published_comparisons','common_cost','cost_saving_percent','recovery_percent','recovery_full_percent','maximum_absolute_ramp','minimum_load']
    savecsv(STUDY/'summary.csv',[{k:r[k] for k in fields} for r in rows])
    savecsv(STUDY/'physical_checks.csv',physical);savecsv(STUDY/'same_demand_lp.csv',lpchecks)
    (STUDY/'refreshed_benchmarks.json').write_text(json.dumps(reuse,indent=2))
    (STUDY/'infeasible_cases.json').write_text(json.dumps(infeasible,indent=2))
    validation=dict(passed=True,publication_ready=True,data_integrity_passed=True,
        all_optimizer_targets_met=not qualified,all_reported_comparisons_validated=True,
        unconverged_supporting_records=len(qualified),
        optimizer_counts={m:sum(c['method']==m for c in certs) for m in ['mfg','vpp','bess']},
        total_records=len(rows),optimizer_certificates=len(certs),
        weight_factor=FACTOR,exchange_numerator=SCALE,plot_ownership=[p/100 for p in PLOT_OWNERSHIP],
        full_ownership_recovery_pv_shares=[REFERENCE_SHARE,.05,.1],
        diagnostic_ownership=[p/100 for p in MFG_OWNERSHIP],
        max_mfg_price_residual=max(c['certificate']['signal_residual'] for c in certs if c['method']=='mfg'),
        max_mfg_gap=max(c['certificate']['fresh_hjb_gap'] for c in certs if c['method']=='mfg'),
        max_vpp_gap=max(c['certificate']['fresh_hjb_gap'] for c in certs if c['method']=='vpp'),
        max_bess_gap=max(c['certificate']['linear_oracle_gap'] for c in certs if c['method']=='bess'),
        max_balance_error=max(c['balance_error'] for c in physical),max_cost_error=max(c['cost_error'] for c in physical),
        refreshed_benchmark_count=len(reuse),reference_lp_comparisons=len(lpchecks))
    validation.update(feasible_dispatch_records=len(rows)-len(infeasible),certified_infeasible_records=len(infeasible))
    validation.update(bmp_qp_checks=len(bmpchecks),
        max_bmp_qp_gap=max(abs(qp['unscaled_primal_dual_gap']) for qp in bmpchecks))
    previous_root=previous_study or ROOT/'results/simulations/paper_q2_10pct_20261110'
    previous=json.loads((previous_root/'summary.json').read_text())
    old={(r['pv_share'],r['battery_ownership'],r['method']):r for r in previous}
    changes=[]
    for r in rows:
        key=(r['pv_share'],r['battery_ownership'],r['method'])
        before=old.get(key,{})
        assert before or key in ((.075,50,'tou'),(.075,100,'tou'))
        record={k:r[k] for k in ['pv_share','battery_ownership','method','operator_feasible','excluded_from_published_comparisons']}
        for metric in ['common_cost','recovery_percent','maximum_absolute_ramp','minimum_load']:
            record['previous_'+metric]=before.get(metric);record['current_'+metric]=r[metric]
            record['change_'+metric]=(r[metric]-before[metric] if r[metric] is not None and before.get(metric) is not None else None)
        changes.append(record)
    savecsv(STUDY/'comparison_to_previous_paper.csv',changes)
    assert len(touchecks)==18
    (STUDY/'tou_billmatched_checks.json').write_text(json.dumps(touchecks,indent=2))
    validation.update(tou_tariff_shift=TOU_SHIFT,tou_tariff_cases=len(touchecks),
        tou_tariff_fixed_across_cases=True)
    (STUDY/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2),flush=True)


if __name__=='__main__':main()
