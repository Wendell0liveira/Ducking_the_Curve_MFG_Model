"""Independent numerical, accounting, marginal-price and response checks."""
import hashlib
import json
import numpy as np
from dispatch import GridOperator, ROOT
import sys
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from archived_inputs import source_digest


def main():
    summary=json.loads((ROOT/'output/summary.json').read_text())
    for path,digest in summary['artifacts_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest, path
    cfg=GridOperator().cfg
    raw=ROOT.parent/'brazil_operator_calibration/data/raw'
    for source in cfg['source_manifest']:
        assert source_digest(raw/source['file'])==source['sha256']
    assert set(cfg['training_dates']).isdisjoint(cfg['holdout_dates'])
    assert max(cfg['training_dates'])<min(cfg['holdout_dates'])
    days=json.loads((ROOT/'data/days.json').read_text())
    ordered=sorted(days)
    for previous,day in zip(ordered[:-1],ordered[1:]):
        assert np.array_equal(days[day]['prior_day_thermal_schedule_mw'],days[previous]['thermal_observed_mw'])
    if cfg['schedule_penalty_at_search_boundary'] and cfg['thermal_schedule_penalty_candidate_brl_mwh']>0:
        assert cfg['thermal_schedule_penalty_brl_mwh']==0
    residuals=[];marginal_checks=0;support_checks=0
    for day in ['2024-09-05','2024-09-28']:
        op=GridOperator(day);r=op.solve();q=op.reference_load
        # Check output accounting independently of the assembled sparse rows.
        generation=r['hydro']+r['thermal'].sum(axis=0)+r['fixed']+r['wind']+r['solar']
        assert max(abs(generation-q))<1e-8
        assert min(r['reserve']-op.reserve_fraction*q)>-1e-8
        assert min(r['reservoir'])>=0
        assert max(abs(np.diff(np.r_[op.data['initial_storage_mwh']/1000,r['reservoir']])+r['hydro']))<1e-8
        resources=np.vstack([r['hydro'],r['thermal']])
        assert np.max(resources-op.group_caps)<1e-8
        assert np.min(resources-op.lower_groups)>-1e-8
        delta=np.diff(np.column_stack([op.initial,resources]),axis=1)
        previous_cap=np.column_stack([np.maximum(op.initial,op.group_caps[:,0]),op.group_caps[:,:-1]])
        down=np.maximum(op.down[:,None],previous_cap-op.group_caps)
        assert np.max(delta-op.up[:,None])<1e-8
        assert np.max(-delta-down)<1e-8
        # LP prices can be set-valued at kinks: use one-sided brackets.
        eps=1e-4
        for t in range(24):
            direction=np.eye(24)[t]*eps
            up=op.solve(q+direction);dn=op.solve(q-direction)
            right=(up['objective_million_brl']-r['objective_million_brl'])*1000/eps
            left=(r['objective_million_brl']-dn['objective_million_brl'])*1000/eps
            residual=max(0,left-r['price'][t],r['price'][t]-right)
            assert residual<.03,(day,t,left,r['price'][t],right)
            residuals.append(residual);marginal_checks+=1
        rng=np.random.default_rng(720)
        for _ in range(8):
            q2=q+rng.normal(0,.1,24);r2=op.solve(q2)
            lower=r['objective_million_brl']+r['price']@(q2-q)/1000
            assert r2['objective_million_brl']>=lower-1e-7
            assert (r2['price']-r['price'])@(q2-q)>=-1e-5
            support_checks+=1
    op=GridOperator();r=op.solve()
    assert GridOperator(water_multiplier=.8).solve()['hydro'].sum()>=r['hydro'].sum()-1e-7
    assert GridOperator(water_multiplier=1.2).solve()['hydro'].sum()<=r['hydro'].sum()+1e-7
    assert GridOperator(ramps=False).solve()['objective_million_brl']<=r['objective_million_brl']+1e-8
    assert GridOperator(minima=False).solve()['objective_million_brl']<=r['objective_million_brl']+1e-8
    try:op.solve(op.reference_load+1000)
    except ValueError:pass
    else:raise AssertionError('Infeasible demand must fail explicitly')
    baseline=np.linspace(.1,.4,24)
    same=op.solve_household_exchange(baseline,baseline)
    assert np.max(abs(same['load']-op.reference_load))<1e-12
    delta=np.zeros(24);delta[12]=.01
    shifted=op.solve_household_exchange(baseline+delta,baseline)
    assert abs(shifted['load'][12]-same['load'][12]-.01*cfg['households']/1e6)<1e-12
    # A high-load case prices reserves and exercises the reserve RHS derivative.
    stress=GridOperator(ramps=False,minima=False,reserve_fraction=.005)
    q=(stress.group_caps.sum(axis=0)+stress.fixed+stress.wind+stress.solar)/(1.005)-.01
    rs=stress.solve(q)
    assert rs['reserve_priced_hours']>0
    eps=1e-4
    for t in range(24):
        change=np.eye(24)[t]*eps
        right=(stress.solve(q+change)['objective_million_brl']-rs['objective_million_brl'])*1000/eps
        left=(rs['objective_million_brl']-stress.solve(q-change)['objective_million_brl'])*1000/eps
        assert left-.03<=rs['price'][t]<=right+.03
        marginal_checks+=1
    report=dict(passed=True,marginal_price_checks=marginal_checks,
        convex_support_and_monotonicity_checks=support_checks,
        maximum_marginal_bracket_violation_brl_mwh=max(residuals),
        priced_reserve_stress_hours=rs['reserve_priced_hours'],
        checks='Raw/source hashes; chronological split; balances; capacity/minimum/ramp/reserve/energy bounds; one-sided prices including reserve RHS; convex value support; water sensitivity; relaxation ordering; infeasible-load rejection; household units and baseline identity')
    (ROOT/'output/verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
