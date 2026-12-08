"""Check the ten-type trajectories, reconstruct dispatch and collect plot coordinates."""
import json

from ten_type_paper import (
    ATTACHMENT, BARRIER, CHI, COMMON_EXCHANGE, CORE, DISPATCH_ENTROPY, EDGES, EXCHANGE_MODEL, OLD, P0, PV_SHARES, RATES, STUDY,
    attachment_path, average, cemig, check_exchange, core_path, np, read_summary, reference_power,
    savecsv, score, tariff, terms,
)


def load(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def check_dispatch(op, ref, folder, q, cost):
    if not (folder/"solution.npz").exists():
        return
    with np.load(folder/"solution.npz") as result:
        assert max(abs(result["q"]-q)) < 1e-9
        resources=np.vstack([result["hydro"],result["thermal"]])
        supply=result["hydro"]+op.fixed+result["wind"]+result["solar"]+op.incidence@result["flow"]
        for index in range(4):
            supply[index]+=result["thermal"][op.plant_regions==index].sum(axis=0)
        load_path=op.household_load(q,ref)
        assert np.max(abs(supply-load_path)) < 1e-8
        assert np.min(resources-op.lower)>-1e-8 and np.max(resources-op.caps)<1e-8
        for name in ("solar","wind"):
            assert np.min(result[name])>-1e-8 and np.max(result[name]-getattr(op,name))<1e-8
        hourly=resources@op.hour_average.T
        caps=op.caps@op.hour_average.T
        changes=np.diff(np.c_[op.initial,hourly],axis=1)
        preceding=np.c_[np.maximum(op.initial,caps[:,0]),caps[:,:-1]]
        assert np.max(changes-op.up[:,None])<1e-8
        assert np.max(-changes-np.maximum(op.down[:,None],preceding-caps))<1e-8
        assert np.max(abs(result["flow"])-op.flow_caps[:,None])<1e-8
        assert np.min(result["reservoir"])>-1e-8
        hydro=result["hydro"]
        assert np.max(abs(result["reservoir"]-(op.S0[:,None]-op.dt*np.cumsum(hydro,axis=1))))<1e-8
        reserve=np.minimum(op.caps-resources,op.up[:,None]*op.cfg["reserve_response_hours"])
        assert min(reserve.sum(axis=0)-op.rho*load_path.sum(axis=0))>0
        energy=hydro.sum(axis=1)*op.dt
        thermal=np.sum(result["thermal"]*np.array(op.data["thermal_cost_brl_mwh"])[:,None])*op.dt
        flex=np.sum(.5*op.kappa*hydro**2/op.hcap)*op.dt
        water=np.sum(op.a*energy+.5*op.beta/op.Smax*energy**2)
        assert abs((thermal+flex+water)/(1000*op.cfg["households"]/1e6)-cost)<1e-8


def check_case(op, ref, folder, method, active, fixed_tariff=None, *, entropy=None):
    raw=read_summary(folder/method/"summary.csv")
    if entropy is not None:
        regularization=(json.loads((folder/method/"certificate.json").read_text()) if method=="bess" else raw)
        assert float(regularization["entropy"])==entropy and float(regularization["barrier"])==BARRIER, (folder, method)
    trajectory=load(folder/method/"trajectory.csv")
    base=load(folder/"baseline/trajectory.csv")["Q"]
    power=trajectory["power"]
    assert len(trajectory)==1000 and max(abs(trajectory["hour"]-np.arange(1000)*.024))<1e-11
    assert max(abs(trajectory["Q"]-base-power))<1e-9
    assert max(abs(trajectory["B_end"]-trajectory["B_start"]-.024*power))<1e-9
    assert abs(trajectory["B_start"][0])<1e-10
    assert max(abs(trajectory["B_end"][:-1]-trajectory["B_start"][1:]))<1e-9
    assert min(trajectory["B_start"])>-1e-10 and max(trajectory["B_end"])<float(raw["capacity_kwh"])+1e-8
    assert max(abs(power))<=float(raw["power_kw"])+1e-8
    assert min(trajectory["absolute_power"]-abs(power))>-1e-8
    q=average(trajectory["Q"],trajectory["hour"])
    shared=average(base,trajectory["hour"])
    feasible=np.isfinite(float(raw["common_cost"]))
    gap=None
    residual=None
    if active and method=="mfg":
        certificate=json.loads((folder/method/"summary.json").read_text())
        gap,residual=certificate["fresh_hjb_gap"],certificate["signal_residual"]
        assert certificate["converged"] and gap<1e-8 and residual<1e-6
    if method=="vpp":
        certificate=json.loads((folder/method/"summary.json").read_text())
        gap=certificate["fresh_hjb_gap"]
        assert certificate["converged"] and gap<1e-6
        assert json.loads((folder/method/"bill_derivative_check.json").read_text())["passed"]
    if method=="bess":
        certificate=json.loads((folder/method/"certificate.json").read_text())
        gap=certificate["linear_oracle_gap"]
        assert certificate["passed"] and gap<1e-8
    if method=="tou" and active and fixed_tariff is not None:
        projected=cemig.paper.core.average_saved(fixed_tariff,EDGES[:-1],np.arange(1001)*.024)
        assert max(abs(trajectory["signal"]-projected))<1e-12
    if feasible:
        assert float(raw["balance_error"])<1e-8 and float(raw["operator_stationarity"])<1e-8
        assert float(raw["reserve_margin_gw"])>0
        physical=float(raw["physical_cost"])
        wear=.003*.024*trajectory["absolute_power"].sum()
        assert abs(float(raw["common_cost"])-physical-wear)<1e-8
        if (folder/method/"solution.npz").exists():
            check_dispatch(op,ref,folder/method,q,physical)
        elif method=="tou" and active:
            from australia_adoption import physical_problem
            assert physical_problem(op,op.household_load(q,ref))[0]["feasible"]
    else:
        from australia_adoption import physical_problem
        assert method=="tou" and not physical_problem(op, op.household_load(q,ref))[0]["feasible"]
        physical=None
        wear=float(raw["throughput_cost"])
    row=dict(method=method, operator_feasible=bool(feasible), fresh_hjb_gap=gap,
             signal_residual=residual, physical_cost=physical, throughput_cost=wear,
             common_cost=physical+wear if feasible else None, **terms(q,shared))
    return row,q


def check_regional_lp(op,ref,folder,pct,row,q):
    lp=op.solve(op.household_load(q,ref))
    op.check(lp)
    lp_cost=lp["objective"]/(op.cfg["households"]/1e6)
    exact=cemig.retail_price(lp["price"]*2.9606004068267104/1000)
    price=load(folder/row["method"]/"dispatch.csv")["price"]
    return dict(penetration=pct,method=row["method"],price_mae=float(np.mean(abs(price-exact))),
                lp_cost=lp_cost,smooth_physical_cost=row["physical_cost"],
                signed_cost_difference_pct=float(100*(row["physical_cost"]/lp_cost-1)))


def run():
    op=cemig.paper.core.Operator(n=288,blocks=800,regional=True,ramp_mode="hourly_average")
    ref=np.loadtxt(cemig.paper.OUT/"pvowner10pct/households_production/baseline.csv",delimiter=",")
    fixed_tariff=tariff()
    rows=[]
    curves=[]
    lp_checks=[]
    for share,pct in CORE:
        folder=core_path(share,pct)
        methods=cemig.case_methods(share,pct)
        gamma = None
        if COMMON_EXCHANGE:
            household=folder/"households_production"
            gamma=check_exchange(household,cemig.exchange_scale(share,pct),reference_power())
            if "vpp" in methods:
                vpp=folder/"vpp_households"
                if not vpp.exists():
                    vpp=household
                check_exchange(vpp,cemig.exchange_scale(share,pct),reference_power())
                for name in ("population.csv","initial_distributions.csv","household_config.csv","exchange_weights.csv"):
                    assert (household/name).read_bytes()==(vpp/name).read_bytes(),(folder,name)
        for method in methods:
            row,q=check_case(op,ref,folder,method,active=True,fixed_tariff=fixed_tariff,entropy=DISPATCH_ENTROPY)
            row.update(pv_share=share,battery_ownership=pct,
                       household_gamma=gamma if method in ("mfg","vpp","tou") else None)
            rows.append(row)
            if share==P0 and method!="baseline":
                curves.append(row)
            if share==P0 and pct in (10,25,50,75,100) and method!="bmp" and row["operator_feasible"]:
                lp_checks.append(check_regional_lp(op,ref,folder,pct,row,q))
        print("VALIDATED CORE",100*share,pct,flush=True)
    savecsv(STUDY/"summary.csv",rows)
    savecsv(STUDY/"same_demand_lp.csv",lp_checks)
    (STUDY/"summary.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    dense=STUDY/"cost_recovery_5pct"
    dense.mkdir(exist_ok=True)
    assert len(curves)==100
    (dense/"curve_summary.json").write_text(json.dumps(curves,indent=2,allow_nan=False))
    (dense/"validation.json").write_text(json.dumps(dict(passed=True,curve_points=len(curves)),indent=2))

    baseline=next(row for row in rows if row["method"]=="baseline" and row["pv_share"]==P0)
    attachment_rows=validate_attachments(op,ref,fixed_tariff,baseline)
    result=dict(passed=True,exchange_model=EXCHANGE_MODEL,entropy=DISPATCH_ENTROPY,barrier=BARRIER,
        core_cases=len(CORE),core_records=len(rows),
        attachment_records=len(attachment_rows),
        core_dispatch_feasible=sum(row["operator_feasible"] for row in rows),
        attachment_dispatch_feasible=sum(row["operator_feasible"] for row in attachment_rows),
        max_mfg_residual=max(row["signal_residual"] for row in rows+attachment_rows if row["signal_residual"] is not None),
        max_mfg_gap=max(row["fresh_hjb_gap"] for row in rows+attachment_rows if row["method"]=="mfg" and row["fresh_hjb_gap"] is not None),
        max_vpp_gap=max(row["fresh_hjb_gap"] for row in rows if row["method"]=="vpp"),
        max_bess_gap=max(row["fresh_hjb_gap"] for row in rows if row["method"]=="bess"),
        max_lp_cost_difference_pct=max(abs(row["signed_cost_difference_pct"]) for row in lp_checks),
        max_lp_price_mae=max(row["price_mae"] for row in lp_checks),
        same_demand_lp_cases=len(lp_checks))
    for root in (STUDY,ATTACHMENT):
        (root/"validation.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


def validate_attachments(op,ref,fixed_tariff,baseline):
    attachment_rows=[]
    policy_costs=[]
    for rate in RATES:
        for method in ("mfg","tou"):
            policy_costs.append(dict(method=method,pv_share=P0,new_pv_battery_percent=rate,
                physical_cost=baseline["physical_cost"],throughput_cost=0.,common_cost=baseline["common_cost"]))
    for share in PV_SHARES[1:]:
        group=attachment_path(share,0).parent
        thresholds=json.loads((group/"thresholds.json").read_text())
        rates=set(RATES)
        for bracket in thresholds["mfg_crossings"]:
            rates.update((bracket["passing_percent"],bracket["failing_percent"]))
        tou_paths={}
        for rate in sorted(rates):
            case=attachment_path(share,rate)
            gamma=check_exchange(case/"households_production",CHI,reference_power()) if COMMON_EXCHANGE else None
            for method in ("mfg","tou"):
                row,q=check_case(op,ref,case,method,active=bool(rate),fixed_tariff=fixed_tariff,entropy=DISPATCH_ENTROPY)
                row.update(pv_share=share,attachment_percent=rate,household_gamma=gamma if rate else None,**score(q))
                attachment_rows.append(row)
                if method=="tou":
                    tou_paths[rate]=q
                if rate in RATES:
                    policy_costs.append(dict(method=method,pv_share=share,new_pv_battery_percent=rate,
                        **{key:row[key] for key in ("physical_cost","throughput_cost","common_cost")}))
        mfg={r["attachment_percent"]:r["score"] for r in attachment_rows if r["pv_share"]==share and r["method"]=="mfg"}
        for bracket in thresholds["mfg_crossings"]:
            lo,hi=bracket["failing_percent"],bracket["passing_percent"]
            assert mfg[lo]>thresholds["reference_score"]>=mfg[hi]
            assert 0<hi-lo<=.5
        q0=tou_paths[0]
        delta=tou_paths[100]-q0
        assert all(max(abs(q-q0-delta*rate/100))<1e-10 for rate,q in tou_paths.items())
        base=np.r_[(q0-q0.mean())/np.sqrt(12),np.sqrt(24)*np.diff(q0)]
        slope=np.r_[(delta-delta.mean())/np.sqrt(12),np.sqrt(24)*np.diff(delta)]
        optimum=np.clip(-(base@slope)/(slope@slope),0,1)
        minimum=score(q0+optimum*delta)["score"]
        assert abs(optimum*100-thresholds["optimal_attachment_percent"])<1e-8
        assert abs(100*minimum/thresholds["reference_score"]-thresholds["minimum_pct_reference"])<1e-8
        assert bool(thresholds["tou_passing_intervals_percent"])==(minimum<=thresholds["reference_score"])
        print("VALIDATED ATTACHMENT",100*share,flush=True)
    savecsv(ATTACHMENT/"summary.csv",attachment_rows)
    (ATTACHMENT/"summary.json").write_text(json.dumps(attachment_rows,indent=2,allow_nan=False))
    analysis=ATTACHMENT/"analysis"
    analysis.mkdir(exist_ok=True)
    savecsv(analysis/"policy_operating_costs.csv",policy_costs)
    return attachment_rows


if __name__=="__main__":
    run()
