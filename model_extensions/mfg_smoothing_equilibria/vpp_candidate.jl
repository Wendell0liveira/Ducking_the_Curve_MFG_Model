# Reuse the paper's VPP solver while central benchmarks are checked separately.
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))
function main_vpp_candidate()
    out=abspath(ARGS[1]);op=OperatorDispatch(data_dir=joinpath(out,"inputs"));cal=load_calibration()
    initial=readdlm(joinpath(out,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
    oldroot=joinpath(@__DIR__,"..","..","results","simulations","operator_penetration_beta0_20261014")
    for pct in parse.(Int,split(ARGS[2],','))
        folder=joinpath(out,"pvowner$(pct)pct");old=joinpath(oldroot,"pvowner$(pct)pct")
        specs=specs_for(pct/100,initial);E,P=total_battery_capacity_per_household(specs)
        beta=0.;exchange_scale=.16/sum(s.share for s in specs if s.has_battery)
        write_namedtuple_csv(joinpath(folder,"household_coefficients.csv"),[
            (type=s.name,share=s.share,power_kw=s.Pmax,beta=0.,gamma=M.household_exchange_weight(s,exchange_scale),exchange_scale=exchange_scale) for s in specs])
        baseline,bs,_=cached_case(old,"baseline",op)
        save_case(folder,"baseline",baseline,op;E=0.,P=0.,signal=bs)
        write_timeseries_csv(joinpath(folder,"baseline.csv"),(hour=op.edges[1:end-1],Q=baseline.operator_Q))
        tou,ts,_=cached_case(old,"tou",op);save_case(folder,"tou",tou,op;E,P,beta,exchange_scale,signal=ts)
        bmp,bps,_=cached_case(old,"bmp",op);save_case(folder,"bmp",bmp,op;E,P,signal=bps)
        mfg,ms,_=cached_case(folder,"mfg",op)
        response=p->adjoint_response(cal,specs,p,op;beta,exchange_scale)
        valid=isfile(joinpath(folder,"vpp","summary.csv")) && isfile(joinpath(folder,"vpp_probes.csv")) && minimum(M.numeric_column_from_csv(joinpath(folder,"vpp_probes.csv"),"objective_change"))>=-1e-7
        valid && continue
        r,signal,history=minimize_vpp(response,op,[(ms,mfg),(ts,tou)],folder;maxiter=160)
        history[end].converged || error("VPP failed at $pct")
        row=save_case(folder,"vpp",r,op;E,P,beta,exchange_scale,signal,gap=history[end].gap)
        probes=NamedTuple[]
        for sign in [-1,1]
            signal_probe=signal+sign*.01 .* sin.(2pi .* op.edges[1:end-1]./24)
            trial=response(signal_probe);d=operator_evaluate(op,trial.operator_Q,signal_probe;mode=:dispatch)
            push!(probes,(sign=sign,objective_change=trial.local_cost+d.bill-row.collective_bill_objective))
        end
        write_namedtuple_csv(joinpath(folder,"vpp_probes.csv"),probes)
        minimum(r.objective_change for r in probes)>=-1e-7 || error("Improving VPP probe at $pct")
        println("VPP CANDIDATE COMPLETE $pct");flush(stdout)
    end
end
main_vpp_candidate()
