# Re-evaluate every saved physical trajectory with the one frozen operator,
# independently recheck VPP stationarity, and assemble the six-case sweep.
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))
function finish_candidate()
    out=abspath(ARGS[1]);op=OperatorDispatch(data_dir=joinpath(out,"inputs"));cal=load_calibration()
    initial=readdlm(joinpath(out,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
    checks=NamedTuple[]
    for pct in (length(ARGS)>1 ? parse.(Int,split(ARGS[2],',')) : [10,25,50,75,100])
        folder=joinpath(out,"pvowner$(pct)pct");specs=specs_for(pct/100,initial)
        E,P=total_battery_capacity_per_household(specs);chi=.16/sum(s.share for s in specs if s.has_battery)
        rows=NamedTuple[]
        for name in ["baseline","tou","mfg","vpp","bess","bmp"]
            cached=folder
            if !isfile(joinpath(folder,name,"summary.csv")) && name in ["baseline","tou","bmp"]
                cached=joinpath(@__DIR__,"..","..","results","simulations","operator_penetration_beta0_20261014","pvowner$(pct)pct")
            end
            r,signal,old=cached_case(cached,name,op)
            d=operator_evaluate(op,r.operator_Q,all(isfinite,signal) ? signal : zeros(length(signal));mode=:dispatch)
            residual=name in ["mfg","bess"] ? maximum(abs.(signal-d.market_price)) : NaN
            name in ["mfg","bess"] && @assert residual<1e-6
            gap=old.first_order_gap
            if name=="vpp"
                if "assemble-only" in ARGS
                    recorded=M.numeric_column_from_csv(joinpath(folder,"vpp_final_check.csv"),"gap")
                    @assert length(recorded)==1 && abs(recorded[1]-gap)<1e-12 && -1e-9<=gap<=1e-8
                    signal=d.coordinator_signal
                else
                oracle=adjoint_response(cal,specs,d.coordinator_signal,op;beta=0.,exchange_scale=chi)
                gap=r.local_cost-oracle.local_cost+dot(diff(op.edges).*d.coordinator_signal,r.operator_Q-oracle.operator_Q)
                upper=gap+2*oracle.bellman_aggregate_error
                @assert -1e-9<=gap && upper<=1e-8
                @assert oracle.bellman_aggregate_error<1e-9 && oracle.bellman_relative_error<1e-12
                probes=NamedTuple[];objective=r.local_cost+d.bill
                for sign in [-1,1]
                    ps=d.coordinator_signal+sign*.01 .* sin.(2pi .* op.edges[1:end-1]./24)
                    trial=adjoint_response(cal,specs,ps,op;beta=0.,exchange_scale=chi)
                    td=operator_evaluate(op,trial.operator_Q,ps;mode=:dispatch)
                    push!(probes,(sign=sign,objective_change=trial.local_cost+td.bill-objective))
                end
                @assert minimum(p.objective_change for p in probes)>=-1e-7
                write_namedtuple_csv(joinpath(folder,"vpp_probes.csv"),probes)
                push!(checks,(penetration=pct,gap=gap,gap_upper=upper,bellman_weighted_error=oracle.bellman_aggregate_error,
                    minimum_probe_change=minimum(p.objective_change for p in probes),objective=objective))
                write_namedtuple_csv(joinpath(folder,"vpp_final_check.csv"),[checks[end]])
                signal=d.coordinator_signal
                end
            end
            row=save_case(folder,name,r,op;E=name=="baseline" ? 0. : E,P=name=="baseline" ? 0. : P,
                beta=name in ["tou","mfg","vpp"] ? 0. : NaN,exchange_scale=name in ["tou","mfg","vpp"] ? chi : NaN,
                signal,gap,residual)
            push!(rows,row)
        end
        write_namedtuple_csv(joinpath(folder,"comparison.csv"),rows)
        write_namedtuple_csv(joinpath(folder,"complete.csv"),[(penetration=pct/100,all_converged=true,E=E,P=P,beta=0.,exchange_scale=chi)])
        isempty(checks) || write_namedtuple_csv(joinpath(out,"vpp_final_checks.csv"),checks)
        println("INDEPENDENT FINAL CHECK PASSED $pct");flush(stdout)
    end
end
finish_candidate()
