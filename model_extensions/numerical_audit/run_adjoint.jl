using DelimitedFiles,Statistics,LinearAlgebra,Test
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include("adjoint_forward.jl")
const M=MFGEnergyFlexibility

function main()
    root=M.project_root();out=joinpath(root,"results","checks","numerical_audit_20261006","adjoint")
    mkpath(out);op=OperatorDispatch();cal=load_calibration()
    specs=make_fractional_battery_type_specs(2.;battery_owner_fraction=.25,Ntotal=1200)
    beta=.16/sum(s.share for s in specs if s.has_battery)
    L=sum(s.share/(beta/s.Pmax^2+M.household_exchange_weight(s,beta)) for s in specs if s.has_battery)
    old=joinpath(root,"results","simulations","operator_regularized_final","pvowner25pct_alpha2p0")
    response=p->adjoint_response(cal,specs,p,op;beta)
    rows=NamedTuple[]
    for name in ("mfg","vpp")
        start=M.numeric_column_from_csv(joinpath(old,name,"trajectory.csv"),"signal_brl_kwh")
        checkpoint=(h,p,r,d)->begin
            @assert r.bellman_error<1e-9 "Forward/Bellman duality failed"
            @assert r.mass_error<1e-10 && r.soc_error<1e-10
            write_namedtuple_csv(joinpath(out,name*"_history.csv"),h)
            writedlm(joinpath(out,name*"_signal.csv"),p[end],',')
        end
        result=M.run_operator_price_iteration(response,op,start;N_iter=100,theta=.5,tol=1e-7,
            proximal_step=.8/L,coordinated=name=="vpp",label="adjoint "*name,checkpoint)
        r=result.response;d=result.operator
        write_timeseries_csv(joinpath(out,name*"_trajectory.csv"),(
            hour=op.edges[1:end-1],Q=r.operator_Q,signal=result.price,market=d.market_price,
            B=r.Bbar[1:end-1],power=r.Pbar[1:end-1],local_rate=r.local_rate[1:end-1]))
        row=(case=name,converged=result.converged,iterations=result.m_stop,
            residual=result.history[end].unrelaxed_price_residual_brl_kwh,
            potential=r.local_cost+d.regularized_cost,bill_objective=r.local_cost+d.bill,
            bellman_error=r.bellman_error,mass_error=r.mass_error,soc_error=r.soc_error)
        push!(rows,row);write_namedtuple_csv(joinpath(out,"summary.csv"),rows)
        println(row);flush(stdout)
        # Fresh HJB at the true derivative tests the discrete optimality gap.
        target=name=="vpp" ? d.coordinator_signal : d.market_price
        oracle=response(target)
        gap=r.local_cost-oracle.local_cost+sum(diff(op.edges).*target.*(r.operator_Q-oracle.operator_Q))
        write_namedtuple_csv(joinpath(out,name*"_optimality_gap.csv"),[(gap=gap,oracle_bellman_error=oracle.bellman_error)])
        probes=NamedTuple[]
        for mode in 1:3,sign in (-1,1)
            perturb=sign*0.01 .* sin.(mode*2pi .* op.edges[1:end-1]./24)
            h=response(result.price+perturb);z=operator_evaluate(op,h.operator_Q,result.price+perturb;mode=:dispatch)
            push!(probes,(mode=mode,sign=sign,bill_change=h.local_cost+z.bill-row.bill_objective,
                potential_change=h.local_cost+z.regularized_cost-row.potential,
                frozen_signal_gap=h.local_cost-r.local_cost+sum(diff(op.edges).*target.*(h.operator_Q-r.operator_Q))))
            write_namedtuple_csv(joinpath(out,name*"_probes.csv"),probes)
        end
        GC.gc()
    end
end
main()
