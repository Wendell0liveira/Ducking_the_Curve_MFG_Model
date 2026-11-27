# Reproducible audit of the existing particle/HJB feedback iteration.
# Does not change operator parameters, paper files, or previous results.
using DelimitedFiles, Statistics, LinearAlgebra, SHA
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
const M=MFGEnergyFlexibility

function main()
    root=M.project_root()
    out=joinpath(root,"results","checks","numerical_audit_20261006")
    mkpath(out)
    old=joinpath(root,"results","simulations","operator_regularized_final","pvowner25pct_alpha2p0")
    op=OperatorDispatch();cal=load_calibration()
    specs=make_fractional_battery_type_specs(2.;battery_owner_fraction=.25,Ntotal=1200)
    beta=.16/sum(s.share for s in specs if s.has_battery)
    L=sum(s.share/(beta/s.Pmax^2+M.household_exchange_weight(s,beta)) for s in specs if s.has_battery)
    initial=M.numeric_column_from_csv(joinpath(old,"baseline","dispatch.csv"),"price_brl_kwh")
    mfgstart=M.numeric_column_from_csv(joinpath(old,"mfg","trajectory.csv"),"signal_brl_kwh")
    refs=Dict(name=>M.numeric_column_from_csv(joinpath(old,name,"trajectory.csv"),"signal_brl_kwh") for name in ("mfg","vpp"))
    response=p->redirect_stdout(devnull) do
        M.household_operator_response(cal,specs,p,op;battery_control_weight=beta)
    end
    rows=NamedTuple[]
    for name in ("mfg","vpp"),theta in (.25,.5,1.)
        label=name*"_theta"*replace(string(theta),'.'=>'p')
        checkpoint=(h,p,r,d)->write_namedtuple_csv(joinpath(out,label*"_history.csv"),h)
        elapsed=@elapsed result=M.run_operator_price_iteration(response,op,name=="mfg" ? initial : mfgstart;
            N_iter=80,theta,tol=1e-6,proximal_step=.8/L,coordinated=name=="vpp",label,checkpoint)
        d=result.operator;r=result.response
        row=(case=name,theta=theta,converged=result.converged,iterations=result.m_stop,
            residual=result.history[end].unrelaxed_price_residual_brl_kwh,
            potential=r.local_cost+d.regularized_cost,bill_objective=r.local_cost+d.bill,
            signal_difference_from_published=maximum(abs.(result.price-refs[name])),
            seconds=elapsed,peak_soc=maximum(r.Bbar))
        push!(rows,row);println(row);flush(stdout)
        write_namedtuple_csv(joinpath(out,"relaxation_summary.csv"),rows)
        writedlm(joinpath(out,label*"_signal.csv"),result.price,',')
        write_timeseries_csv(joinpath(out,label*"_trajectory.csv"),(
            hour=op.edges[1:end-1],Q=r.operator_Q,signal=result.price,market=d.market_price,
            B=r.Bbar[1:end-1],power=r.Pbar[1:end-1],local_rate=r.local_rate[1:end-1]))
        GC.gc()
    end
end
main()
