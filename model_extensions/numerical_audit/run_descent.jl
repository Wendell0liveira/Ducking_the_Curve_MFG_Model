# Objective-based fully corrective HJB policy-column method. The feasible
# class is the Bellman Markov-chain model with mixtures of complete policies.
using DelimitedFiles,Statistics,LinearAlgebra
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include("adjoint_forward.jl")
const M=MFGEnergyFlexibility

function main()
    mode=isempty(ARGS) ? "vpp" : ARGS[1]
    root=M.project_root();out=joinpath(root,"results","checks","numerical_audit_20261006","descent_"*mode)
    mkpath(out);op=OperatorDispatch();cal=load_calibration()
    specs=make_fractional_battery_type_specs(2.;battery_owner_fraction=.25,Ntotal=1200)
    beta=.16/sum(s.share for s in specs if s.has_battery)
    old=joinpath(root,"results","simulations","operator_regularized_final","pvowner25pct_alpha2p0")
    start=M.numeric_column_from_csv(joinpath(old,mode,"trajectory.csv"),"signal_brl_kwh")
    response=p->adjoint_response(cal,specs,p,op;beta)
    r=response(start);Q=reshape(r.operator_Q,:,1);B=reshape(r.Bbar,:,1);P=reshape(r.Pbar,:,1)
    F=[r.local_cost];weights=[1.];signals=reshape(start,:,1);history=NamedTuple[]
    for iteration in 1:60
        q=Q*weights;cost=dot(F,weights)
        d=operator_evaluate(op,q,zeros(length(q));mode=:dispatch)
        signal=mode=="vpp" ? d.coordinator_signal : d.market_price
        objective=cost+(mode=="vpp" ? d.bill : d.regularized_cost)
        isempty(history) || @assert objective<=history[end].objective+2e-11 "Objective descent failed"
        oracle=response(signal)
        gap=cost-oracle.local_cost+sum(diff(op.edges).*signal.*(q-oracle.operator_Q))
        row=(iteration=iteration,objective=objective,linearized_policy_gap=gap,
            bellman_error=oracle.bellman_error,mass_error=oracle.mass_error,soc_error=oracle.soc_error,
            active_policies=count(>(1e-8),weights),converged=gap<=1e-8 && gap>=-1e-9)
        @assert oracle.bellman_error<1e-9
        push!(history,row);println(row);flush(stdout)
        write_namedtuple_csv(joinpath(out,"history.csv"),history)
        writedlm(joinpath(out,"policy_signals.csv"),signals,',')
        writedlm(joinpath(out,"policy_weights.csv"),weights,',')
        write_timeseries_csv(joinpath(out,"trajectory.csv"),(hour=op.edges[1:end-1],Q=q,signal,
            market=d.market_price,B=(B*weights)[1:end-1],power=(P*weights)[1:end-1]))
        row.converged && break
        Q=hcat(Q,oracle.operator_Q);B=hcat(B,oracle.Bbar);P=hcat(P,oracle.Pbar)
        push!(F,oracle.local_cost);push!(weights,0.);signals=hcat(signals,signal)
        writedlm(joinpath(out,"columns_q.csv"),Q,',');writedlm(joinpath(out,"columns_local.csv"),F,',')
        writedlm(joinpath(out,"weights_initial.csv"),weights,',')
        bridge=joinpath(@__DIR__,"correct_policy_weights.py")
        run(`$(op.python) $bridge $out --mode $mode`)
        weights=vec(readdlm(joinpath(out,"weights.csv"),',',Float64))
        GC.gc()
    end
end
main()
