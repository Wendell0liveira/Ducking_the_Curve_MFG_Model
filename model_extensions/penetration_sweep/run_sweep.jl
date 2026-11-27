using DelimitedFiles,Statistics,LinearAlgebra,Serialization
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include(joinpath(@__DIR__,"..","numerical_audit","adjoint_forward.jl"))
const M=MFGEnergyFlexibility

function specs_for(fraction,initial)
    s=M.pv_shares_for_target(M.PV_ADOPTION_SHARE)
    rows=[("no_solar",s.no,0.,0.,1)]
    for (k,name,share,K) in [(2,"small_pv",s.small,M.SMALL_PV_CAPACITY_KWP),
            (3,"medium_pv",s.medium,M.MEDIUM_PV_CAPACITY_KWP),(4,"large_pv",s.large,M.LARGE_PV_CAPACITY_KWP)]
        fraction>0 && push!(rows,(name*"_battery",share*fraction,K,2*K,k))
        fraction<1 && push!(rows,(name*"_no_battery",share*(1-fraction),K,0.,k))
    end
    return [merge(M.base_agent_type(name,name,share,K,E,.5*E,141,913),
        (D0_values=initial[:,1],D0_weights=initial[:,k+1])) for (name,share,K,E,k) in rows]
end

function central_forward(case,sol)
    n=length(case.tgrid)-1;dt=diff(case.tgrid);nb=length(sol.bgrid)
    mass=zeros(nb);mass[1]=1.;Q=zeros(n+1);B=zeros(n+1);P=zeros(n+1);local_rate=zeros(n+1);throughput=zeros(n+1)
    for t in 1:n
        next=zeros(nb)
        for i in 1:nb
            u=sol.policy[t,i];z=sol.P*u;m=mass[i];b=sol.bgrid[i]
            B[t]+=m*b;P[t]+=m*z;throughput[t]+=m*abs(z)
            local_rate[t]+=m*(sol.control_weight*u*u/2+sol.throughput_cost*abs(z))
            x=clamp((b+dt[t]*z)/sol.E*(nb-1),0.,nb-1.);j=clamp(floor(Int,x)+1,1,nb-1);w=x-(j-1)
            next[j]+=m*(1-w);next[j+1]+=m*w
        end
        Q[t]=case.A[t]+P[t];mass=next
    end
    B[end]=dot(mass,sol.bgrid);Q[end]=Q[end-1];P[end]=P[end-1];throughput[end]=throughput[end-1];local_rate[end]=local_rate[end-1]
    cost=dot(dt,case.r0[1:end-1].*Q[1:end-1]+local_rate[1:end-1])
    @assert abs(cost-sol.V[1,1])<1e-9
    return (operator_Q=Q[1:end-1],Qbar=Q,Bbar=B,Pbar=P,throughput,local_rate,
        local_cost=dot(dt,local_rate[1:end-1]),bellman_error=abs(cost-sol.V[1,1]),mass_error=abs(sum(mass)-1),
        soc_error=maximum(abs.(diff(B)-dt.*P[1:end-1])))
end

function save_case(folder,name,r,op;E,P,beta=NaN,exchange_scale=NaN,signal=zeros(length(op.edges)-1),converged=true,gap=NaN,residual=NaN)
    target=joinpath(folder,name);mkpath(target);dt=diff(op.edges)
    evaluation_signal=all(isfinite,signal) ? signal : zeros(length(signal))
    d=operator_evaluate(op,r.operator_Q,evaluation_signal;mode=:dispatch)
    @assert d.feasible
    error=maximum(abs.(diff(r.Bbar)-dt.*r.Pbar[1:end-1]));@assert error<1e-8
    @assert minimum(r.Bbar)>-1e-8 && maximum(r.Bbar)<E+1e-8 && maximum(abs,r.Pbar)<=P+1e-8
    wear=.003*dot(dt,r.throughput[1:end-1]);q=r.operator_Q
    thermal=dot(dt,d.fixed_thermal+vec(sum(d.thermal;dims=2)))
    hydro=dot(dt,d.hydro);renewable=dot(dt,d.wind+d.solar)
    write_timeseries_csv(joinpath(target,"trajectory.csv"),(hour=op.edges[1:end-1],Q=q,
        B_start=r.Bbar[1:end-1],B_end=r.Bbar[2:end],power=r.Pbar[1:end-1],
        absolute_power=r.throughput[1:end-1],market_price=d.market_price,signal,
        local_penalty=r.local_rate[1:end-1],hydro=d.hydro,thermal=d.fixed_thermal+vec(sum(d.thermal;dims=2)),
        wind=d.wind,solar=d.solar,curtailment=d.wind_available+d.solar_available-d.wind-d.solar))
    row=(method=name,converged=converged,first_order_gap=gap,signal_residual=residual,
        capacity_kwh=E,power_kw=P,household_beta=beta,household_exchange_scale=exchange_scale,physical_cost=d.dispatch_cost,
        thermal_cost=d.immediate_cost,water_cost=d.water_cost,throughput_cost=wear,
        common_cost=d.dispatch_cost+wear,throughput_kwh=wear/.003,
        local_penalty=r.local_cost,collective_bill_objective=r.local_cost+d.bill,
        potential=r.local_cost+d.regularized_cost,peak_soc=maximum(r.Bbar),terminal_soc=r.Bbar[end],
        soc_error=error,balance_error=d.balance_error,water_kkt=d.water_kkt,
        hydro_kwh=hydro,thermal_kwh=thermal,renewable_kwh=renewable,
        curtailment_kwh=dot(dt,d.wind_available+d.solar_available-d.wind-d.solar),
        bellman_error=r.bellman_error,mass_error=r.mass_error)
    write_namedtuple_csv(joinpath(target,"summary.csv"),[row]);return row
end

function cached_case(folder,name,op)
    target=joinpath(folder,name);lines=readlines(joinpath(target,"summary.csv"))
    keys=split(lines[1],',');vals=split(lines[2],',')
    row=NamedTuple{Tuple(Symbol.(keys))}(Tuple(k=="method" ? v : k=="converged" ? v=="true" : parse(Float64,v) for (k,v) in zip(keys,vals)))
    a=readdlm(joinpath(target,"trajectory.csv"),',',Float64;skipstart=1)
    r=(operator_Q=a[:,2],Qbar=vcat(a[:,2],a[end,2]),Bbar=vcat(a[1,3],a[:,4]),
        Pbar=vcat(a[:,5],a[end,5]),throughput=vcat(a[:,6],a[end,6]),local_rate=vcat(a[:,9],a[end,9]),
        local_cost=row.local_penalty,bellman_error=row.bellman_error,mass_error=row.mass_error,soc_error=row.soc_error)
    return r,a[:,8],row
end

function minimize_vpp(response,op,seeds,folder;maxiter=100,tolerance=1e-8)
    target=joinpath(folder,"vpp_solver");mkpath(target)
    responses=[s[2] for s in seeds];signals=hcat([s[1] for s in seeds]...)
    Q=hcat([r.operator_Q for r in responses]...);B=hcat([r.Bbar for r in responses]...)
    P=hcat([r.Pbar for r in responses]...);T=hcat([r.throughput for r in responses]...)
    R=hcat([r.local_rate for r in responses]...);F=[r.local_cost for r in responses]
    objectives=[F[j]+operator_evaluate(op,Q[:,j],signals[:,j];mode=:dispatch).bill for j in eachindex(F)]
    weights=zeros(length(F));weights[argmin(objectives)]=1.;history=NamedTuple[];last_r=nothing;last_signal=nothing
    function correct()
        writedlm(joinpath(target,"columns_q.csv"),Q,',');writedlm(joinpath(target,"columns_local.csv"),F,',')
        writedlm(joinpath(target,"weights_initial.csv"),weights,',')
        run(`$(op.python) $(joinpath(@__DIR__,"correct_weights.py")) $target $(op.data_dir)`)
        return vec(readdlm(joinpath(target,"weights.csv"),',',Float64))
    end
    weights=correct()
    for iteration in 1:maxiter
        q=Q*weights;lc=dot(F,weights);d=operator_evaluate(op,q,zeros(length(q));mode=:dispatch)
        signal=d.coordinator_signal;oracle=response(signal)
        gap=lc-oracle.local_cost+dot(diff(op.edges).*signal,q-oracle.operator_Q)
        objective=lc+d.bill
        isempty(history) || @assert objective<=history[end].objective+2e-10
        # At narrow smoothing the coordinator signal can carry a very large
        # common offset. Audit the portfolio Bellman error in the same units
        # as the portfolio gap, retaining the maximum owner error as a diagnostic.
        oracle_error=hasproperty(oracle,:bellman_aggregate_error) ? oracle.bellman_aggregate_error : oracle.bellman_error
        relative_error=hasproperty(oracle,:bellman_relative_error) ? oracle.bellman_relative_error : 0.
        gap_upper=gap+2*oracle_error
        row=(iteration=iteration,objective=objective,gap=gap,active_policies=count(>(1e-8),weights),
            bellman_error=oracle.bellman_error,bellman_aggregate_error=oracle_error,bellman_relative_error=relative_error,
            gap_upper=gap_upper,converged= -1e-9<=gap && gap_upper<=tolerance)
        @assert oracle_error<1e-9 && relative_error<1e-12
        push!(history,row);println("[VPP $(basename(folder))] $row");flush(stdout)
        write_namedtuple_csv(joinpath(target,"history.csv"),history)
        writedlm(joinpath(target,"policy_signals.csv"),signals,',');writedlm(joinpath(target,"policy_weights.csv"),weights,',')
        last_r=(operator_Q=q,Qbar=vcat(q,q[end]),Bbar=B*weights,Pbar=P*weights,
            throughput=T*weights,local_rate=R*weights,local_cost=lc,bellman_error=oracle.bellman_error,
            mass_error=oracle.mass_error,soc_error=maximum(abs.(diff(B*weights)-diff(op.edges).*(P*weights)[1:end-1])))
        last_signal=signal
        row.converged && break
        Q=hcat(Q,oracle.operator_Q);B=hcat(B,oracle.Bbar);P=hcat(P,oracle.Pbar);T=hcat(T,oracle.throughput)
        R=hcat(R,oracle.local_rate);push!(F,oracle.local_cost);signals=hcat(signals,signal);push!(weights,0.)
        weights=correct();GC.gc()
    end
    return last_r,last_signal,history
end

function main()
    out=abspath(ARGS[1]);fractions=length(ARGS)>1 ? parse.(Float64,split(ARGS[2],',')) : [.1,.25,.5,.75,1.]
    op=OperatorDispatch(data_dir=joinpath(out,"inputs"));cal=load_calibration();edges=op.edges;nt=length(edges)
    initial=readdlm(joinpath(out,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
    baseline=zeros(nt)
    for s in specs_for(0.,initial)
        sol=M.make_no_battery_solution(zeros(nt),s;tgrid=edges)
        baseline.+=s.share.*forward_bellman(cal,s,sol;beta=0.).Qbar
    end
    initial_dispatch=operator_evaluate(op,baseline[1:end-1],zeros(nt-1);mode=:dispatch)
    zero_response=(operator_Q=baseline[1:end-1],Qbar=baseline,Bbar=zeros(nt),Pbar=zeros(nt),throughput=zeros(nt),
        local_rate=zeros(nt),local_cost=0.,bellman_error=0.,mass_error=0.,soc_error=0.)
    for fraction in fractions
        folder=joinpath(out,"pvowner$(round(Int,100*fraction))pct");mkpath(folder)
        isfile(joinpath(folder,"complete.csv")) && (println("Skipping completed $folder");continue)
        specs=specs_for(fraction,initial);E,P=total_battery_capacity_per_household(specs)
        owner_share=sum(s.share for s in specs if s.has_battery);beta=0.;exchange_scale=.16/owner_share
        println("Starting penetration=$fraction E=$E P=$P beta=$beta exchange_scale=$exchange_scale");flush(stdout)
        write_namedtuple_csv(joinpath(folder,"household_coefficients.csv"),[
            (type=s.name,share=s.share,power_kw=s.Pmax,beta=0.,
             gamma=M.household_exchange_weight(s,exchange_scale),exchange_scale=exchange_scale) for s in specs])
        rows=NamedTuple[]
        push!(rows,save_case(folder,"baseline",zero_response,op;E=0.,P=0.,signal=initial_dispatch.market_price))
        write_timeseries_csv(joinpath(folder,"baseline.csv"),(hour=edges[1:end-1],Q=baseline[1:end-1]))
        response=p->adjoint_response(cal,specs,p,op;beta,exchange_scale)
        tariff_edges=[0.,5+40/60,7.,17.,18.,21.,22.,24.];tariff=[.45,.70,.45,.70,1.,.70,.45]
        tariff_signal=interval_coupling(edges,tariff_edges).adjoint*tariff
        if isfile(joinpath(folder,"tou","summary.csv"))
            tou,_,row=cached_case(folder,"tou",op);push!(rows,row)
        else
            tou=response(tariff_signal)
            push!(rows,save_case(folder,"tou",tou,op;E,P,beta,exchange_scale,signal=tariff_signal))
        end
        L=sum(s.share/(beta/s.Pmax^2+M.household_exchange_weight(s,exchange_scale)) for s in specs if s.has_battery)
        checkpoint=(h,p,r,d)->write_namedtuple_csv(joinpath(folder,"mfg_history.csv"),h)
        if isfile(joinpath(folder,"mfg","summary.csv"))
            mfg_response,mfg_signal,row=cached_case(folder,"mfg",op);push!(rows,row)
        else
            mfg=M.run_operator_price_iteration(response,op,initial_dispatch.market_price;N_iter=100,theta=1.,tol=1e-6,
                proximal_step=.8/L,label="MFG $(round(Int,100*fraction))%",checkpoint)
            mfg.converged || error("MFG did not converge at $fraction")
            oracle=response(mfg.operator.market_price)
            gap=mfg.response.local_cost-oracle.local_cost+dot(diff(edges).*mfg.operator.market_price,mfg.response.operator_Q-oracle.operator_Q)
            push!(rows,save_case(folder,"mfg",mfg.response,op;E,P,beta,exchange_scale,signal=mfg.price,gap,
                residual=mfg.history[end].unrelaxed_price_residual_brl_kwh))
            mfg_response=mfg.response;mfg_signal=mfg.price
        end
        valid_vpp=isfile(joinpath(folder,"vpp","summary.csv")) && isfile(joinpath(folder,"vpp_probes.csv")) &&
            minimum(M.numeric_column_from_csv(joinpath(folder,"vpp_probes.csv"),"objective_change"))>=-1e-7
        if valid_vpp
            r,signal,row=cached_case(folder,"vpp",op);push!(rows,row);vpp_objective=row.collective_bill_objective
        else
            seeds=[(mfg_signal,mfg_response),(tariff_signal,tou)]
            if isfile(joinpath(folder,"vpp","summary.csv"))
                _,old_signal,_=cached_case(folder,"vpp",op)
                for shift in (-.01,0.,.01)
                    p=old_signal+shift .* sin.(2pi .* edges[1:end-1]./24)
                    push!(seeds,(p,response(p)))
                end
            end
            r,signal,history=minimize_vpp(response,op,seeds,folder)
            if history[end].converged
                push!(rows,save_case(folder,"vpp",r,op;E,P,beta,exchange_scale,signal,gap=history[end].gap))
                vpp_objective=history[end].objective
            else
                # Narrow smoothing can require further column correction and a
                # pure-policy refinement. Neither changes the objective or gap.
                GC.gc()
                helpers=joinpath(@__DIR__,"..","mfg_smoothing_equilibria")
                pct=round(Int,100*fraction)
                resumed=success(`$(op.python) $(joinpath(helpers,"vpp_resume.py")) --output $out --penetrations $pct --maxiter 300`)
                source="resume"
                if !resumed
                    run(`$(op.python) $(joinpath(helpers,"vpp_track.py")) --output $out --penetration $pct`)
                    polished=success(`$(op.python) $(joinpath(helpers,"vpp_tracking_newton.py")) --output $out --penetration $pct --maxiter 20`)
                    source="newton"
                    if !polished
                        run(`$(op.python) $(joinpath(helpers,"vpp_refinement_master.py")) --output $out --penetration $pct`)
                        source="refined"
                    end
                end
                run(`$(op.python) $(joinpath(helpers,"export_vpp.py")) --output $out --penetrations $pct --source $source`)
                r,signal,row=cached_case(folder,"vpp",op)
                @assert row.converged && -1e-9<=row.first_order_gap<=1e-8
                push!(rows,row);vpp_objective=row.collective_bill_objective
            end
        end
        probes=NamedTuple[]
        for sign in (valid_vpp ? Int[] : [-1,1])
            s=signal+sign*.01 .* sin.(2pi .* edges[1:end-1]./24);p=response(s)
            d=operator_evaluate(op,p.operator_Q,s;mode=:dispatch)
            change=p.local_cost+d.bill-vpp_objective
            push!(probes,(sign=sign,objective_change=change))
        end
        if !isempty(probes)
            write_namedtuple_csv(joinpath(folder,"vpp_probes.csv"),probes)
            minimum(x.objective_change for x in probes)>=-1e-7 || error("VPP has an improving probe at $fraction")
        end
        function bess_response(p)
            case=(tgrid=edges,A=baseline,r0=vcat(p,p[end]))
            sol=M.solve_continuous_bess_hjb(case;E,P,Nb=141)
            return central_forward(case,sol)
        end
        checkpoint_b=(h,p,r,d)->write_namedtuple_csv(joinpath(folder,"bess_history.csv"),h)
        if isfile(joinpath(folder,"bess","summary.csv"))
            _,_,row=cached_case(folder,"bess",op);push!(rows,row)
        else
            bess=M.run_operator_price_iteration(bess_response,op,initial_dispatch.market_price;N_iter=100,theta=1.,tol=1e-6,
                proximal_step=.8*.16/P^2,label="BESS $(round(Int,100*fraction))%",checkpoint=checkpoint_b)
            bess.converged || error("BESS did not converge")
            push!(rows,save_case(folder,"bess",bess.response,op;E,P,signal=bess.price,residual=bess.history[end].unrelaxed_price_residual_brl_kwh))
        end
        writedlm(joinpath(folder,"baseline_input.csv"),hcat(edges[1:end-1],baseline[1:end-1]),',')
        if "defer-bmp" in ARGS
            write_namedtuple_csv(joinpath(folder,"comparison_partial.csv"),rows)
            println("Completed price-facing methods at penetration=$fraction; BMP deferred");flush(stdout);GC.gc();continue
        end
        isfile(joinpath(folder,"bmp_qp.csv")) || run(`$(op.python) $(joinpath(@__DIR__,"solve_bmp.py")) $folder $E $P`)
        a=readdlm(joinpath(folder,"bmp_qp.csv"),',',Float64;skipstart=1)
        power=vcat(a[:,5],a[end,5]);q=vcat(a[:,2],a[end,2]);storage=vcat(a[1,3],a[:,4])
        lr=.16/2 .* (power./P).^2+.003 .* abs.(power)
        bmp=(operator_Q=q[1:end-1],Qbar=q,Bbar=storage,Pbar=power,throughput=abs.(power),local_rate=lr,
            local_cost=dot(diff(edges),lr[1:end-1]),bellman_error=NaN,mass_error=0.,soc_error=0.)
        push!(rows,save_case(folder,"bmp",bmp,op;E,P,signal=fill(NaN,nt-1)))
        write_namedtuple_csv(joinpath(folder,"comparison.csv"),rows)
        write_namedtuple_csv(joinpath(folder,"complete.csv"),[(penetration=fraction,all_converged=true,E=E,P=P,beta=beta,exchange_scale=exchange_scale)])
        println("COMPLETED penetration=$fraction");flush(stdout);GC.gc()
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main()
end
