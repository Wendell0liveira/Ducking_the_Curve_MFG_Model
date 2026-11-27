"""Common regularized dispatch; :legacy_lp is retained for archived experiments."""
struct OperatorDispatch
    edges::Vector{Float64}
    other_load::Vector{Float64}
    data_dir::String
    python::String
    regularization::Symbol
    generation_width::Float64
    renewable_width::Float64
    barrier_floor::Float64
    water_width::Float64
    reservoir_weight::Float64
end

function OperatorDispatch(; data_dir=joinpath(project_root(),"data","processed","operator"),
                          python=get(ENV,"MFG_PYTHON",Sys.iswindows() && isfile("C:/Python312/python.exe") ? "C:/Python312/python.exe" : "python"),
                          other_load=nothing,regularization=:entropy,
                          generation_width=nothing,renewable_width=nothing,barrier_floor=nothing,
                          water_width=nothing,reservoir_weight=nothing)
    starts=numeric_column_from_csv(joinpath(data_dir,"profiles.csv"),"hour_start")
    edges=vcat(starts,T_HOURS)
    all(diff(edges) .> 0) || error("Invalid operator time grid.")
    load=other_load === nothing ? zeros(length(starts)) : Float64.(other_load)
    length(load)==length(starts) && all(isfinite,load) || error("Invalid other_load.")
    regularization in (:entropy,:legacy_lp) || error("Unknown operator model")
    parameters=joinpath(data_dir,"regularization.csv")
    function setting(value,column,fallback)
        value!==nothing && return Float64(value)
        isfile(parameters) && return numeric_column_from_csv(parameters,column)[1]
        regularization==:legacy_lp && return fallback
        error("Missing explicit regularization configuration: $parameters")
    end
    g=setting(generation_width,"generation_width_brl_kwh",.125)
    w=setting(renewable_width,"renewable_width_brl_kwh",.125)
    nu=setting(barrier_floor,"barrier_floor_brl_kwh",1e-6)
    delta=setting(water_width,"water_width_kwh",.002)
    rho=setting(reservoir_weight,"reservoir_weight_brl",1e-8)
    all(v->isfinite(v)&&v>0,(g,w,nu,delta,rho)) || error("Invalid regularization parameters")
    return OperatorDispatch(edges,load,abspath(data_dir),String(python),regularization,g,w,nu,delta,rho)
end

"""Solve dispatch and certify a supplied price; :iterate also computes a proximal correction.

The certificate tests the supplied full price vector against the original LP,
not against a particular HiGHS choice of dual solution.
"""
function legacy_operator_evaluate(op::OperatorDispatch,Q,price; mode=:iterate,eta=1.0)
    n=length(op.edges)-1
    length(Q)==n && length(price)==n || error("Operator expects $n interval values.")
    all(isfinite,Q) && all(isfinite,price) || error("Nonfinite operator input.")
    return mktempdir() do folder
        input=joinpath(folder,"request.csv");output=joinpath(folder,"response.csv")
        writedlm(input,hcat(Q .+ op.other_load,price),',')
        bridge=joinpath(@__DIR__,"operator_dispatch.py")
        run(`$(op.python) $bridge --input $input --output $output --data-dir $(op.data_dir) --mode $(String(mode)) --eta $eta`)
        a=readdlm(output,',',Float64)
        size(a)==(n,20) || error("Invalid operator bridge response.")
        return (proposal=a[:,1],prox_load=a[:,2] .- op.other_load,
                price_support_gap=a[1,3],dispatch_cost=a[1,4],
                balance_error=a[1,5],feasible=a[1,6]==1,
                unrelaxed_residual=a[1,7],hydro=a[:,8],thermal=a[:,9:11],
                fixed_thermal=a[:,12],wind=a[:,13],solar=a[:,14],
                reservoir=a[:,15],endpoint_price=a[:,16],wind_available=a[:,17],
                solar_available=a[:,18],water_cost=a[1,19],immediate_cost=a[1,20])
    end
end

"""Solve the common smooth operator; settlement and coordinator signals are distinct.

The implicit price proposal changes only the MFG iteration. Its fixed point
is checked against the actual marginal price of the regularized value.
"""
function operator_evaluate(op::OperatorDispatch,Q,signal;mode=:iterate,eta=1.0)
    op.regularization==:legacy_lp && return legacy_operator_evaluate(op,Q,signal;mode,eta)
    n=length(op.edges)-1
    length(Q)==n && length(signal)==n && all(isfinite,Q) && all(isfinite,signal) || error("Invalid operator vectors")
    mktempdir() do folder
        input=joinpath(folder,"request.csv");output=joinpath(folder,"response.csv")
        writedlm(input,hcat(Q+op.other_load,Q,signal),',')
        bridge=joinpath(@__DIR__,"regularized_dispatch.py");step=mode==:iterate ? eta : 0.
        run(`$(op.python) $bridge --input $input --output $output --data-dir $(op.data_dir) --generation-width $(op.generation_width) --renewable-width $(op.renewable_width) --barrier-floor $(op.barrier_floor) --water-width $(op.water_width) --reservoir-weight $(op.reservoir_weight) --proximal-step $step`)
        a=readdlm(output,',',Float64);size(a)==(n,28) || error("Invalid regularized operator response")
        scale=a[1,27]
        return (proposal=a[:,20],prox_load=a[:,21]-op.other_load,
            price_support_gap=NaN,dispatch_cost=a[1,11]/scale,scaled_physical_cost=a[1,11],
            regularized_cost=a[1,10],regularization_cost=a[1,10]-a[1,11],bill=a[1,12],
            balance_error=a[1,13],water_kkt=a[1,14],min_power_margin=a[1,15],
            feasible=a[1,13]<1e-8 && a[1,14]<1e-8 && minimum(a[:,26])>0,
            unrelaxed_residual=maximum(abs.(a[:,2]-signal)),
            proximal_residual=maximum(abs.(a[:,20]-signal)),proximal_kkt=a[1,22],
            market_price=a[:,2],coordinator_signal=a[:,3],bill_curvature_diagonal=a[:,28],hydro=a[:,4],thermal=a[:,5:7],
            fixed_thermal=a[:,23],wind=a[:,8],solar=a[:,9],reservoir=a[:,26],
            endpoint_price=a[:,2],wind_available=a[:,24],solar_available=a[:,25],
            water_cost=a[1,17]/scale,immediate_cost=a[1,16]/scale,price_scale=scale)
    end
end

"""Fresh-HJB signal iteration. MFG/BESS use an implicit convex-price proposal;
aggregate-bill VPP uses its separate marginal bill signal. Anderson acceleration
changes the iteration only. Stopping always checks the actual unrelaxed signal.
"""
function run_operator_price_iteration(response,op::OperatorDispatch,initial_price;
        N_iter=100,theta=0.5,tol=1e-5,gap_tol=1e-7,proximal_step=1.0,
        label="operator equilibrium",checkpoint=nothing,coordinated=false,coordinator_solver=:anderson)
    N_iter>0 && 0<theta<=1 && tol>0 && gap_tol>0 && proximal_step>0 || error("Invalid iteration parameters.")
    price=Float64.(initial_price)
    price_history=Vector{Vector{Float64}}();history=NamedTuple[]
    last_response=nothing;last_operator=nothing;converged=false
    xs=Vector{Vector{Float64}}();fs=Vector{Vector{Float64}}();previous=Inf
    legacy=op.regularization==:legacy_lp
    coordinated && legacy && error("The aggregate-bill VPP requires a differentiable operator")
    coordinator_solver in (:anderson,:damped) || error("Unknown coordinator solver")
    for iteration in 1:N_iter
        started=time()
        println("[$label $iteration/$N_iter] solving a fresh HJB at the current optimization signal")
        flush(stdout)
        result=response(price)
        trial=operator_evaluate(op,result.operator_Q,price;eta=proximal_step,mode=coordinated ? :dispatch : :iterate)
        target=coordinated ? trial.coordinator_signal : (legacy ? trial.proposal : trial.market_price)
        residual=maximum(abs.(target-price))
        correction=(coordinated ? target : trial.proposal)-price
        if coordinated
            trial.min_power_margin>.005 || error("Coordinator left the specified interior demand region")
            if coordinator_solver==:damped
                correction ./= 1 .+ (0.8/proximal_step) .* abs.(trial.bill_curvature_diagonal)
            end
        end
        load_residual=maximum(abs.(trial.prox_load-result.operator_Q))
        converged=trial.feasible && residual<=tol && (legacy ? trial.price_support_gap<=gap_tol : trial.water_kkt<=1e-8)
        lc=hasproperty(result,:local_cost) ? result.local_cost : NaN
        row=(iteration=iteration,unrelaxed_price_residual_brl_kwh=residual,
             actual_signal_step_brl_kwh=isempty(price_history) ? NaN : maximum(abs.(price-price_history[end])),
             relaxed_price_step_brl_kwh=theta*maximum(abs,correction),
             proximal_load_residual_kw=load_residual,
             supporting_price_gap_brl=trial.price_support_gap,
             dispatch_feasible=trial.feasible,dispatch_cost_brl=trial.dispatch_cost,
             balance_error_kw=trial.balance_error,converged=converged,
             water_kkt=legacy ? NaN : trial.water_kkt,
             regularized_dispatch_cost_brl=legacy ? NaN : trial.regularized_cost,
             local_penalty_brl=lc,market_bill_brl=legacy ? NaN : trial.bill,
             coordinator_objective_brl=legacy ? NaN : lc+trial.bill,
             elapsed_seconds=time()-started)
        push!(history,row);push!(price_history,copy(price))
        checkpoint===nothing || checkpoint(history,price_history,result,trial)
        println("[$label] true signal residual=$residual, feasible=$(trial.feasible), converged=$converged")
        flush(stdout)
        last_response=result;last_operator=trial
        (converged || iteration==N_iter) && break
        if legacy
            price .+= theta .* correction
        elseif coordinated && coordinator_solver==:damped
            # Curvature-scaled damped iteration is deliberately not Anderson
            # accelerated: extrapolation overshoots narrow capacity transitions.
            step=theta*correction
            step.*=min(1.,.35/max(maximum(abs,step),eps()))
            price.+=step
        else
            if residual>2*previous;empty!(xs);empty!(fs);end
            push!(xs,copy(price));push!(fs,copy(correction))
            length(xs)>15 && (popfirst!(xs);popfirst!(fs))
            step=theta*correction
            if length(xs)>1
                DX=hcat([xs[j+1]-xs[j] for j in 1:length(xs)-1]...)
                DF=hcat([fs[j+1]-fs[j] for j in 1:length(fs)-1]...)
                ridge=1e-9*max(sum(abs2,DF),1e-8)
                coefficients=(DF'*DF+ridge*I)\(DF'*correction)
                step.-=(DX+theta*DF)*coefficients
            end
            step.*=min(1.,.35/max(maximum(abs,step),eps()))
            price.+=step;previous=residual
        end
    end
    # price is EXACTLY the signal used to solve last_response, also on failure.
    return (response=last_response,operator=last_operator,price=price,
            converged=converged,history=history,price_history=price_history,
            m_stop=length(history),proximal_step=proximal_step,
            model_version=legacy ? "legacy_unsmoothed_lp" : "entropy_logfloor_hydrothermal_v1")
end

function make_fractional_battery_type_specs(alpha;pv_target_share=PV_ADOPTION_SHARE,
        battery_owner_fraction=0.25,Ntotal=1200,c_rate=0.5)
    0<=battery_owner_fraction<=1 || error("Battery-owner fraction must lie in [0,1].")
    shares=pv_shares_for_target(pv_target_share)
    raw=Any[("no_solar","No solar",shares.no,0.0,0.0,0.0)]
    for (name,label,share,K) in [("small","Small PV",shares.small,SMALL_PV_CAPACITY_KWP),
            ("medium","Medium PV",shares.medium,MEDIUM_PV_CAPACITY_KWP),
            ("large","Large PV",shares.large,LARGE_PV_CAPACITY_KWP)]
        E=alpha*K;P=c_rate*E
        push!(raw,(name*"_pv_batt",label*" battery",share*battery_owner_fraction,K,E,P))
        push!(raw,(name*"_pv_no_batt",label*" no battery",share*(1-battery_owner_fraction),K,0.0,0.0))
    end
    filter!(r->r[3]>1e-12,raw)
    Ntotal>=length(raw) || error("Need at least one particle per positive-share type.")
    extra,weights=split_counts_by_share(Ntotal-length(raw),[r[3] for r in raw])
    return [base_agent_type(r[1],r[2],weights[k],r[4],r[5],r[6],extra[k]+1,900+19*k)
            for (k,r) in enumerate(raw)]
end

function household_operator_response(cal,specs,price,op;
        Nb=141,Nd=141,Nt=1001,battery_control_weight=HOUSEHOLD_CONTROL_WEIGHT,
        battery_throughput_cost=BATTERY_THROUGHPUT_COST,
        household_exchange_scale=HOUSEHOLD_EXCHANGE_SCALE,
        exchange_penalty_ratio=HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
        golden_tol=1e-6,golden_maxiter=50,seed0=2350)
    sols=solve_type_policies_for_price(price,specs,cal;Nb,Nd,Nt,
        price_grid=op.edges,price_mode=:intervals,battery_control_weight,
        battery_throughput_cost,household_exchange_scale,exchange_penalty_ratio,golden_tol,golden_maxiter)
    edges=collect(range(0,T_HOURS;length=Nt))
    agg=aggregate_type_solutions_for_signal(cal,specs,sols;tgrid=edges,
        base_price=zeros(Nt),xi=0.0,seed0)
    mapping=interval_coupling(edges,op.edges)
    q=mapping.average*agg.Qbar[1:end-1]
    local_rate=distributed_local_penalty_cost_rate(agg.type_data;household_control_weight=battery_control_weight,
        battery_throughput_cost,tgrid=edges)
    return (operator_Q=q,tgrid=edges,Qbar=agg.Qbar,Bbar=agg.Bbar,Pbar=agg.Pbar,
            ubar=agg.ubar,type_solutions=sols,type_data=agg.type_data,
            household_price=vcat(mapping.adjoint*price,(mapping.adjoint*price)[end]),
            local_rate=local_rate,local_cost=sum(diff(edges).*local_rate[1:end-1]))
end

function run_operator_mfg(cal::Calibration,specs;operator=OperatorDispatch(),
        N_iter=100,theta=0.5,tol=1e-5,gap_tol=1e-7,Nb=141,Nd=141,Nt=1001,
        battery_control_weight=HOUSEHOLD_CONTROL_WEIGHT,battery_throughput_cost=BATTERY_THROUGHPUT_COST,
        household_exchange_scale=HOUSEHOLD_EXCHANGE_SCALE,
        exchange_penalty_ratio=HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
        golden_tol=1e-6,golden_maxiter=50,seed0=2350,proximal_step=nothing,
        initial_price=nothing,label="operator MFG",checkpoint=nothing,coordinated=false,coordinator_solver=:anderson)
    edges=collect(range(0,T_HOURS;length=Nt));mapping=interval_coupling(edges,operator.edges)
    baseline=zeros(Nt)
    for (k,spec) in enumerate(specs)
        sim=simulate_type_population(cal,spec,make_no_battery_solution(zeros(Nt),spec);
                tgrid=edges,seed0=seed0+100_000*k)
        baseline .+= (spec.share/sum(s.share for s in specs)).*sim.Qbar
    end
    start_price=if initial_price===nothing
        operator_evaluate(operator,mapping.average*baseline[1:end-1],zeros(length(operator.edges)-1);mode=:initial).proposal
    else
        p=Float64.(initial_price)
        length(p)==length(operator.edges)-1 && all(isfinite,p) || error("Initial price must contain one finite value per operator interval.")
        p
    end
    # Continuous-control Lipschitz bound from beta/P^2 + gamma coercivity;
    # the discretized HJB still needs empirical convergence diagnostics.
    L=sum(spec.share/sum(s.share for s in specs)/
        (battery_control_weight/spec.Pmax^2+household_exchange_weight(spec,household_exchange_scale;exchange_penalty_ratio))
        for spec in specs if spec.has_battery;init=0.0)
    eta=proximal_step===nothing ? (L>0 ? 0.8/L : 1.0) : proximal_step
    response=p->household_operator_response(cal,specs,p,operator;Nb,Nd,Nt,
        battery_control_weight,battery_throughput_cost,household_exchange_scale,exchange_penalty_ratio,
        golden_tol,golden_maxiter,seed0)
    fixed=run_operator_price_iteration(response,operator,start_price;
        N_iter,theta,tol,gap_tol,proximal_step=eta,label,checkpoint,coordinated,coordinator_solver)
    r=fixed.response
    return merge(fixed,(tgrid=r.tgrid,Qbar=r.Qbar,Bbar=r.Bbar,Pbar=r.Pbar,
        ubar=r.ubar,price=r.household_price,signal=r.household_price,
        operator_price=operator.regularization==:legacy_lp ? fixed.price : fixed.operator.market_price,
        operator_Q=r.operator_Q,operator_edges=operator.edges,
        type_specs=specs,type_solutions=r.type_solutions,type_data=r.type_data,
        baseline_Q=baseline,coordinator_objective=coordinated ? "collective household bill + household penalties" : "MFG private response",
        vpp_equals_mfg_potential=false,
        diff_max_history=[h.unrelaxed_price_residual_brl_kwh for h in fixed.history]))
end

run_operator_vpp(cal,specs;kwargs...)=run_operator_mfg(cal,specs;coordinated=true,label="operator aggregate-bill VPP",kwargs...)

function run_operator_bess(baseline,edges;E,P,operator=OperatorDispatch(),Nb=141,
        control_weight=0.16,throughput_cost=0.003,N_iter=100,theta=0.5,
        tol=1e-5,gap_tol=1e-7,proximal_step=nothing,checkpoint=nothing)
    length(baseline)==length(edges) || error("BESS baseline needs one value per time node.")
    E>0 && P>0 || error("BESS capacities must be positive.")
    mapping=interval_coupling(edges,operator.edges)
    initial=operator_evaluate(operator,mapping.average*baseline[1:end-1],zeros(length(operator.edges)-1);mode=:initial)
    function response(p)
        price=vcat(mapping.adjoint*p,(mapping.adjoint*p)[end])
        case=(tgrid=edges,A=baseline,r0=price)
        sol=solve_continuous_bess_hjb(case;E,P,Nb,control_weight,throughput_cost)
        sim=simulate_central_bess(case,sol)
        return merge(sim,(operator_Q=mapping.average*sim.Q[1:end-1],solution=sol,
                          household_price=price,local_rate=sim.operating_running,
                          local_cost=sum(diff(edges).*sim.operating_running[1:end-1])))
    end
    eta=proximal_step===nothing ? 0.8*control_weight/P^2 : proximal_step
    fixed=run_operator_price_iteration(response,operator,initial.proposal;
        N_iter,theta,tol,gap_tol,proximal_step=eta,label="operator BESS",checkpoint)
    return merge(fixed,(operator_price=operator.regularization==:legacy_lp ? fixed.price : fixed.operator.market_price,operator_edges=operator.edges,
                        operator_Q=fixed.response.operator_Q))
end
