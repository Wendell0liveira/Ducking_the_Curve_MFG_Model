include(joinpath(@__DIR__,"compare_forward_methods.jl"))
sweep=abspath(ARGS[1]);out=abspath(ARGS[2]);mkpath(out)
op=OperatorDispatch(data_dir=joinpath(sweep,"inputs"));cal=load_calibration()
initial=readdlm(joinpath(sweep,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
specs=specs_for(.25,initial);beta=.16/sum(s.share for s in specs if s.has_battery)
no_specs=specs_for(0.,initial)
for nd in [141,281,561,1121]
    q=zeros(1001)
    for spec in no_specs
        sol=M.make_no_battery_solution(zeros(1001),spec;tgrid=op.edges)
        q.+=spec.share.*forward_bellman(cal,spec,sol;beta=0.,Nd=nd).Qbar
    end
    write_timeseries_csv(joinpath(out,"baseline_grid_$nd.csv"),(hour=op.edges[1:end-1],Q=q[1:end-1]))
end
const REPS=8;const NPART=12500
group(s)=startswith(s.name,"small") ? 2 : startswith(s.name,"medium") ? 3 : startswith(s.name,"large") ? 4 : 1
seed(k,r)=730000+1000*k+19*r
base=zeros(1001,5,REPS)
for spec in specs
    spec.has_battery && continue
    sol=M.make_no_battery_solution(zeros(1001),spec;tgrid=op.edges);a=zeros(1001,5,REPS)
    Threads.@threads for rep in 1:REPS
        a[:,:,rep]=particle_forward(cal,spec,sol,0.;N=NPART,seed=seed(group(spec),rep))
    end
    base.+=spec.share.*a
end
function response(price)
    aggregate=copy(base)
    for spec in specs
        spec.has_battery || continue
        sol=M.solve_HJB_type_given_price(price,spec,cal;price_grid=op.edges,price_mode=:intervals,battery_control_weight=beta)
        arr=zeros(1001,5,REPS)
        Threads.@threads for rep in 1:REPS
            arr[:,:,rep]=particle_forward(cal,spec,sol,beta;N=NPART,seed=seed(group(spec),rep))
        end
        aggregate.+=spec.share.*arr;GC.gc()
    end
    a=dropdims(mean(aggregate;dims=3);dims=3)
    return (operator_Q=a[1:end-1,1],Qbar=a[:,1],Bbar=a[:,2],Pbar=a[:,3],throughput=a[:,4],
        local_rate=a[:,5],local_cost=dot(diff(op.edges),a[1:end-1,5]),batches=aggregate)
end
L=sum(s.share/(beta/s.Pmax^2+M.household_exchange_weight(s,beta)) for s in specs if s.has_battery)
initial_price=M.numeric_column_from_csv(joinpath(sweep,"pvowner25pct","mfg","trajectory.csv"),"signal")
checkpoint=(h,p,r,d)->write_namedtuple_csv(joinpath(out,"mc_mfg_history.csv"),h)
result=M.run_operator_price_iteration(response,op,initial_price;N_iter=40,theta=1.,tol=1e-6,proximal_step=.8/L,label="Gaussian MC MFG 25%",checkpoint)
result.converged || error("MC empirical fixed point did not converge")
r=result.response;d=result.operator
write_timeseries_csv(joinpath(out,"mc_mfg_equilibrium.csv"),(hour=op.edges[1:end-1],Q=r.operator_Q,B=r.Bbar[1:end-1],
    power=r.Pbar[1:end-1],signal=result.price,market_price=d.market_price,absolute_power=r.throughput[1:end-1]))
write_namedtuple_csv(joinpath(out,"mc_mfg_summary.csv"),[(converged=result.converged,iterations=result.m_stop,
    empirical_price_residual=result.history[end].unrelaxed_price_residual_brl_kwh,peak_soc=maximum(r.Bbar),
    common_cost=d.dispatch_cost+.003*dot(diff(op.edges),r.throughput[1:end-1]),particles_per_type=REPS*NPART)])
serialize(joinpath(out,"mc_mfg_equilibrium_batches.jls"),r.batches)
