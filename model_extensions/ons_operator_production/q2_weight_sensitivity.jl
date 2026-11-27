# Isolated household responses. Load the existing replay and validation helpers
# without invoking the mechanism campaign or writing to its output directories.
using DelimitedFiles, LinearAlgebra
helper_path=normpath(joinpath(@__DIR__,"..","mechanism_comparisons","run.jl"))
helper_source=first(split(read(helper_path,String),"\nfunction main_mechanisms()";limit=2))
include_string(Main,helper_source,helper_path)

function run_sensitivity()
    mkpath(OUT)
    input=joinpath(OUT,"inputs")
    cal=load_calibration()
    initial=readdlm(joinpath(input,"initial_distributions.csv"),',',Float64;skipstart=1)
    specs=specs_for(.25,initial)
    spec=only(filter(s->s.name=="medium_pv_battery",specs))
    scale=.16/sum(s.share for s in specs if s.has_battery)
    grid=M.make_grid(;Nb=141,Nd=141,Nt=1001,Bmin=spec.Bmin,Bmax=spec.Bmax)
    indices=matched_demand(cal,spec,grid)
    demand=grid.dgrid[indices]
    saved_demand=readdlm(joinpath(input,"demand_paths.csv"),',',Float64)
    @assert maximum(abs.(demand-saved_demand))<1e-12
    selected=parse(Int,strip(read(joinpath(input,"selected_path_zero_based.txt"),String)))+1
    @assert selected==99
    # Keep the complete original demand process when solving the HJB, then replay
    # the same realized path used in the published household figure.
    prices=readdlm(joinpath(input,"prices.csv"),',',Float64;skipstart=1)
    @assert maximum(abs.(prices[:,1]-grid.tgrid[1:end-1]))<1e-12
    solar=[M.g_type(cal,t,spec) for t in grid.tgrid[1:end-1]]
    baseline=demand[selected,1:end-1]-solar
    w=initial_mass(spec,grid)
    rows=NamedTuple[]
    factors=length(ARGS)>=3 ? parse.(Float64,split(ARGS[3],',')) : [1.,.25,.1,.01]
    for factor in factors, (method,column) in [("mfg",2),("tou",3)]
        println("START factor=$factor price=$method");flush(stdout)
        started=time()
        sol=M.solve_HJB_type_given_price(prices[:,column],spec,cal;
            Nb=141,Nd=141,Nt=1001,price_grid=grid.tgrid,price_mode=:intervals,
            battery_control_weight=0.,household_exchange_scale=scale,
            exchange_penalty_ratio=factor)
        f=measured_forward(cal,spec,sol)
        expected_cost=grid.dt*sum(prices[:,column].*f.a[:,1]+f.a[:,5]+.003*f.a[:,4])
        bellman_error=abs(dot(w,sol.V[1,:])-expected_cost)
        @assert bellman_error/max(1.,abs(expected_cost))<1e-12
        @assert max(f.mass_error,f.soc_error)<1e-8
        power,replay_error=physical_replay(cal,spec,sol,indices)
        p=vec(power[selected,:]);b=vcat(0.,cumsum(p)*grid.dt);q=baseline+p
        @assert replay_error<1e-10
        @assert minimum(b)>-1e-10 && maximum(b)<spec.Bmax+1e-9
        @assert maximum(abs,p)<spec.Pmax+1e-9
        reference_error=NaN
        if factor==1.
            reference=vec(readdlm(joinpath(input,method*"_reference_power.csv"),',',Float64))
            reference_error=maximum(abs.(p-reference))
            @assert reference_error<1e-10
        end
        case=joinpath(OUT,"cases","weight_$(factor)",method);mkpath(case)
        write_timeseries_csv(joinpath(case,"trajectory.csv"),
            (;hour=grid.tgrid[1:end-1],demand=demand[selected,1:end-1],solar,
             baseline,Q=q,power=p,B_start=b[1:end-1],B_end=b[2:end],price=prices[:,column]))
        push!(rows,(;weight_factor=factor,method,gamma=sol.grid_exchange_weight,
            q2_coefficient=sol.grid_exchange_weight/2,E=spec.Bmax,P=spec.Pmax,
            bill=grid.dt*dot(prices[:,column],q),
            quadratic_penalty=.5*sol.grid_exchange_weight*grid.dt*dot(q,q),
            wear=.003*grid.dt*sum(abs,p),peak_soc=maximum(b),terminal_soc=b[end],
            charge_kwh=grid.dt*sum(max.(p,0.)),discharge_kwh=grid.dt*sum(max.(-p,0.)),
            bellman_error,mass_error=f.mass_error,soc_error=f.soc_error,replay_error,
            original_power_reproduction_error=reference_error,seconds=time()-started))
        write_namedtuple_csv(joinpath(OUT,"case_checks.csv"),rows)
        println("DONE factor=$factor price=$method gamma=$(sol.grid_exchange_weight) in $(round(time()-started;digits=1)) s");flush(stdout)
        sol=nothing;f=nothing;power=nothing;GC.gc()
    end
end

run_sensitivity()
