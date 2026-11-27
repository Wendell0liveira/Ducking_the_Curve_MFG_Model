using Random
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))

# Same Gaussian/clamped dynamics and bilinear feedback as the legacy rollout.
# Stratified initial sampling and antithetic shocks reduce sampling variance.
function particle_forward(cal,spec,sol,beta;N=2500,seed=1,backend=:gaussian)
    @assert iseven(N)
    nt=1001;nd=141;dt=24/1000;active=spec.has_battery
    grid=active ? sol.grid : M.make_grid(;Nb=2,Nd=nd,Nt=nt,Bmax=1.)
    rng=MersenneTwister(seed);cdf=cumsum(spec.D0_weights);cdf[end]=1.
    D=zeros(N);B=zeros(N);half=N÷2;offset=rand(rng)
    for i in 1:half
        j=searchsortedfirst(cdf,(i-1+offset)/half)
        D[i]=D[i+half]=spec.D0_values[j]
    end
    q=zeros(nt);power=zeros(nt);storage=zeros(nt);wear=zeros(nt);rate=zeros(nt)
    gamma=active ? sol.grid_exchange_weight : 0.;noise=zeros(half)
    for n in 1:nt-1
        g=M.g_type(cal,grid.tgrid[n],spec);drift=(M.aL(cal,grid.tgrid[n])-.5*M.SIGMA_D^2)*dt
        shock=M.SIGMA_D*sqrt(dt)
        backend==:gaussian && randn!(rng,noise)
        policy=active ? @view(sol.uB[:,:,n]) : nothing
        for i in 1:N
            b=B[i];d=D[i]
            if active
                u=M.interp2_box_fast(policy,b,d,grid.Bmin,grid.Bmax,grid.dmin,grid.dmax,grid.db,grid.dd,grid.Nb,grid.Nd)
                z=clamp(M.CONTROL_SIGN*spec.Pmax*u,max(-spec.Pmax,-b/dt),min(spec.Pmax,(spec.Bmax-b)/dt))
                u=z/(M.CONTROL_SIGN*spec.Pmax)
            else
                z=0.;u=0.
            end
            x=d-g+z;q[n]+=x;power[n]+=z;storage[n]+=b;wear[n]+=abs(z)
            rate[n]+=.5*gamma*x*x+(active ? .5*beta*u*u+.003*abs(z) : 0.)
            bn=clamp(b+dt*z,0.,active ? spec.Bmax : 0.)
            if backend==:gaussian
                eta=i<=half ? noise[i] : -noise[i-half]
                D[i]=clamp(d*exp(drift+shock*eta),grid.dmin,grid.dmax);B[i]=bn
            else
                dn=clamp(d*exp(drift+(rand(rng)<.5 ? -shock : shock)),grid.dmin,grid.dmax)
                yd=(dn-grid.dmin)/grid.dd;j=clamp(floor(Int,yd)+1,1,nd-1)
                D[i]=grid.dgrid[j+(rand(rng)<yd-(j-1) ? 1 : 0)]
                if active
                    yb=(bn-grid.Bmin)/grid.db;l=clamp(floor(Int,yb)+1,1,grid.Nb-1)
                    B[i]=grid.bgrid[l+(rand(rng)<yb-(l-1) ? 1 : 0)]
                end
            end
        end
    end
    q./=N;power./=N;storage./=N;wear./=N;rate./=N
    storage[end]=mean(B);q[end]=q[end-1];power[end]=power[end-1];wear[end]=wear[end-1];rate[end]=rate[end-1]
    return hcat(q,storage,power,wear,rate)
end

function main_compare()
    sweep=abspath(ARGS[1]);out=abspath(ARGS[2]);mkpath(out)
    fractions=length(ARGS)>2 ? parse.(Float64,split(ARGS[3],',')) : [.1,.25,.5,.75,1.]
    N=length(ARGS)>3 ? parse(Int,ARGS[4]) : 2500;reps=8
    op=OperatorDispatch(data_dir=joinpath(sweep,"inputs"));cal=load_calibration()
    initial=readdlm(joinpath(sweep,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
    no_specs=specs_for(0.,initial);inactive=Dict();summary=NamedTuple[]
    group(s)=startswith(s.name,"small") ? 2 : startswith(s.name,"medium") ? 3 : startswith(s.name,"large") ? 4 : 1
    seed(k,r)=730000+1000*k+19*r
    for spec in no_specs
        sol=M.make_no_battery_solution(zeros(1001),spec;tgrid=op.edges);arr=zeros(1001,5,reps)
        Threads.@threads for rep in 1:reps
            arr[:,:,rep]=particle_forward(cal,spec,sol,0.;N,seed=seed(group(spec),rep))
        end
        inactive[group(spec)]=arr
    end
    for fraction in fractions,method in ("mfg","vpp")
        tag="pvowner$(round(Int,100*fraction))pct";folder=joinpath(sweep,tag);dest=joinpath(out,tag,method);mkpath(dest)
        isfile(joinpath(dest,"summary.csv")) && continue
        stored=readdlm(joinpath(folder,method,"trajectory.csv"),',',Float64;skipstart=1)
        specs=specs_for(fraction,initial);beta=.16/sum(s.share for s in specs if s.has_battery)
        signals=method=="mfg" ? reshape(stored[:,8],:,1) : readdlm(joinpath(folder,"vpp_solver","policy_signals.csv"),',',Float64)
        weights=method=="mfg" ? [1.] : vec(readdlm(joinpath(folder,"vpp_solver","policy_weights.csv"),',',Float64))
        grid=zeros(1001,5);mc=zeros(1001,5,reps);chain=zeros(1001,5,reps)
        checkchain=fraction==.25 && method=="mfg" && !("no-chain" in ARGS)
        for c in findall(>(1e-12),weights)
            for spec in specs
                println("Reconstruct $tag $method policy=$c type=$(spec.name)");flush(stdout)
                sol=spec.has_battery ? M.solve_HJB_type_given_price(signals[:,c],spec,cal;price_grid=op.edges,price_mode=:intervals,battery_control_weight=beta) : M.make_no_battery_solution(zeros(1001),spec;tgrid=op.edges)
                f=forward_bellman(cal,spec,sol;beta)
                factor=weights[c]*spec.share
                grid.+=factor.*hcat(f.Qbar,f.Bbar,f.Pbar,f.throughput,f.local_rate)
                arr=zeros(1001,5,reps);arrchain=zeros(1001,5,reps)
                if spec.has_battery
                    Threads.@threads for rep in 1:reps
                        arr[:,:,rep]=particle_forward(cal,spec,sol,beta;N,seed=seed(group(spec),rep))
                    end
                else
                    arr=inactive[group(spec)]
                end
                mc.+=factor.*arr
                if checkchain
                    Threads.@threads for rep in 1:reps
                        arrchain[:,:,rep]=particle_forward(cal,spec,sol,beta;N,seed=seed(group(spec),rep)+500000,backend=:chain)
                    end
                    chain.+=factor.*arrchain
                end
                sol=nothing;GC.gc()
            end
        end
        err=maximum(abs.(grid[1:end-1,1]-stored[:,2]));@assert err<1e-9 "Saved policy mixture does not reconstruct stored demand: $err"
        @assert maximum(abs.(grid[1:end-1,2]-stored[:,3]))<1e-9
        for (backend,arr) in (checkchain ? [("gaussian",mc),("chain",chain)] : [("gaussian",mc)])
            means=dropdims(mean(arr;dims=3);dims=3);se=dropdims(std(arr;dims=3);dims=3)/sqrt(reps)
            d=operator_evaluate(op,means[1:end-1,1],stored[:,8];mode=:dispatch)
            lc=sum(diff(op.edges).*means[1:end-1,5]);cost=d.dispatch_cost+.003*sum(diff(op.edges).*means[1:end-1,4])
            target=method=="mfg" ? d.market_price : d.coordinator_signal
            ref=method=="mfg" ? stored[:,8] : operator_evaluate(op,stored[:,2],stored[:,8];mode=:dispatch).coordinator_signal
            # For a VPP policy mixture this is a derivative shift, not a fixed-point residual.
            row=(method=method,penetration=fraction,backend=backend,particles_per_type=N*reps,batches=reps,
                reconstruction_error=err,demand_rmse=sqrt(mean((means[1:end-1,1]-stored[:,2]).^2)),
                demand_max=maximum(abs.(means[1:end-1,1]-stored[:,2])),
                power_rmse=sqrt(mean((means[1:end-1,3]-stored[:,5]).^2)),
                peak_soc_grid=maximum(grid[:,2]),peak_soc_mc=maximum(means[:,2]),
                max_soc_difference=maximum(abs.(means[:,2]-grid[:,2])),
                max_demand_sampling_se=maximum(se[:,1]),max_power_sampling_se=maximum(se[:,3]),
                price_difference_max=maximum(abs.(d.market_price-stored[:,7])),
                signal_residual_or_derivative_shift=maximum(abs.(target-ref)),
                common_cost_mc=cost,local_cost_mc=lc,collective_bill_objective_mc=lc+d.bill,
                mc_soc_accounting_error=maximum(abs.(diff(means[:,2])-diff(op.edges).*means[1:end-1,3])))
            write_namedtuple_csv(joinpath(dest,backend*"_summary.csv"),[row]);push!(summary,row)
            write_timeseries_csv(joinpath(dest,backend*"_trajectory.csv"),(hour=op.edges[1:end-1],Q=means[1:end-1,1],
                B_start=means[1:end-1,2],B_end=means[2:end,2],power=means[1:end-1,3],absolute_power=means[1:end-1,4],
                local_penalty=means[1:end-1,5],Q_se=se[1:end-1,1],B_se=se[1:end-1,2],power_se=se[1:end-1,3],
                market_price=d.market_price,optimization_signal=target))
            serialize(joinpath(dest,backend*"_batch_moments.jls"),arr)
            println(row);flush(stdout)
        end
        write_namedtuple_csv(joinpath(dest,"summary.csv"),[last(summary)]);GC.gc()
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_compare()
end
