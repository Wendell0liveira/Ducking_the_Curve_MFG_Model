# Paper-resolution HJB oracle with exact adjoint expectations and per-type output.
using DelimitedFiles, LinearAlgebra, Random
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))
include(joinpath(@__DIR__,"household_jvp.jl"))

function demand_paths(cal,spec,grid;count=96)
    rng=MersenneTwister(20261101+round(Int,100*spec.solar_kwp))
    weights=zeros(grid.Nd)
    for (d,p) in zip(spec.D0_values,spec.D0_weights)
        x=clamp((d-grid.dmin)/grid.dd,0.,grid.Nd-1.)
        j=clamp(floor(Int,x)+1,1,grid.Nd-1);w=x-(j-1)
        weights[j]+=(1-w)*p;weights[j+1]+=w*p
    end
    cdf=cumsum(weights);indices=zeros(Int,count,grid.Nt)
    for h in 1:count;indices[h,1]=min(searchsortedfirst(cdf,rand(rng)),grid.Nd);end
    indices[:,1]=sort(indices[:,1])
    for n in 1:grid.Nt-1,h in 1:count
        drift=(M.aL(cal,grid.tgrid[n])-.5*M.SIGMA_D^2)*grid.dt
        shock=M.SIGMA_D*sqrt(grid.dt)
        d=grid.dgrid[indices[h,n]]*exp(drift+(rand(rng)<.5 ? -shock : shock))
        x=clamp((d-grid.dmin)/grid.dd,0.,grid.Nd-1.)
        j=clamp(floor(Int,x)+1,1,grid.Nd-1);w=x-(j-1)
        indices[h,n+1]=j+(rand(rng)<w)
    end
    indices
end

function replay(sol,spec,indices)
    g=sol.grid;B=zeros(size(indices,1));P=zeros(size(indices,1),g.Nt-1)
    for n in 1:g.Nt-1,h in axes(indices,1)
        z=spec.Pmax*M.interp2_box(@view(sol.uB[:,:,n]),B[h],g.dgrid[indices[h,n]],g)
        z=clamp(z,max(-spec.Pmax,-B[h]/g.dt),min(spec.Pmax,(spec.Bmax-B[h])/g.dt))
        P[h,n]=z;B[h]+=g.dt*z
        @assert -1e-9<=B[h]<=spec.Bmax+1e-9
    end
    P
end

function main_worker()
    folder=abspath(ARGS[1]);fraction=parse(Float64,ARGS[2])
    initial=readdlm(joinpath(folder,"initial_distributions.csv"),',',Float64;skipstart=1)
    cal=load_calibration();specs=specs_for(fraction,initial)
    edges=collect(range(0.,24.;length=1001));dt=diff(edges)
    owner=sum(s.share for s in specs if s.has_battery);chi=.16/owner
    E,P=total_battery_capacity_per_household(specs)
    baseline=zeros(1001);static=Dict{String,Any}();samples=Dict{String,Matrix{Int}}()
    metadata=NamedTuple[]
    for s in specs
        ns=merge(s,(has_battery=false,))
        zero=M.make_no_battery_solution(zeros(1001),ns;tgrid=edges)
        f=forward_bellman(cal,ns,zero;beta=0.)
        baseline.+=s.share.*f.Qbar
        !s.has_battery && (static[s.name]=f)
        if s.has_battery
            g=M.make_grid(;Nb=141,Nd=141,Nt=1001,Bmin=s.Bmin,Bmax=s.Bmax)
            samples[s.name]=demand_paths(cal,s,g)
            writedlm(joinpath(folder,s.name*"_sample_demand.csv"),g.dgrid[samples[s.name]],',')
        end
        push!(metadata,(type=s.name,share=s.share,P=s.Pmax,E=s.Bmax,gamma=M.household_exchange_weight(s,chi)))
    end
    write_namedtuple_csv(joinpath(folder,"types.csv"),metadata)
    writedlm(joinpath(folder,"baseline.csv"),baseline[1:end-1],',')
    writedlm(joinpath(folder,"config.csv"),[E P owner chi],',')
    println("READY");flush(stdout)
    keep_solutions="jvp" in ARGS;last_id=-1;last_solutions=Dict{String,Any}()
    for line in eachline(stdin)
        strip(line)=="STOP" && break
        words=split(strip(line))
        if words[1]=="JVP"
            id=parse(Int,words[2]);@assert keep_solutions && id==last_id
            direction=vec(readdlm(joinpath(folder,"jvp_direction.csv"),',',Float64));dq=zeros(1000)
            for s in specs
                s.has_battery || continue
                dq.+=s.share.*household_jvp(cal,s,last_solutions[s.name],direction)
            end
            writedlm(joinpath(folder,"jvp_response.csv"),dq,',')
            println("JVP $id");flush(stdout);continue
        end
        id=parse(Int,words[1]);detail=length(words)>1
        price=vec(readdlm(joinpath(folder,"request_$id.csv"),',',Float64))
        @assert length(price)==1000
        started=time();target=joinpath(folder,"response_$id");mkpath(target)
        aggregate=zeros(1000,7);checks=NamedTuple[]
        for s in specs
            if s.has_battery
                sol=redirect_stdout(devnull) do
                    M.solve_HJB_type_given_price(price,s,cal;Nb=141,Nd=141,Nt=1001,
                        price_grid=edges,price_mode=:intervals,battery_control_weight=0.,household_exchange_scale=chi)
                end
                f=forward_bellman(cal,s,sol;beta=0.)
                if detail
                    writedlm(joinpath(target,s.name*"_sample_power.csv"),replay(sol,s,samples[s.name]),',')
                end
                keep_solutions && (last_solutions[s.name]=sol)
                sol=nothing
            else
                f=static[s.name]
            end
            a=hcat(f.Qbar[1:end-1],f.Bbar[1:end-1],f.Bbar[2:end],f.Pbar[1:end-1],
                   f.local_rate[1:end-1],f.throughput[1:end-1],f.exchange[1:end-1])
            aggregate.+=s.share.*a
            writedlm(joinpath(target,s.name*".csv"),a,',')
            push!(checks,(type=s.name,local_cost=f.local_cost,bellman_error=f.bellman_error,
                          bellman_weighted_error=s.share*f.bellman_error,
                          bellman_relative_error=s.has_battery ? f.bellman_error/max(1.,abs(f.bellman_value)) : 0.,
                          mass_error=f.mass_error,soc_error=f.soc_error))
            @assert s.share*f.bellman_error<1e-9 && max(f.mass_error,f.soc_error)<1e-8
            @assert !s.has_battery || f.bellman_error/max(1.,abs(f.bellman_value))<1e-12
            GC.gc()
        end
        @assert maximum(abs.(aggregate[:,1]-baseline[1:end-1]-aggregate[:,4]))<1e-9
        @assert maximum(abs.(aggregate[:,3]-aggregate[:,2]-dt.*aggregate[:,4]))<1e-9
        @assert minimum(aggregate[:,2])>=-1e-9 && maximum(aggregate[:,3])<=E+1e-9
        writedlm(joinpath(target,"aggregate.csv"),aggregate,',')
        write_namedtuple_csv(joinpath(target,"checks.csv"),checks)
        writedlm(joinpath(target,"summary.csv"),[dot(dt,aggregate[:,5]),maximum(r.bellman_error for r in checks),
            maximum(r.mass_error for r in checks),maximum(r.soc_error for r in checks),time()-started,
            sum(r.bellman_weighted_error for r in checks),maximum(r.bellman_relative_error for r in checks)],',')
        last_id=id;println("RESULT $id");flush(stdout)
    end
end
main_worker()
