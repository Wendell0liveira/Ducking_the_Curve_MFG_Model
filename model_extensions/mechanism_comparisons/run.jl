using Random, SHA
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))
const ROOT=normpath(joinpath(@__DIR__,"..",".."))
const SAVED=isempty(ARGS) ? joinpath(ROOT,"results","simulations","operator_penetration_beta0_20261014") : abspath(ARGS[1])
const OUT=length(ARGS)<2 ? joinpath(ROOT,"results","simulations","mechanism_comparisons_20261025") : abspath(ARGS[2])

function initial_mass(spec,grid)
    w=zeros(grid.Nd)
    for (d,p) in zip(spec.D0_values,spec.D0_weights)
        x=clamp((d-grid.dmin)/grid.dd,0.,grid.Nd-1.)
        j=clamp(floor(Int,x)+1,1,grid.Nd-1);a=x-(j-1)
        w[j]+=(1-a)*p;w[j+1]+=a*p
    end
    @assert abs(sum(w)-1)<1e-12
    w
end

function measured_forward(cal,spec,sol)
    g=sol.grid;nb=g.Nb;nd=g.Nd;nt=g.Nt;dt=g.dt
    mass=zeros(nb,nd);mass[1,:]=initial_mass(spec,g)
    moved=similar(mass);next=similar(mass)
    # Q, mean power, mean SOC, mean absolute power, exchange cost,
    # charging probability, discharging probability, positive/negative power.
    a=zeros(nt-1,9);Bend=zeros(nt-1);mass_error=0.;soc_error=0.
    for n in 1:nt-1
        fill!(moved,0.);fill!(next,0.)
        solar=M.g_type(cal,g.tgrid[n],spec)
        for j in 1:nd,i in 1:nb
            m=mass[i,j];m==0 && continue
            b=g.bgrid[i];z=spec.Pmax*sol.uB[i,j,n];q=g.dgrid[j]-solar+z
            @assert -1e-10<=b+dt*z<=spec.Bmax+1e-10
            a[n,1]+=m*q;a[n,2]+=m*z;a[n,3]+=m*b;a[n,4]+=m*abs(z)
            a[n,5]+=m*.5*sol.grid_exchange_weight*q*q
            a[n,6]+=m*(z>1e-3*spec.Pmax);a[n,7]+=m*(z< -1e-3*spec.Pmax)
            a[n,8]+=m*max(z,0);a[n,9]+=m*max(-z,0)
            x=clamp((b+dt*z)/g.db,0.,nb-1.);l=clamp(floor(Int,x)+1,1,nb-1);w=x-(l-1)
            moved[l,j]+=m*(1-w);moved[l+1,j]+=m*w
        end
        drift=(M.aL(cal,g.tgrid[n])-.5*M.SIGMA_D^2)*dt;shock=M.SIGMA_D*sqrt(dt)
        for j in 1:nd,sh in (-shock,shock)
            x=clamp((g.dgrid[j]*exp(drift+sh)-g.dmin)/g.dd,0.,nd-1.)
            l=clamp(floor(Int,x)+1,1,nd-1);w=x-(l-1)
            for i in 1:nb
                next[i,l]+=.5*(1-w)*moved[i,j];next[i,l+1]+=.5*w*moved[i,j]
            end
        end
        Bend[n]=dot(vec(sum(next;dims=2)),g.bgrid)
        mass_error=max(mass_error,abs(sum(next)-1))
        soc_error=max(soc_error,abs(Bend[n]-a[n,3]-dt*a[n,2]))
        mass,next=next,mass
    end
    return (;a,Bend,mass_error,soc_error)
end

function policy_value(cal,spec,sol,settlement)
    # Exact backward evaluation of a FIXED policy under its settlement price.
    g=sol.grid;V=zeros(g.Nb,g.Nd);next=similar(V);expected=similar(V)
    for n in g.Nt-1:-1:1
        dt=g.dt;solar=M.g_type(cal,g.tgrid[n],spec)
        drift=(M.aL(cal,g.tgrid[n])-.5*M.SIGMA_D^2)*dt;shock=M.SIGMA_D*sqrt(dt)
        for j in 1:g.Nd
            xp=clamp((g.dgrid[j]*exp(drift+shock)-g.dmin)/g.dd,0.,g.Nd-1.)
            xm=clamp((g.dgrid[j]*exp(drift-shock)-g.dmin)/g.dd,0.,g.Nd-1.)
            jp=clamp(floor(Int,xp)+1,1,g.Nd-1);jm=clamp(floor(Int,xm)+1,1,g.Nd-1)
            wp=xp-(jp-1);wm=xm-(jm-1)
            for i in 1:g.Nb
                expected[i,j]=.5*((1-wp)*V[i,jp]+wp*V[i,jp+1]+(1-wm)*V[i,jm]+wm*V[i,jm+1])
            end
        end
        for j in 1:g.Nd,i in 1:g.Nb
            z=spec.Pmax*sol.uB[i,j,n];q=g.dgrid[j]-solar+z
            x=clamp((g.bgrid[i]+g.dt*z)/g.db,0.,g.Nb-1.)
            l=clamp(floor(Int,x)+1,1,g.Nb-1);w=x-(l-1)
            next[i,j]=g.dt*(settlement[n]*q+.5*sol.grid_exchange_weight*q*q+.003*abs(z))+
                (1-w)*expected[l,j]+w*expected[l+1,j]
        end
        V,next=next,V
    end
    copy(V[1,:])
end

function matched_demand(cal,spec,grid;count=192)
    # Exact demand chain of the reported discrete model; reused for every policy.
    rng=MersenneTwister(20261025+round(Int,100*spec.solar_kwp))
    cdf=cumsum(initial_mass(spec,grid));indices=zeros(Int,count,grid.Nt)
    for h in 1:count
        indices[h,1]=min(searchsortedfirst(cdf,rand(rng)),grid.Nd)
    end
    indices[:,1]=sort(indices[:,1])
    for n in 1:grid.Nt-1
        drift=(M.aL(cal,grid.tgrid[n])-.5*M.SIGMA_D^2)*grid.dt
        shock=M.SIGMA_D*sqrt(grid.dt)
        for h in 1:count
            d=grid.dgrid[indices[h,n]]*exp(drift+(rand(rng)<.5 ? -shock : shock))
            x=clamp((d-grid.dmin)/grid.dd,0.,grid.Nd-1.)
            l=clamp(floor(Int,x)+1,1,grid.Nd-1);w=x-(l-1)
            indices[h,n+1]=l+(rand(rng)<w)
        end
    end
    indices
end

function physical_replay(cal,spec,sol,indices)
    # SOC evolves physically, without random storage-grid interpolation.
    # These paths illustrate controls; exact adjoint expectations supply all tables.
    g=sol.grid;count=size(indices,1);power=zeros(count,g.Nt-1);B=zeros(count);socerr=0.
    for n in 1:g.Nt-1,h in 1:count
        raw=spec.Pmax*M.interp2_box(@view(sol.uB[:,:,n]),B[h],g.dgrid[indices[h,n]],g)
        z=clamp(raw,max(-spec.Pmax,-B[h]/g.dt),min(spec.Pmax,(spec.Bmax-B[h])/g.dt))
        old=B[h];B[h]=clamp(B[h]+g.dt*z,0.,spec.Bmax);power[h,n]=z
        socerr=max(socerr,abs(B[h]-old-g.dt*z))
    end
    return power,socerr
end

function main_mechanisms()
    mkpath(OUT);cal=load_calibration()
    initial=readdlm(joinpath(SAVED,"inputs","initial_distributions.csv"),',',Float64;skipstart=1)
    edges=collect(range(0.,24.;length=1001));dt=edges[2]-edges[1]
    for s in specs_for(0.,initial)
        sol=M.make_no_battery_solution(zeros(1001),s;tgrid=edges)
        f=forward_bellman(cal,s,sol;beta=0.)
        write_timeseries_csv(joinpath(OUT,s.name*"_baseline.csv"),(hour=edges[1:end-1],Q=f.Qbar[1:end-1]))
    end
    for pct in (length(ARGS)>=3 ? parse.(Int,split(ARGS[3],',')) : [25,100])
        saved=joinpath(SAVED,"pvowner$(pct)pct");dest=joinpath(OUT,"pvowner$(pct)pct");mkpath(dest)
        tr(name)=readdlm(joinpath(saved,name,"trajectory.csv"),',',Float64;skipstart=1)
        mfg=tr("mfg");vpp=tr("vpp");tou=tr("tou");base=tr("baseline")
        weights=vec(readdlm(joinpath(saved,"vpp_solver","policy_weights.csv"),',',Float64))
        signals=readdlm(joinpath(saved,"vpp_solver","policy_signals.csv"),',',Float64)
        active=findall(>(0.),weights);@assert abs(sum(weights[active])-1)<1e-12
        cases=[("tou",tou[:,8],tou[:,8],1.),("mfg",mfg[:,8],mfg[:,7],1.),
            ("frozen",base[:,7],base[:,7],1.),("private_vpp",vpp[:,7],vpp[:,7],1.),
            ("private_mfg",mfg[:,7],mfg[:,7],1.)]
        for j in active
            push!(cases,("vpp_component_$(j)",signals[:,j],vpp[:,7],weights[j]))
        end
        specs=specs_for(pct/100,initial);owner_share=sum(s.share for s in specs if s.has_battery)
        exchange_scale=(length(ARGS)>=4 ? parse(Float64,ARGS[4]) : 1.)*.16/owner_share
        for s in filter(s->s.has_battery,specs)
            grid=M.make_grid(;Nb=141,Nd=141,Nt=1001,Bmin=s.Bmin,Bmax=s.Bmax)
            indices=matched_demand(cal,s,grid)
            typefolder=joinpath(dest,s.name);mkpath(typefolder)
            writedlm(joinpath(typefolder,"demand_paths.csv"),grid.dgrid[indices],',')
            for (name,signal,settlement,weight) in cases
                target=joinpath(typefolder,name);mkpath(target)
                isfile(joinpath(target,"summary.csv")) && (println("Cached $pct $(s.name) $name");continue)
                println("START $pct $(s.name) $name");flush(stdout);started=time()
                sol=M.solve_HJB_type_given_price(signal,s,cal;Nb=141,Nd=141,Nt=1001,
                    price_grid=edges,price_mode=:intervals,battery_control_weight=0.,household_exchange_scale=exchange_scale)
                f=measured_forward(cal,s,sol)
                cond=policy_value(cal,s,sol,settlement);w=initial_mass(s,grid)
                localcost=dt*sum(f.a[:,5]+.003*f.a[:,4]);bill=dt*dot(settlement,f.a[:,1])
                bellman_error=abs(dot(w,sol.V[1,:])-dt*dot(signal,f.a[:,1])-localcost)
                bellman_relative_error=bellman_error/max(1.,abs(dot(w,sol.V[1,:])))
                bellman_weighted_error=s.share*bellman_error
                evaluation_error=abs(dot(w,cond)-bill-localcost)
                @assert bellman_weighted_error<1e-9 && bellman_relative_error<1e-12
                @assert max(evaluation_error,f.mass_error,f.soc_error)<1e-8
                replay,replay_error=physical_replay(cal,s,sol,indices)
                @assert replay_error<1e-10 && maximum(abs,replay)<=s.Pmax+1e-10
                write_timeseries_csv(joinpath(target,"trajectory.csv"),(hour=edges[1:end-1],Q=f.a[:,1],power=f.a[:,2],
                    B_start=f.a[:,3],B_end=f.Bend,absolute_power=f.a[:,4],exchange_penalty=f.a[:,5],
                    charging_fraction=f.a[:,6],discharging_fraction=f.a[:,7],positive_power=f.a[:,8],negative_power=f.a[:,9]))
                write_timeseries_csv(joinpath(target,"conditional_values.csv"),(initial_demand=grid.dgrid,probability=w,cost=cond))
                writedlm(joinpath(target,"sample_power.csv"),replay,',')
                write_namedtuple_csv(joinpath(target,"summary.csv"),[(case=name,type=s.name,share=s.share,P=s.Pmax,E=s.Bmax,
                    mixture_weight=weight,bill=bill,local_cost=localcost,private_cost=bill+localcost,
                    bellman_error,bellman_relative_error,bellman_weighted_error,evaluation_error,mass_error=f.mass_error,soc_error=f.soc_error,replay_soc_error=replay_error,
                    elapsed_seconds=time()-started)])
                println("DONE $pct $(s.name) $name in $(round(time()-started;digits=1)) s; private cost=$(bill+localcost)");flush(stdout)
                sol=nothing;GC.gc()
            end
        end
    end
end
main_mechanisms()
