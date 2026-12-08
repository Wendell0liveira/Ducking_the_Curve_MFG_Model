# Isolated test adapter: use the unchanged paper household HJB and its exact
# adjoint forward propagation. Input: 24 prices; output: a feasible policy column.
using DelimitedFiles,LinearAlgebra,Random
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include(joinpath(@__DIR__,"..","numerical_audit","adjoint_forward.jl"))
const M=MFGEnergyFlexibility
include(joinpath(@__DIR__,"..","mfg_smoothing_equilibria","household_jvp.jl"))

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


function exchange_ratio(spec,cap,reference)
    !spec.has_battery && return M.HOUSEHOLD_EXCHANGE_PENALTY_RATIO
    normalization = isnothing(reference) ? min(spec.Pmax,cap) : reference
    return M.HOUSEHOLD_EXCHANGE_PENALTY_RATIO * (spec.Pmax/normalization)^2
end

function production_response(cal,specs,price,op,folder,id;exchange_scale,Nb,Nd,Nt,report=false,cache=nothing,
                             save_types=true,fixed_baseline=nothing,baseline_mass_error=0.,
                             exchange_power_cap=Inf,exchange_reference_power=nothing)
    Q=zeros(Nt);B=zeros(Nt);P=zeros(Nt);rate=zeros(Nt);throughput=zeros(Nt)
    bellman_error=0.;mass_error=baseline_mass_error;soc_error=0.
    total_share=sum(x.share for x in specs)
    for spec in specs
        fixed_baseline!==nothing && !spec.has_battery && continue
        ratio=exchange_ratio(spec,exchange_power_cap,exchange_reference_power)
        sol=redirect_stdout(devnull) do
            M.solve_HJB_type_given_price(price,spec,cal;Nb=spec.has_battery ? Nb : 2,Nd,Nt,
                price_grid=op.edges,price_mode=:intervals,battery_control_weight=0.,household_exchange_scale=exchange_scale,
                exchange_penalty_ratio=ratio)
        end
        f=forward_bellman(cal,spec,sol;beta=0.,Nd,Nt)
        weight=spec.share/total_share
        Q.+=weight.*f.Qbar;B.+=weight.*f.Bbar;P.+=weight.*f.Pbar
        rate.+=weight.*f.local_rate;throughput.+=weight.*f.throughput
        bellman_error=max(bellman_error,f.bellman_error);mass_error=max(mass_error,f.mass_error);soc_error=max(soc_error,f.soc_error)
        base=joinpath(folder,"type_$(id)_$(spec.name)")
        if save_types || report
            writedlm(base*".csv",hcat(f.Qbar[1:end-1],f.Bbar[1:end-1],f.Bbar[2:end],f.Pbar[1:end-1],f.local_rate[1:end-1],f.throughput[1:end-1]),',')
            writedlm(base*"_config.csv",[spec.share spec.Pmax spec.Bmax f.local_cost],',')
        end
        if report && spec.has_battery
            measured=measured_forward(cal,spec,sol)
            indices=matched_demand(cal,spec,sol.grid)
            replay,err=physical_replay(cal,spec,sol,indices)
            writedlm(base*"_samples.csv",replay,',')
            writedlm(base*"_measured.csv",measured.a,',')
        end
        if cache!==nothing && spec.has_battery
            cache[spec.name]=(grid=sol.grid,uB=sol.uB,grid_exchange_weight=sol.grid_exchange_weight,
                household_control_weight=sol.household_control_weight)
        end
        sol=nothing;f=nothing;GC.gc()
    end
    if fixed_baseline!==nothing
        Q.=fixed_baseline.+P
    end
    edges=collect(range(0.,24.;length=Nt));map=M.interval_coupling(edges,op.edges)
    return (operator_Q=map.average*Q[1:end-1],Qbar=Q,Bbar=B,Pbar=P,local_rate=rate,throughput,
        local_cost=sum(diff(edges).*rate[1:end-1]),bellman_error,mass_error,soc_error)
end

function main()
    folder=abspath(ARGS[1]);fraction=parse(Float64,ARGS[2]);nb=parse(Int,ARGS[3]);nd=parse(Int,ARGS[4]);nt=parse(Int,ARGS[5])
    initial=readdlm(joinpath(folder,"initial_distributions.csv"),',',Float64;skipstart=1)
    pv_share=length(ARGS)>=6 ? parse(Float64,ARGS[6]) : M.PV_ADOPTION_SHARE
    cal=load_calibration();s=M.pv_shares_for_target(pv_share)
    function specs_for(f)
        population=joinpath(folder,"population.csv")
        if isfile(population)
            # Optional cohort adapter. Existing campaign inputs take the original
            # path below; cohort laws and stock weights are supplied explicitly.
            rows=readdlm(population,',',Float64;skipstart=1)
            return [merge(M.base_agent_type("cohort_$(i)","cohort_$(i)",rows[i,1],
                rows[i,2],f>0 ? rows[i,3] : 0.,f>0 ? .5*rows[i,3] : 0.,141,913),
                (D0_values=initial[:,1],D0_weights=initial[:,Int(rows[i,4])+1]))
                for i in axes(rows,1) if rows[i,1]>1e-15]
        end
        rows=[("no_solar",s.no,0.,0.,1)]
        for (k,name,share,K) in [(2,"small",s.small,M.SMALL_PV_CAPACITY_KWP),(3,"medium",s.medium,M.MEDIUM_PV_CAPACITY_KWP),(4,"large",s.large,M.LARGE_PV_CAPACITY_KWP)]
            f>0 && push!(rows,(name*"_battery",share*f,K,2*K,k))
            f<1 && push!(rows,(name*"_no_battery",share*(1-f),K,0.,k))
        end
        [merge(M.base_agent_type(name,name,share,K,E,.5*E,141,913),
            (D0_values=initial[:,1],D0_weights=initial[:,k+1])) for (name,share,K,E,k) in rows]
    end
    edges=collect(range(0.,24.;length=nt));op=(edges=vec(readdlm(joinpath(folder,"operator_edges.csv"),',',Float64)),)
    mapping=M.interval_coupling(edges,op.edges)
    baseline=zeros(nt);baseline_mass_error=0.
    for spec in specs_for(0.)
        sol=M.make_no_battery_solution(zeros(nt),spec;tgrid=edges)
        response=forward_bellman(cal,spec,sol;beta=0.,Nd=nd,Nt=nt)
        baseline.+=spec.share.*response.Qbar
        baseline_mass_error=max(baseline_mass_error,response.mass_error)
    end
    specs=specs_for(fraction);owner=sum((x.share for x in specs if x.has_battery);init=0.)
    E,P=M.total_battery_capacity_per_household(specs)
    exchange_scale=length(ARGS)>=7 ? parse(Float64,ARGS[7]) : .16/owner
    exchange_power_cap=parse(Float64,get(ENV,"MFG_EXCHANGE_POWER_CAP_KW","Inf"))
    @assert exchange_power_cap>0
    reference=get(ENV,"MFG_EXCHANGE_REFERENCE_POWER_KW",nothing)
    exchange_reference_power=isnothing(reference) ? nothing : parse(Float64,reference)
    if !isnothing(exchange_reference_power)
        @assert exchange_reference_power>0 && isfinite(exchange_reference_power)
        writedlm(joinpath(folder,"exchange_weights.csv"),
            [M.household_exchange_weight(x,exchange_scale;
                exchange_penalty_ratio=exchange_ratio(x,exchange_power_cap,exchange_reference_power)) for x in specs],',')
    end
    save_types=length(ARGS)<8 || ARGS[8]!="skip_type_results"
    writedlm(joinpath(folder,"baseline.csv"),mapping.average*baseline[1:end-1],',')
    writedlm(joinpath(folder,"household_config.csv"),[E P owner exchange_scale],',')
    writedlm(joinpath(folder,"baseline_full.csv"),baseline,',')
    println("READY");flush(stdout)
    held=Dict{String,Any}();last_held=-1
    for line in eachline(stdin)
        strip(line)=="STOP" && break
        words=split(strip(line))
        if words[1]=="RELEASE"
            empty!(held);last_held=-1;GC.gc()
            println("RELEASED");flush(stdout);continue
        end
        if words[1]=="REWEIGHT"
            @assert isfile(joinpath(folder,"population.csv"))
            specs=specs_for(fraction)
            owner=sum((x.share for x in specs if x.has_battery);init=0.)
            E,P=M.total_battery_capacity_per_household(specs)
            writedlm(joinpath(folder,"household_config.csv"),[E P owner exchange_scale],',')
            empty!(held);last_held=-1
            println("REWEIGHTED");flush(stdout);continue
        end
        if words[1]=="JVP"
            id=parse(Int,words[2]);@assert id==last_held
            direction=mapping.adjoint*vec(readdlm(joinpath(folder,"jvp_direction.csv"),',',Float64))
            dq=zeros(nt-1)
            for spec in specs
                spec.has_battery || continue
                dq.+=spec.share.*household_jvp(cal,spec,held[spec.name],direction)
            end
            writedlm(joinpath(folder,"jvp_response.csv"),mapping.average*dq,',')
            println("JVP $id");flush(stdout);continue
        end
        empty!(held);last_held=-1
        parts=split(strip(line));central=parts[1]=="BESS";report=parts[1]=="REPORT";id=parse(Int,parts[end]);price=vec(readdlm(joinpath(folder,"request_$id.csv"),',',Float64))
        hold=parts[1]=="HOLD"
        started=time()
        if central
            hp=mapping.adjoint*price
            case=(tgrid=edges,A=baseline,r0=vcat(hp,hp[end]))
            sol=M.solve_continuous_bess_hjb(case;E,P,Nb=nb)
            raw=central_forward(case,sol)
            r=merge(raw,(operator_Q=mapping.average*raw.Qbar[1:end-1],))
        else
            # Demand and PV are exogenous. The baseline run already includes
            # every cohort's no-battery net demand regardless of price.
            fixed_baseline=save_types || report ? nothing : baseline
            r=production_response(cal,specs,price,op,folder,id;exchange_scale,Nb=nb,Nd=nd,Nt=nt,
                report,cache=hold ? held : nothing,save_types,fixed_baseline,baseline_mass_error,
                exchange_power_cap,exchange_reference_power)
            hold && (last_held=id)
        end
        @assert r.bellman_error<1e-8 && r.mass_error<1e-10 && r.soc_error<1e-10
        @assert minimum(r.Bbar)>-1e-10 && maximum(r.Bbar)<E+1e-9
        @assert maximum(abs,r.Pbar)<P+1e-9
        @assert maximum(abs.(r.Qbar-baseline-r.Pbar))<1e-9
        hourly_power=mapping.average*r.Pbar[1:end-1]
        # Hour boundaries are sampled from the HJB grid, with linear interpolation
        # only for reporting; hourly energy is computed by exact interval overlap.
        soc=[M.interp_on_grid(r.Bbar,t,edges) for t in op.edges]
        @assert maximum(abs.(diff(soc)-diff(op.edges).*hourly_power))<1e-9
        writedlm(joinpath(folder,"full_response_$id.csv"),hcat(r.Qbar[1:end-1],r.Bbar[1:end-1],r.Bbar[2:end],r.Pbar[1:end-1],r.throughput[1:end-1],r.local_rate[1:end-1]),',')
        writedlm(joinpath(folder,"response_$id.csv"),hcat(r.operator_Q,soc[1:end-1],soc[2:end],hourly_power,
            mapping.average*r.local_rate[1:end-1],mapping.average*r.throughput[1:end-1]),',')
        writedlm(joinpath(folder,"checks_$id.csv"),[r.local_cost r.bellman_error r.mass_error r.soc_error time()-started],',')
        println("RESULT $id");flush(stdout)
        GC.gc()
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
