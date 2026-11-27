# Isolated test adapter: use the unchanged paper household HJB and its exact
# adjoint forward propagation. Input: 24 prices; output: a feasible policy column.
using DelimitedFiles,LinearAlgebra
include(joinpath(@__DIR__,"..","..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include(joinpath(@__DIR__,"..","numerical_audit","adjoint_forward.jl"))
const M=MFGEnergyFlexibility

function main()
    folder=abspath(ARGS[1]);fraction=parse(Float64,ARGS[2]);nb=parse(Int,ARGS[3]);nd=parse(Int,ARGS[4]);nt=parse(Int,ARGS[5])
    initial=readdlm(joinpath(folder,"initial_distributions.csv"),',',Float64;skipstart=1)
    cal=load_calibration();s=M.pv_shares_for_target(M.PV_ADOPTION_SHARE)
    function specs_for(f)
        rows=[("no_solar",s.no,0.,0.,1)]
        for (k,name,share,K) in [(2,"small",s.small,M.SMALL_PV_CAPACITY_KWP),(3,"medium",s.medium,M.MEDIUM_PV_CAPACITY_KWP),(4,"large",s.large,M.LARGE_PV_CAPACITY_KWP)]
            f>0 && push!(rows,(name*"_battery",share*f,K,2*K,k))
            f<1 && push!(rows,(name*"_no_battery",share*(1-f),K,0.,k))
        end
        [merge(M.base_agent_type(name,name,share,K,E,.5*E,141,913),
            (D0_values=initial[:,1],D0_weights=initial[:,k+1])) for (name,share,K,E,k) in rows]
    end
    edges=collect(range(0.,24.;length=nt));op=(edges=collect(0.:24.),)
    mapping=M.interval_coupling(edges,op.edges)
    baseline=zeros(nt)
    for spec in specs_for(0.)
        sol=M.make_no_battery_solution(zeros(nt),spec;tgrid=edges)
        baseline.+=spec.share.*forward_bellman(cal,spec,sol;beta=0.,Nd=nd,Nt=nt).Qbar
    end
    specs=specs_for(fraction);owner=sum(x.share for x in specs if x.has_battery)
    E,P=M.total_battery_capacity_per_household(specs);exchange_scale=.16/owner
    writedlm(joinpath(folder,"baseline.csv"),mapping.average*baseline[1:end-1],',')
    writedlm(joinpath(folder,"household_config.csv"),[E P owner exchange_scale],',')
    println("READY");flush(stdout)
    for line in eachline(stdin)
        strip(line)=="STOP" && break
        id=parse(Int,strip(line));price=vec(readdlm(joinpath(folder,"request_$id.csv"),',',Float64))
        started=time()
        r=adjoint_response(cal,specs,price,op;beta=0.,exchange_scale,Nb=nb,Nd=nd,Nt=nt)
        @assert r.bellman_error<1e-8 && r.mass_error<1e-10 && r.soc_error<1e-10
        @assert minimum(r.Bbar)>-1e-10 && maximum(r.Bbar)<E+1e-9
        @assert maximum(abs,r.Pbar)<P+1e-9
        @assert maximum(abs.(r.Qbar-baseline-r.Pbar))<1e-9
        hourly_power=mapping.average*r.Pbar[1:end-1]
        # Hour boundaries are sampled from the HJB grid, with linear interpolation
        # only for reporting; hourly energy is computed by exact interval overlap.
        soc=[M.interp_on_grid(r.Bbar,t,edges) for t in op.edges]
        @assert maximum(abs.(diff(soc)-hourly_power))<1e-9
        writedlm(joinpath(folder,"response_$id.csv"),hcat(r.operator_Q,soc[1:end-1],soc[2:end],hourly_power,
            mapping.average*r.local_rate[1:end-1],mapping.average*r.throughput[1:end-1]),',')
        writedlm(joinpath(folder,"checks_$id.csv"),[r.local_cost r.bellman_error r.mass_error r.soc_error time()-started],',')
        println("RESULT $id");flush(stdout)
        GC.gc()
    end
end
main()
