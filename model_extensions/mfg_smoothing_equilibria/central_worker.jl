using DelimitedFiles,LinearAlgebra
include(joinpath(@__DIR__,"..","penetration_sweep","run_sweep.jl"))
function central_jvp(case,sol,direction)
    nt=length(case.tgrid);nb=length(sol.bgrid);dt=case.tgrid[2]-case.tgrid[1];db=sol.bgrid[2]-sol.bgrid[1]
    dv=zeros(nt,nb);dz=zeros(nt-1,nb)
    for n in nt-1:-1:1,i in 1:nb
        z=sol.P*sol.policy[n,i];bn=clamp(sol.bgrid[i]+dt*z,0.,sol.E)
        x=bn/db;j=clamp(floor(Int,x)+1,1,nb-1);w=x-(j-1)
        if abs(sol.policy[n,i])<1-1e-10 && abs(z)>1e-11 && abs(x-round(x))>1e-8
            dz[n,i]=-sol.P^2/sol.control_weight*(direction[n]+(dv[n+1,j+1]-dv[n+1,j])/db)
        end
        dv[n,i]=dt*direction[n]*(case.A[n]+z)+(1-w)*dv[n+1,j]+w*dv[n+1,j+1]
    end
    mass=zeros(nb);mass[1]=1.;dm=zeros(nb);next=zeros(nb);dn=zeros(nb);dq=zeros(nt-1)
    for n in 1:nt-1
        fill!(next,0.);fill!(dn,0.)
        for i in 1:nb
            z=sol.P*sol.policy[n,i];bn=clamp(sol.bgrid[i]+dt*z,0.,sol.E)
            x=bn/db;j=clamp(floor(Int,x)+1,1,nb-1);w=x-(j-1);dw=dt/db*dz[n,i]
            dq[n]+=dm[i]*z+mass[i]*dz[n,i]
            next[j]+=mass[i]*(1-w);next[j+1]+=mass[i]*w
            dn[j]+=dm[i]*(1-w)-mass[i]*dw;dn[j+1]+=dm[i]*w+mass[i]*dw
        end
        mass,next=next,mass;dm,dn=dn,dm
    end
    dq
end
function main_central()
    folder=abspath(ARGS[1]);baseline=vec(readdlm(joinpath(folder,"baseline.csv"),',',Float64))
    E,P=vec(readdlm(joinpath(folder,"config.csv"),',',Float64));edges=collect(range(0.,24.;length=1001))
    last_id=-1;last_sol=nothing;last_case=nothing
    println("READY");flush(stdout)
    for line in eachline(stdin)
        strip(line)=="STOP" && break
        words=split(line);jvp=words[1]=="JVP";id=parse(Int,words[jvp ? 2 : 1])
        if jvp && last_id==id
            direction=vec(readdlm(joinpath(folder,"jvp_direction.csv"),',',Float64))
            writedlm(joinpath(folder,"jvp_response.csv"),central_jvp(last_case,last_sol,direction),',')
            println("JVP $id");flush(stdout);continue
        end
        price=vec(readdlm(joinpath(folder,"request_$id.csv"),',',Float64));started=time()
        case=(tgrid=edges,A=vcat(baseline,baseline[end]),r0=vcat(price,price[end]))
        sol=M.solve_continuous_bess_hjb(case;E,P,Nb=141);last_id=id;last_sol=sol;last_case=case
        if jvp
            direction=vec(readdlm(joinpath(folder,"jvp_direction.csv"),',',Float64))
            writedlm(joinpath(folder,"jvp_response.csv"),central_jvp(case,sol,direction),',')
            println("JVP $id");flush(stdout);continue
        end
        f=central_forward(case,sol)
        target=joinpath(folder,"response_$id");mkpath(target)
        a=hcat(f.Qbar[1:end-1],f.Bbar[1:end-1],f.Bbar[2:end],f.Pbar[1:end-1],f.local_rate[1:end-1],f.throughput[1:end-1],zeros(1000))
        writedlm(joinpath(target,"aggregate.csv"),a,',')
        writedlm(joinpath(target,"summary.csv"),[f.local_cost,f.bellman_error,f.mass_error,f.soc_error,time()-started],',')
        println("RESULT $id");flush(stdout)
    end
end
main_central()
