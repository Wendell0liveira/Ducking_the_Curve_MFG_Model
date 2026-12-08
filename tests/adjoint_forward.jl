using Test,LinearAlgebra
include(joinpath(@__DIR__,"..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
include(joinpath(@__DIR__,"..","model_extensions","numerical_audit","adjoint_forward.jl"))
const M=MFGEnergyFlexibility

@testset "Bellman/forward duality and envelope derivative" begin
    cal=load_calibration();nt=49;edges=collect(range(0.,24.;length=nt))
    spec=M.base_agent_type("audit","Audit",1.,3.,6.,3.,17,913)
    for level in (-.2,.5,1.5)
        price=level .+ .2 .* sin.(2pi .* edges[1:end-1]./24)
        solve=p->M.solve_HJB_type_given_price(p,spec,cal;Nb=13,Nd=17,Nt=nt,
            price_grid=edges,price_mode=:intervals,battery_control_weight=.8)
        sol=solve(price);f=forward_bellman(cal,spec,sol;beta=.8,Nd=17,Nt=nt)
        @test f.bellman_error<1e-10
        @test f.mass_error<1e-12
        @test f.soc_error<1e-12
        @test all(-1e-12 .<= f.Bbar .<= spec.Bmax+1e-12)
        direction=cos.(2pi .* edges[1:end-1]./24);epsilon=1e-5
        a=forward_bellman(cal,spec,solve(price+epsilon*direction);beta=.8,Nd=17,Nt=nt)
        b=forward_bellman(cal,spec,solve(price-epsilon*direction);beta=.8,Nd=17,Nt=nt)
        fd=(a.bellman_value-b.bellman_value)/(2epsilon)
        @test isapprox(fd,dot(diff(edges).*direction,f.Qbar[1:end-1]);atol=2e-6,rtol=2e-6)
    end
end
