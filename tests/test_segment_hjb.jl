using Test,Random
include(joinpath(@__DIR__,"..","src","MFGEnergyFlexibility.jl"))
using .MFGEnergyFlexibility
const M=MFGEnergyFlexibility
rng=MersenneTwister(347)
@testset "Global segment minimization of household Bellman objective" begin
    for beta in (0.0,0.3), trial in 1:30
        nb=17;nd=13;E=2.;P=1.;dt=.24;gamma=.4;wear=.003
        db=E/(nb-1);dd=2.0/(nd-1);V=randn(rng,nb,nd)
        B=trial==1 ? 0. : trial==2 ? E : E*rand(rng)
        D=2*rand(rng);Dp=D*1.1;Dm=D*.9;r=2*randn(rng);g=.8
        W=reshape([.5*(M.interp2_box_fast(V,b,Dp,0.,E,0.,2.,db,dd,nb,nd)+
            M.interp2_box_fast(V,b,Dm,0.,E,0.,2.,db,dd,nb,nd)) for b in range(0,E;length=nb)],nb,1)
        u,value=M.segment_control_minimum(W,1,B,D,r,g,dt,P,beta,wear,gamma,0.,E,db,nb,1.)
        lo=max(-1.,-B/(dt*P));hi=min(1.,(E-B)/(dt*P))
        objective=z->M.sl_objective_u_fast(V,z,B,D,Dp,Dm,r,g,dt,1.,P,beta,wear,gamma,0.,E,0.,2.,db,dd,nb,nd)
        @test lo-1e-12<=u<=hi+1e-12
        @test abs(value-objective(u))<1e-10
        @test value<=minimum(objective.(range(lo,hi;length=10001)))+1e-10
    end
    cal=load_calibration();spec=first(s for s in make_fractional_battery_type_specs(2.;Ntotal=1200) if s.has_battery)
    prices=[.45+.4*sin(2pi*t/24) for t in range(0,24;length=49)]
    args=(Nb=21,Nd=21,Nt=49,price_grid=collect(range(0,24;length=49)),battery_control_weight=0.0,household_exchange_scale=17.63878890666669)
    exact=solve_HJB_type_given_price(prices,spec,cal;args...,control_solver=:segments)
    golden=solve_HJB_type_given_price(prices,spec,cal;args...,control_solver=:golden,golden_tol=1e-9,golden_maxiter=80)
    @test maximum(exact.V-golden.V)<1e-8
    @test maximum(abs.(exact.V-golden.V))<1e-6
    @test eltype(exact.uB)==Float64
    @test exact.household_control_weight == 0.0
    @test exact.grid_exchange_weight ≈ args.household_exchange_scale/spec.Pmax^2
    @test exact.household_cost_version == "exchange_only_v2"
    @test M.household_running_cost(.7,1.,0.,spec.Pmax,0.,.003,exact.grid_exchange_weight) <
          M.household_running_cost(.7,1.,-1.,spec.Pmax,0.,.003,exact.grid_exchange_weight)
    include(joinpath(@__DIR__,"..","model_extensions","numerical_audit","adjoint_forward.jl"))
    forward=forward_bellman(cal,spec,exact;beta=0.,Nd=21,Nt=49)
    @test forward.bellman_error < 1e-9
    @test forward.mass_error < 1e-12
    @test forward.soc_error < 1e-12
    @test_throws ArgumentError solve_HJB_type_given_price(prices,spec,cal;
        Nb=21,Nd=21,Nt=49,price_grid=args.price_grid,battery_control_weight=0.,household_exchange_scale=0.)
end
