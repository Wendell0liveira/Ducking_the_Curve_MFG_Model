# Algebra and one-step checks only: this does not run an HJB trajectory or MFG.
using Test, Statistics
include(joinpath(@__DIR__, "..", "src", "MFGEnergyFlexibility.jl"))
const MFG = MFGEnergyFlexibility

@testset "Individual quadratic exchange cost" begin
    spec = (has_battery=true, Pmax=2.0, share=0.25)
    beta = 8.0
    gamma = MFG.household_exchange_weight(spec, beta)
    @test gamma * spec.Pmax^2 == beta
    @test MFG.household_exchange_weight((has_battery=false,Pmax=0.0), beta) == 0
    @test MFG.household_exchange_weight(spec, beta; exchange_penalty_ratio=0) == 0
    @test_throws ArgumentError MFG.household_exchange_weight(spec,beta;exchange_penalty_ratio=-1)
    @test MFG.household_exchange_cost(-3.0,gamma) == MFG.household_exchange_cost(3.0,gamma)

    # Zero continuation value gives a scalar quadratic with a known minimizer.
    V=zeros(3,3); dt=0.1; P=2.0; r=0.4; D=1.3; G=0.6
    soft(x,c)=sign(x)*max(abs(x)-c,0.0)
    for wear in (0.0,0.03,2.0), gweight in (0.0,gamma)
        expected=clamp(-P*soft(r+gweight*(D-G),wear)/(beta+gweight*P^2),-1.0,1.0)
        u,val=MFG.golden_search_sl_local_fast(V,5.0,D,D,D,r,G,
            -1.0,1.0,1e-10,100,dt,1.0,P,beta,wear,gweight,
            0.0,10.0,0.0,2.0,5.0,1.0,3,3)
        @test u ≈ expected atol=1e-7
        @test val ≈ dt*MFG.household_running_cost(r,D-G+P*u,u,P,beta,wear,gweight)
    end
    # At full storage, exchange cost uses realized zero charging power.
    value=MFG.sl_objective_u_fast(V,1.0,10.0,D,D,D,r,G,dt,1.0,P,beta,0.0,gamma,
        0.0,10.0,0.0,2.0,5.0,1.0,3,3)
    @test value ≈ dt*(r*(D-G)+gamma/2*(D-G)^2+beta/2)
    # Opposite household exchanges cancel in mean load but not in private cost.
    td=(spec=spec,sol=(grid_exchange_weight=gamma,),Q_all=[-2.0 1.0;2.0 3.0],uB_all=zeros(2,2))
    cost=MFG.distributed_exchange_cost_rate([td];tgrid=[0.0,1.0])
    @test cost ≈ [1.0,1.25]
    @test cost[1] > 0 && mean(td.Q_all[:,1]) == 0
end
