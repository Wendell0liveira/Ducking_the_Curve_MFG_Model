struct SimulationConfig
    pv_target_share::Float64
    alphas::Vector{Float64}
    c_rate::Float64
    xi::Float64
    household_Nb::Int
    household_Nd::Int
    household_Nt::Int
    vpp_Nb::Int
    vpp_Nd::Int
    vpp_Nt::Int
    bess_Nb::Int
    bess_Nu::Int
    planner_Nb::Int
    planner_Nu::Int
    Ntotal::Int
    mfg_N_iter::Int
    vpp_N_iter::Int
    mfg_theta::Float64
    vpp_theta::Float64
    tol::Float64
    golden_tol::Float64
    golden_maxiter::Int
end

function SimulationConfig(;
    pv_target_share = PV_ADOPTION_SHARE,
    alphas = [1.0, 2.0, 3.0],
    c_rate = 0.5,
    xi = 0.15,
    household_Nb = 141,
    household_Nd = 141,
    household_Nt = 1001,
    vpp_Nb = 141,
    vpp_Nd = 141,
    vpp_Nt = 1001,
    bess_Nb = 141,
    bess_Nu = 141,
    planner_Nb = 141,
    planner_Nu = 141,
    Ntotal = 1200,
    mfg_N_iter = 100,
    vpp_N_iter = 100,
    mfg_theta = 0.5,
    vpp_theta = 0.5,
    tol = 1e-5,
    golden_tol = 1e-6,
    golden_maxiter = 50
)
    return SimulationConfig(
        Float64(pv_target_share),
        Float64.(collect(alphas)),
        Float64(c_rate),
        Float64(xi),
        Int(household_Nb),
        Int(household_Nd),
        Int(household_Nt),
        Int(vpp_Nb),
        Int(vpp_Nd),
        Int(vpp_Nt),
        Int(bess_Nb),
        Int(bess_Nu),
        Int(planner_Nb),
        Int(planner_Nu),
        Int(Ntotal),
        Int(mfg_N_iter),
        Int(vpp_N_iter),
        Float64(mfg_theta),
        Float64(vpp_theta),
        Float64(tol),
        Float64(golden_tol),
        Int(golden_maxiter),
    )
end

default_config() = SimulationConfig()

function smoke_config()
    return SimulationConfig(
        alphas = [2.0],
        household_Nb = 17,
        household_Nd = 17,
        household_Nt = 49,
        vpp_Nb = 17,
        vpp_Nd = 17,
        vpp_Nt = 49,
        bess_Nb = 17,
        bess_Nu = 17,
        planner_Nb = 17,
        planner_Nu = 17,
        Ntotal = 1200,
        mfg_N_iter = 2,
        vpp_N_iter = 2,
        golden_tol = 1e-3,
        golden_maxiter = 15,
    )
end

function profile_config(profile::AbstractString)
    p = lowercase(strip(profile))
    if p in ("notebook", "full", "default")
        return default_config()
    elseif p in ("smoke", "test", "quick")
        return smoke_config()
    else
        error("Unknown simulation profile: $(profile). Use notebook or smoke.")
    end
end
