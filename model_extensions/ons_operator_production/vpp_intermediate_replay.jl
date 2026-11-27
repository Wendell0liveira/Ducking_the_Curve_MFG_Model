using DelimitedFiles, LinearAlgebra
helper_path = normpath(joinpath(@__DIR__, "..", "mechanism_comparisons", "run.jl"))
helper_source = first(split(read(helper_path, String), "\nfunction main_mechanisms()"; limit=2))
include_string(Main, helper_source, helper_path)

function main_vpp_replay()
    factor = parse(Float64, ARGS[3])
    cal = load_calibration()
    initial = readdlm(joinpath(OUT, "initial_distributions.csv"), ',', Float64; skipstart=1)
    specs = specs_for(.25, initial)
    spec = only(filter(s -> s.name == "medium_pv_battery", specs))
    scale = .16 / sum(s.share for s in specs if s.has_battery)
    grid = M.make_grid(; Nb=141, Nd=141, Nt=1001, Bmin=spec.Bmin, Bmax=spec.Bmax)
    indices = matched_demand(cal, spec, grid)
    demand = grid.dgrid[indices]
    reference = readdlm(joinpath(OUT, "demand_paths.csv"), ',', Float64)
    @assert maximum(abs.(demand-reference)) < 1e-12
    a = readdlm(joinpath(OUT, "signals.csv"), ',', Float64; skipstart=1)
    @assert maximum(abs.(a[:, 1]-grid.tgrid[1:end-1])) < 1e-12
    sol = M.solve_HJB_type_given_price(a[:, 2], spec, cal;
        Nb=141, Nd=141, Nt=1001, price_grid=grid.tgrid, price_mode=:intervals,
        battery_control_weight=0., household_exchange_scale=scale, exchange_penalty_ratio=factor)
    f = measured_forward(cal, spec, sol)
    expected = grid.dt * sum(a[:, 2].*f.a[:, 1] + f.a[:, 5] + .003*f.a[:, 4])
    bellman_error = abs(dot(initial_mass(spec, grid), sol.V[1, :])-expected)
    @assert bellman_error/max(1., abs(expected)) < 1e-12
    @assert max(f.mass_error, f.soc_error) < 1e-8
    replay, replay_error = physical_replay(cal, spec, sol, indices)
    @assert replay_error < 1e-10
    p = vec(replay[99, :]); b = vcat(0., cumsum(p)*grid.dt)
    solar = [M.g_type(cal, t, spec) for t in grid.tgrid[1:end-1]]
    baseline = demand[99, 1:end-1]-solar
    @assert minimum(b) > -1e-10 && maximum(b) < spec.Bmax+1e-9
    @assert maximum(abs, p) < spec.Pmax+1e-9
    write_timeseries_csv(joinpath(OUT, "trajectory.csv"), (;hour=grid.tgrid[1:end-1],
        demand=demand[99, 1:end-1], solar, baseline, Q=baseline+p, power=p,
        B_start=b[1:end-1], B_end=b[2:end], signal=a[:, 2], settlement_price=a[:, 3]))
    write_namedtuple_csv(joinpath(OUT, "checks.csv"), [(;weight_factor=factor,
        gamma=sol.grid_exchange_weight, E=spec.Bmax, P=spec.Pmax,
        bellman_error, mass_error=f.mass_error, soc_error=f.soc_error, replay_error,
        selected_path_zero_based=98)])
    println("VPP MATCHED INDIVIDUAL REPLAY COMPLETE")
end

main_vpp_replay()
