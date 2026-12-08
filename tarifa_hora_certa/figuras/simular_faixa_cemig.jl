# Executar da raiz do repositório com julia --project=. tarifa_hora_certa/figuras/simular_faixa_cemig.jl.
using DelimitedFiles, LinearAlgebra

# Reutilizar os controles e a reconstrução de trajetórias do artigo.
helper = normpath(joinpath(@__DIR__, "..", "..", "model_extensions", "mechanism_comparisons", "run.jl"))
source = first(split(read(helper, String), "\nfunction main_mechanisms()"; limit=2))
include_string(Main, source, helper)

function simulate_wider_price()
    reference = joinpath(ROOT, "results", "simulations", "paper_q2_70pct_20261115", "reference")
    calibration = load_calibration()
    initial = readdlm(joinpath(reference, "inputs", "initial_distributions.csv"), ',', Float64; skipstart=1)
    specs = specs_for(.25, initial)
    spec = only(filter(s -> s.name == "small_pv_battery", specs))
    exchange_scale = .7 * .16 / sum(s.share for s in specs if s.has_battery)
    grid = M.make_grid(; Nb=141, Nd=141, Nt=1001, Bmin=spec.Bmin, Bmax=spec.Bmax)
    hours = grid.tgrid[1:end-1]
    indices = matched_demand(calibration, spec, grid)
    demands = grid.dgrid[indices[:, 1:end-1]]
    solar = [M.g_type(calibration, t, spec) for t in hours]
    sample = argmin(abs.(sum(solar) ./ vec(sum(demands; dims=2)) .- .90))

    raw = readdlm(joinpath(reference, "pvowner25pct", "mfg", "trajectory.csv"), ',', Float64; skipstart=1)
    @assert maximum(abs.(hours .- raw[:, 1])) < 1e-10
    original = raw[:, 7]
    low, high = .74827, 1.73379
    wider = low .+ (original .- minimum(original)) .* ((high-low)/(maximum(original)-minimum(original)))
    solution = M.solve_HJB_type_given_price(wider, spec, calibration;
        Nb=141, Nd=141, Nt=1001, price_grid=grid.tgrid, price_mode=:intervals,
        battery_control_weight=0., household_exchange_scale=exchange_scale)
    power, replay_error = physical_replay(calibration, spec, solution, indices[sample:sample, :])
    @assert replay_error < 1e-10
    println("Economia no dia com a faixa da Cemig (R\$): ", -grid.dt * dot(wider, vec(power)))
end

simulate_wider_price()
