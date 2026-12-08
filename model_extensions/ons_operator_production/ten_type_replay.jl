# Replay calibrated PV sizes on matched demand paths.
include("household_worker.jl")

function replay(cal, population, laws, chi, exchange_weights, dest, band, signals)
    selected = only(findall((population[:,4] .== band+1) .& (population[:,3] .> 0)))
    share, pv, energy, column = population[selected,:]
    spec = merge(M.base_agent_type("pv_$band","PV band $band",share,pv,energy,pv,141,913),
                 (D0_values=laws[:,1], D0_weights=laws[:,Int(column)+1]))
    ratio = isnothing(exchange_weights) ? M.HOUSEHOLD_EXCHANGE_PENALTY_RATIO :
            exchange_weights[selected] * spec.Pmax^2 / chi
    grid = M.make_grid(; Nb=141, Nd=141, Nt=1001, Bmax=energy)
    indices = matched_demand(cal,spec,grid)
    mkpath(dest)
    writedlm(joinpath(dest,"demand_paths.csv"),grid.dgrid[indices],',')
    for path in signals
        signal = vec(readdlm(path, ',', Float64))
        name = splitext(basename(path))[1]
        solution = M.solve_HJB_type_given_price(signal,spec,cal;price_grid=collect(range(0.,24.;length=289)),
            price_mode=:intervals,battery_control_weight=0.,household_exchange_scale=chi,
            exchange_penalty_ratio=ratio)
        if !isnothing(exchange_weights)
            @assert abs(solution.grid_exchange_weight-exchange_weights[selected]) < 1e-13
        end
        power, error = physical_replay(cal,spec,solution,indices)
        @assert error < 1e-10
        writedlm(joinpath(dest,name*"_power.csv"),power,',')
    end
end

function main_replay()
    folder, dest = ARGS[1:2]
    bands = parse.(Int, split(ARGS[3], ','))
    population = readdlm(joinpath(folder,"population.csv"), ',', Float64; skipstart=1)
    laws = readdlm(joinpath(folder,"initial_distributions.csv"), ',', Float64; skipstart=1)
    chi = readdlm(joinpath(folder,"household_config.csv"), ',', Float64)[4]
    weights_file = joinpath(folder,"exchange_weights.csv")
    exchange_weights = isfile(weights_file) ? vec(readdlm(weights_file, ',', Float64)) : nothing
    cal = load_calibration()
    for band in bands
        output = length(bands) == 1 ? dest : joinpath(dest, "band$band")
        replay(cal, population, laws, chi, exchange_weights, output, band, ARGS[4:end])
    end
end

main_replay()
