function simulate_type_population(
    cal::Calibration,
    spec,
    sol;
    tgrid = HOURGRID,
    seed0 = 0,
    clamp_to_grid = true,
    init_soc_fraction = 0.0
)
    Nt = length(tgrid)
    dt = tgrid[2] - tgrid[1]
    D0_vals = collect(Float64.(spec.D0_values))
    Nparticles = length(D0_vals)

    D_all = zeros(Nparticles, Nt)
    B_all = zeros(Nparticles, Nt)
    uB_all = zeros(Nparticles, Nt)
    Q_all = zeros(Nparticles, Nt)
    P_all = zeros(Nparticles, Nt)
    Nparticles > 0 || error("Each positive-share type needs at least one simulated household.")

    for s in 1:Nparticles
        rng = MersenneTwister(seed0 + s)
        D_all[s, 1] = D0_vals[s]
        B_all[s, 1] = clamp(spec.Bmin + init_soc_fraction * (spec.Bmax - spec.Bmin), spec.Bmin, spec.Bmax)

        for n in 1:(Nt - 1)
            dt = tgrid[n+1] - tgrid[n]
            hour = tgrid[n]
            D = D_all[s, n]
            B = B_all[s, n]
            u = spec.has_battery ? clamp(sol.feedback(hour, B, D),
                max(-1.0, (spec.Bmin-B)/(dt*spec.Pmax)),
                min(1.0, (spec.Bmax-B)/(dt*spec.Pmax))) : 0.0

            D_next = gbm_step_demand(cal, D, hour, dt, randn(rng))
            B_next = battery_next_type(u, B, spec, dt)

            if clamp_to_grid
                D_next = clamp(D_next, D0_DIST_MIN, D0_DIST_MAX)
            end

            D_all[s, n + 1] = D_next
            B_all[s, n + 1] = B_next
            uB_all[s, n] = u
            P_all[s, n] = (B_next-B)/dt
            Q_all[s, n] = D - g_type(cal, hour, spec) + P_all[s, n]
        end

        P_all[s, end] = P_all[s, end-1]
        uB_all[s, end] = uB_all[s, end - 1]
        Q_all[s, end] = D_all[s,end] - g_type(cal,tgrid[end],spec) + P_all[s,end]
    end

    return (
        D_all = D_all,
        B_all = B_all,
        uB_all = uB_all,
        Q_all = Q_all,
        P_all = P_all,
        Pbar = vec(mean(P_all, dims = 1)),
        Qbar = vec(mean(Q_all, dims = 1)),
        Bbar = vec(mean(B_all, dims = 1)),
        ubar = vec(mean(uB_all, dims = 1)),
    )
end

function aggregate_type_solutions_for_signal(
    cal::Calibration,
    type_specs,
    type_solutions;
    tgrid = HOURGRID,
    xi = XI_DEFAULT,
    seed0 = 0,
    base_price = r_base_path(cal, tgrid),
    signal_multiplier = 1.0,
    init_soc_fraction = 0.0
)
    type_data = Any[]
    Qbar_total = zeros(length(tgrid))
    Bbar_total = zeros(length(tgrid))
    ubar_total = zeros(length(tgrid))
    Pbar_total = zeros(length(tgrid))
    total_share = sum(spec.share for spec in type_specs)

    for (k, spec) in enumerate(type_specs)
        sim = simulate_type_population(
            cal,
            spec,
            type_solutions[k];
            tgrid = tgrid,
            seed0 = seed0 + 100_000 * k,
            init_soc_fraction = init_soc_fraction,
        )
        weight = spec.share / total_share
        Pbar = sim.Pbar

        Qbar_total .+= weight .* sim.Qbar
        Bbar_total .+= weight .* sim.Bbar
        ubar_total .+= weight .* sim.ubar
        Pbar_total .+= weight .* Pbar

        push!(type_data, (
            spec = spec,
            sol = type_solutions[k],
            D_all = sim.D_all,
            B_all = sim.B_all,
            uB_all = sim.uB_all,
            Q_all = sim.Q_all,
            P_all = sim.P_all,
            Qbar = sim.Qbar,
            Bbar = sim.Bbar,
            ubar = sim.ubar,
            Pbar = Pbar,
        ))
    end

    market_price = collect(base_price) .+ xi .* Qbar_total
    signal = collect(base_price) .+ signal_multiplier .* xi .* Qbar_total
    return (
        signal = signal,
        market_price = market_price,
        Qbar = Qbar_total,
        Bbar = Bbar_total,
        ubar = ubar_total,
        Pbar = Pbar_total,
        type_data = type_data,
    )
end

function run_fixed_tariff_response(
    cal::Calibration,
    type_specs;
    base_price = r_base_path(cal, HOURGRID),
    Nb = 141,
    Nd = 141,
    Nt = 1001,
    battery_control_weight = HOUSEHOLD_CONTROL_WEIGHT,
    battery_throughput_cost = BATTERY_THROUGHPUT_COST,
    household_exchange_scale = HOUSEHOLD_EXCHANGE_SCALE,
    exchange_penalty_ratio = HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
    golden_tol = 1e-6,
    golden_maxiter = 50,
    seed0 = 1000
)
    report_grid = get(ENV,"MFG_LEGACY_AFFINE","0")=="1" ? HOURGRID : collect(range(0,T_HOURS;length=Nt))
    report_price = [interp_on_grid(base_price,t,HOURGRID) for t in report_grid]
    type_solutions = solve_type_policies_for_price(
        base_price,
        type_specs,
        cal;
        Nb = Nb,
        Nd = Nd,
        Nt = Nt,
        battery_control_weight = battery_control_weight,
        battery_throughput_cost = battery_throughput_cost,
        household_exchange_scale = household_exchange_scale,
        exchange_penalty_ratio = exchange_penalty_ratio,
        golden_tol = golden_tol,
        golden_maxiter = golden_maxiter,
    )
    agg = aggregate_type_solutions_for_signal(
        cal,
        type_specs,
        type_solutions;
        tgrid = report_grid,
        base_price = report_price,
        signal_multiplier = 0.0,
        seed0 = seed0,
    )
    return (
        tgrid = report_grid,
        Qbar = agg.Qbar,
        Bbar = agg.Bbar,
        Pbar = agg.Pbar,
        price = report_price,
        signal = report_price,
        type_specs = type_specs,
        type_solutions = type_solutions,
        type_data = agg.type_data,
        price_history = reshape(report_price, 1, length(report_price)),
        Qbar_history = reshape(agg.Qbar, 1, length(agg.Qbar)),
        diff_max_history = [0.0],
        m_stop = 1,
    )
end

function run_signal_fixed_point(
    cal::Calibration,
    type_specs;
    base_price = r_base_path(cal, HOURGRID),
    signal_multiplier = 1.0,
    xi = XI_DEFAULT,
    N_iter = 100,
    theta = 0.5,
    tol = 1e-5,
    Nb = 141,
    Nd = 141,
    Nt = 1001,
    battery_control_weight = HOUSEHOLD_CONTROL_WEIGHT,
    battery_throughput_cost = BATTERY_THROUGHPUT_COST,
    household_exchange_scale = HOUSEHOLD_EXCHANGE_SCALE,
    exchange_penalty_ratio = HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
    golden_tol = 1e-6,
    golden_maxiter = 50,
    seed0 = 2000,
    label = "signal fixed point",
    price_coupling = get(ENV,"MFG_LEGACY_AFFINE","0")=="1" ? :legacy_affine : :operator,
    operator = nothing,
    proximal_step = nothing
)
    if price_coupling == :operator
        signal_multiplier in (1.0,2.0) || error("Operator signal has no affine multiplier.")
        return run_operator_mfg(cal, type_specs; operator = operator === nothing ? OperatorDispatch() : operator,
            N_iter, theta, tol, Nb, Nd, Nt, battery_control_weight,
            battery_throughput_cost, household_exchange_scale, exchange_penalty_ratio, golden_tol,
            golden_maxiter, seed0, proximal_step, label)
    end
    price_coupling == :legacy_affine || error("Unknown price coupling $price_coupling")
    signal_current = collect(base_price)
    price_history = zeros(N_iter + 1, length(HOURGRID))
    Qbar_history = zeros(N_iter, length(HOURGRID))
    diff_max_history = zeros(N_iter)
    diff_l1_history = zeros(N_iter)
    diff_l2_history = zeros(N_iter)
    diff_rms_history = zeros(N_iter)
    price_history[1, :] .= signal_current

    last_type_solutions = nothing
    last_agg = nothing
    m_stop = N_iter
    dt = HOURGRID[2] - HOURGRID[1]
    fixed_point_started = time()

    for m in 1:N_iter
        iteration_started = time()
        println(
            "[FIXED POINT $(m)/$(N_iter)] starting $(label), " *
            "cumulative=$(format_elapsed_hms(time() - fixed_point_started))",
        )
        flush(stdout)
        type_solutions = solve_type_policies_for_price(
            signal_current,
            type_specs,
            cal;
            Nb = Nb,
            Nd = Nd,
            Nt = Nt,
            battery_control_weight = battery_control_weight,
            battery_throughput_cost = battery_throughput_cost,
            household_exchange_scale = household_exchange_scale,
            exchange_penalty_ratio = exchange_penalty_ratio,
            golden_tol = golden_tol,
            golden_maxiter = golden_maxiter,
        )

        agg = aggregate_type_solutions_for_signal(
            cal,
            type_specs,
            type_solutions;
            xi = xi,
            # Common random numbers: keep the same household shock paths at
            # every fixed-point iteration so the residual measures signal
            # convergence rather than Monte Carlo resampling noise.
            seed0 = seed0,
            base_price = base_price,
            signal_multiplier = signal_multiplier,
        )

        residual = agg.signal .- signal_current
        diff_max_history[m] = maximum(abs.(residual))
        diff_l1_history[m] = dt * sum(abs.(residual))
        diff_l2_history[m] = sqrt(dt * sum(residual .^ 2))
        diff_rms_history[m] = sqrt(mean(residual .^ 2))

        signal_next = (1.0 - theta) .* signal_current .+ theta .* agg.signal
        price_history[m + 1, :] .= signal_next
        Qbar_history[m, :] .= agg.Qbar

        println(
            "[FIXED POINT $(m)/$(N_iter)] max residual=$(diff_max_history[m]), " *
            "RMS residual=$(diff_rms_history[m])",
        )
        println(
            "[FIXED POINT $(m)/$(N_iter)] finished $(label), " *
            "iteration elapsed=$(format_elapsed_hms(time() - iteration_started)), " *
            "total elapsed=$(format_elapsed_hms(time() - fixed_point_started))",
        )
        flush(stdout)

        last_type_solutions = type_solutions
        last_agg = agg
        signal_current = signal_next

        if diff_max_history[m] < tol
            m_stop = m
            break
        end
    end

    last_agg === nothing && error("Fixed point did not run any iteration.")
    final_market_price = collect(base_price) .+ xi .* last_agg.Qbar
    final_signal = collect(base_price) .+ signal_multiplier .* xi .* last_agg.Qbar
    println(
        "[FIXED POINT DONE] $(label), iterations=$(m_stop), " *
        "final max residual=$(diff_max_history[m_stop]), " *
        "total elapsed=$(format_elapsed_hms(time() - fixed_point_started))",
    )
    flush(stdout)

    return (
        tgrid = HOURGRID,
        Qbar = last_agg.Qbar,
        Bbar = last_agg.Bbar,
        Pbar = last_agg.Pbar,
        price = final_market_price,
        signal = final_signal,
        type_specs = type_specs,
        type_solutions = last_type_solutions,
        type_data = last_agg.type_data,
        price_history = price_history,
        Qbar_history = Qbar_history,
        diff_max_history = diff_max_history,
        diff_l1_history = diff_l1_history,
        diff_l2_history = diff_l2_history,
        diff_rms_history = diff_rms_history,
        m_stop = m_stop,
    )
end
