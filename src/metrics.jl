const DUCK_LAMBDA_FLAT = 1.0
const DUCK_LAMBDA_RAMP = 2.0
const DUCK_THROUGHPUT_COST = 0.02

in_time_window(t, t_start, t_end) = t_start <= t && t <= t_end

function numerical_time_derivative(y, tgrid)
    dy = similar(y)
    dy[1] = (y[2] - y[1]) / (tgrid[2] - tgrid[1])
    dy[end] = (y[end] - y[end - 1]) / (tgrid[end] - tgrid[end - 1])
    for n in 2:(length(y) - 1)
        dy[n] = (y[n + 1] - y[n - 1]) / (tgrid[n + 1] - tgrid[n - 1])
    end
    return dy
end

"""Population mean of individual gamma_k*q_k^2/2, not a square of mean load."""
function distributed_exchange_cost_rate(type_data; tgrid = HOURGRID)
    rate = zeros(length(tgrid))
    for td in type_data
        td.spec.has_battery || continue
        hasproperty(td.sol, :grid_exchange_weight) || error("Missing household cost metadata; regenerate policies with the quadratic exchange-cost model.")
        size(td.Q_all, 2) == length(tgrid) || error("Exchange trajectories do not match the reporting grid.")
        gamma = td.sol.grid_exchange_weight
        for n in eachindex(tgrid)
            rate[n] += td.spec.share * 0.5 * gamma * mean(abs2, @view td.Q_all[:, n])
        end
    end
    return rate
end

"""Local private penalties (exchange plus battery); excludes the electricity bill."""
function distributed_local_penalty_cost_rate(type_data; household_control_weight, battery_throughput_cost, tgrid = HOURGRID)
    return distributed_battery_operating_cost_rate(type_data; household_control_weight,
        battery_throughput_cost, tgrid) + distributed_exchange_cost_rate(type_data; tgrid)
end

function distributed_battery_operating_cost_rate(
    type_data;
    household_control_weight,
    battery_throughput_cost,
    tgrid = HOURGRID,
)
    rate = zeros(length(tgrid))
    for td in type_data
        spec = td.spec
        spec.has_battery || continue
        size(td.uB_all, 2) == length(tgrid) ||
            error("Type-level control trajectories do not match the requested output grid.")
        for n in eachindex(tgrid)
            uvals = @view td.uB_all[:, n]
            rate[n] += spec.share * (
                0.5 * household_control_weight * mean(abs2, uvals) +
                battery_throughput_cost * spec.Pmax * mean(abs, uvals)
            )
        end
    end
    return rate
end

function duck_curve_running_terms(t, Q, q_prev, u;
    dt,
    P = 0.0,
    q_ref = 0.0,
    lambda_flat = DUCK_LAMBDA_FLAT,
    lambda_ramp = DUCK_LAMBDA_RAMP,
    throughput_weight = DUCK_THROUGHPUT_COST,
    battery_power = P * u
)
    flatness_stress = lambda_flat * (Q - q_ref)^2
    ramp_rate = (Q - q_prev) / dt
    ramp_stress = lambda_ramp * ramp_rate^2
    throughput_stress = throughput_weight * abs(battery_power)

    return (
        flatness_stress = flatness_stress,
        ramp_stress = ramp_stress,
        throughput_stress = throughput_stress,
        battery_regularization = throughput_stress,
        total = flatness_stress + ramp_stress + throughput_stress,
    )
end

function duck_curve_stress_breakdown(Q;
    tgrid = HOURGRID,
    B = zeros(length(Q)),
    P_bess = zeros(length(Q)),
    P_capacity = 0.0,
    q_ref = mean(Q),
    lambda_flat = DUCK_LAMBDA_FLAT,
    lambda_ramp = DUCK_LAMBDA_RAMP,
    throughput_weight = DUCK_THROUGHPUT_COST
)
    flatness_cost = 0.0
    ramp_cost = 0.0
    throughput_cost = 0.0
    for n in 1:(length(tgrid) - 1)
        dt_next = tgrid[n + 1] - tgrid[n]
        dt_ramp = n == 1 ? dt_next : tgrid[n] - tgrid[n - 1]
        q_prev = n == 1 ? Q[n] : Q[n - 1]
        u = P_capacity > 0.0 ? P_bess[n] / P_capacity : 0.0
        terms = duck_curve_running_terms(
            tgrid[n],
            Q[n],
            q_prev,
            u;
            dt = dt_ramp,
            P = P_capacity,
            q_ref = q_ref,
            lambda_flat = lambda_flat,
            lambda_ramp = lambda_ramp,
            throughput_weight = throughput_weight,
            battery_power = P_bess[n],
        )
        flatness_cost += terms.flatness_stress * dt_next
        ramp_cost += terms.ramp_stress * dt_next
        throughput_cost += terms.throughput_stress * dt_next
    end
    stress = flatness_cost + ramp_cost + throughput_cost
    return (
        attenuation_q_ref = q_ref,
        flatness_cost = flatness_cost,
        ramp_cost = ramp_cost,
        throughput_cost = throughput_cost,
        duck_curve_stress = stress,
        planner_objective = stress,
    )
end

function scenario_metric_row(;
    scenario_id,
    label,
    architecture,
    alpha,
    pv_target_share,
    Q,
    tgrid = HOURGRID,
    B = zeros(length(Q)),
    P_bess = zeros(length(Q)),
    price = fill(NaN, length(Q)),
    signal = fill(NaN, length(Q)),
    E_total = 0.0,
    P_total = 0.0,
    attenuation_q_ref = mean(Q)
)
    dt = tgrid[2] - tgrid[1]
    mid_idx = findall(t -> 10.0 <= t <= 15.0, tgrid)
    eve_idx = findall(t -> 18.0 <= t <= 22.0, tgrid)
    ramp_idx = findall(t -> 15.0 <= t <= 20.5, tgrid)
    ramp = numerical_time_derivative(Q, tgrid)
    costs = duck_curve_stress_breakdown(
        Q;
        tgrid = tgrid,
        B = B,
        P_bess = P_bess,
        P_capacity = P_total,
        q_ref = attenuation_q_ref,
    )
    throughput = sum(abs.(P_bess)) * dt

    return (
        scenario_id = scenario_id,
        label = label,
        architecture = architecture,
        alpha = alpha,
        pv_target_share = pv_target_share,
        aggregate_E_kwh_per_household = E_total,
        aggregate_P_kw_per_household = P_total,
        midday_net_load_min = minimum(Q[mid_idx]),
        midday_net_load_min_hour = tgrid[mid_idx[argmin(Q[mid_idx])]],
        midday_export_kwh_per_household = sum(max.(-Q[mid_idx], 0.0)) * dt,
        negative_net_load_energy = sum(max.(-Q, 0.0)) * dt,
        evening_peak = maximum(Q[eve_idx]),
        evening_peak_hour = tgrid[eve_idx[argmax(Q[eve_idx])]],
        evening_ramp_size = maximum(Q[ramp_idx]) - minimum(Q[ramp_idx]),
        max_positive_ramp = maximum(max.(ramp[ramp_idx], 0.0)),
        mean_positive_ramp = mean(max.(ramp[ramp_idx], 0.0)),
        duck_curve_stress = costs.duck_curve_stress,
        attenuation_q_ref = costs.attenuation_q_ref,
        flatness_stress = costs.flatness_cost,
        ramp_stress = costs.ramp_cost,
        throughput_stress = costs.throughput_cost,
        battery_throughput = throughput,
        equivalent_cycles = E_total > 0.0 ? throughput / (2.0 * E_total) : 0.0,
        mean_soc = mean(B),
        final_soc = B[end],
        mean_price = all(isnan, price) ? NaN : mean(skipmissing(price)),
        mean_signal = all(isnan, signal) ? NaN : mean(skipmissing(signal)),
    )
end

function add_recovery_metrics(rows)
    baseline_idx = findfirst(row -> row.architecture == "baseline", rows)
    baseline_idx === nothing && error("No baseline row found.")
    baseline_stress = rows[baseline_idx].duck_curve_stress

    out = Any[]
    for row in rows
        improvement = baseline_stress - row.duck_curve_stress
        planner_idx = findfirst(
            candidate -> candidate.architecture == "planner" &&
                         !isnan(candidate.alpha) &&
                         isapprox(candidate.alpha, row.alpha; atol = 1e-9),
            rows,
        )
        recovery = NaN
        if planner_idx !== nothing
            denom = baseline_stress - rows[planner_idx].duck_curve_stress
            recovery = abs(denom) > 1e-12 ? improvement / denom : NaN
        end
        push!(out, merge(row, (
            duck_stress_improvement = improvement,
            duck_stress_recovery = recovery,
        )))
    end
    return out
end
