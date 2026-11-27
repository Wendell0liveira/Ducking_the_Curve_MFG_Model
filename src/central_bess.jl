function interp1_linear(vals, x, grid)
    if x <= grid[1]
        return vals[1]
    elseif x >= grid[end]
        return vals[end]
    end
    i = searchsortedlast(grid, x)
    i = clamp(i, 1, length(grid) - 1)
    x0 = grid[i]
    x1 = grid[i + 1]
    w = (x - x0) / (x1 - x0)
    return (1.0 - w) * vals[i] + w * vals[i + 1]
end

function nearest_grid_index(grid, x)
    i = searchsortedfirst(grid, x)
    if i <= 1
        return 1
    elseif i > length(grid)
        return length(grid)
    else
        return abs(grid[i] - x) <= abs(grid[i - 1] - x) ? i : i - 1
    end
end

@inline function interp1_terminal_feasible(V, n, prev_idx, x, grid; atol = 1e-12)
    if x <= grid[1] + atol
        return V[n, 1, prev_idx]
    elseif x >= grid[end] - atol
        return V[n, end, prev_idx]
    end

    i = clamp(searchsortedlast(grid, x), 1, length(grid) - 1)
    if abs(x - grid[i]) <= atol
        return V[n, i, prev_idx]
    elseif abs(x - grid[i + 1]) <= atol
        return V[n, i + 1, prev_idx]
    end

    v0 = V[n, i, prev_idx]
    v1 = V[n, i + 1, prev_idx]
    (!isfinite(v0) || !isfinite(v1)) && return Inf
    w = (x - grid[i]) / (grid[i + 1] - grid[i])
    return (1.0 - w) * v0 + w * v1
end

function bess_next_state(b, u, dt; E, P)
    return clamp(b + P * u * dt, 0.0, E)
end

function bess_realized_power(b, u, dt; E, P)
    return (bess_next_state(b, u, dt; E = E, P = P) - b) / dt
end

function bess_running_cost(A, r0, u; battery_power, P, xi = XI_DEFAULT, control_weight = BETA, throughput_cost = 0.0)
    Q = A + battery_power
    bill_cost = (r0 + xi * Q) * Q
    operating_cost = 0.5 * control_weight * u^2 + throughput_cost * P * abs(u)
    return bill_cost + operating_cost
end

function solve_central_bess_hjb(case;
    E,
    P,
    Nb = 401,
    Nu = 401,
    xi = XI_DEFAULT,
    control_weight = BETA,
    throughput_cost = 0.0
)
    tgrid = case.tgrid
    A = case.A
    r0 = case.r0
    Nt = length(tgrid)
    bgrid = collect(range(0.0, E, length = Nb))
    ugrid = collect(range(-1.0, 1.0, length = Nu))

    V = zeros(Nt, Nb)
    policy = zeros(Nt, Nb)

    for n in (Nt - 1):-1:1
        dt = tgrid[n + 1] - tgrid[n]
        next_values = @view V[n + 1, :]

        for j in 1:Nb
            b = bgrid[j]

            best_val = Inf
            best_u = 0.0

            for u0 in ugrid
                b_next = bess_next_state(b, u0, dt; E = E, P = P)
                battery_power = (b_next - b) / dt
                running = bess_running_cost(
                    A[n],
                    r0[n],
                    u0;
                    battery_power = battery_power,
                    P = P,
                    xi = xi,
                    control_weight = control_weight,
                    throughput_cost = throughput_cost,
                )
                val = running * dt + interp1_linear(next_values, b_next, bgrid)
                if val < best_val
                    best_val = val
                    best_u = u0
                end
            end

            for u0 in (0.0,)
                b_next = bess_next_state(b, u0, dt; E = E, P = P)
                battery_power = (b_next - b) / dt
                running = bess_running_cost(
                    A[n],
                    r0[n],
                    u0;
                    battery_power = battery_power,
                    P = P,
                    xi = xi,
                    control_weight = control_weight,
                    throughput_cost = throughput_cost,
                )
                val = running * dt + interp1_linear(next_values, b_next, bgrid)
                if val < best_val
                    best_val = val
                    best_u = u0
                end
            end

            V[n, j] = best_val
            policy[n, j] = best_u
        end
    end

    return (
        V = V,
        policy = policy,
        bgrid = bgrid,
        ugrid = ugrid,
        E = E,
        P = P,
        xi = xi,
        control_weight = control_weight,
        throughput_cost = throughput_cost,
    )
end

function simulate_central_bess(case, sol; B0 = 0.0)
    tgrid = case.tgrid
    A = case.A
    r0 = case.r0
    Nt = length(tgrid)
    B = zeros(Nt)
    u = zeros(Nt)
    P_bess = zeros(Nt)
    Q = zeros(Nt)
    price = zeros(Nt)
    bill_running = zeros(Nt)
    operating_running = zeros(Nt)

    B[1] = clamp(B0, 0.0, sol.E)
    for n in 1:(Nt - 1)
        dt = tgrid[n + 1] - tgrid[n]
        raw_u = interp1_linear(@view(sol.policy[n, :]), B[n], sol.bgrid)
        u[n] = clamp(raw_u, -1.0, 1.0)
        B[n + 1] = bess_next_state(B[n], u[n], dt; E = sol.E, P = sol.P)
        P_bess[n] = (B[n + 1] - B[n]) / dt

        Q[n] = A[n] + P_bess[n]
        price[n] = r0[n] + sol.xi * Q[n]
        bill_running[n] = price[n] * Q[n]
        operating_running[n] = 0.5 * sol.control_weight * u[n]^2 + sol.throughput_cost * sol.P * abs(u[n])
    end

    Q[end] = A[end]
    price[end] = r0[end] + sol.xi * Q[end]
    bill_running[end] = price[end] * Q[end]

    return (
        tgrid = tgrid,
        A = A,
        B = B,
        u = u,
        P_bess = P_bess,
        Q = Q,
        price = price,
        signal = price,
        bill_running = bill_running,
        operating_running = operating_running,
    )
end

function solve_duck_curve_bess_dp(case;
    E,
    P,
    Nb = 151,
    Nu = 151,
    q_ref = nothing,
    lambda_flat = DUCK_LAMBDA_FLAT,
    lambda_ramp = DUCK_LAMBDA_RAMP,
    throughput_weight = DUCK_THROUGHPUT_COST,
    terminal_soc_target = 0.0
)
    tgrid = case.tgrid
    A = case.A
    Nt = length(tgrid)
    q_ref_level = isnothing(q_ref) ? mean(A) : q_ref
    bgrid = collect(range(0.0, E, length = Nb))
    ugrid = collect(range(-1.0, 1.0, length = Nu))
    pgrid = collect(range(-P, P, length = Nu))
    terminal_target = clamp(terminal_soc_target, 0.0, E)
    terminal_idx = nearest_grid_index(bgrid, terminal_target)
    abs(bgrid[terminal_idx] - terminal_target) <= 1e-12 ||
        error("The hard terminal SOC target must lie on the battery grid.")

    V = fill(Inf, Nt, Nb, Nu)
    V[Nt, terminal_idx, :] .= 0.0
    policy = fill(NaN, Nt, Nb, Nu)
    policy[Nt, :, :] .= 0.0

    for n in (Nt - 1):-1:1
        dt_next = tgrid[n + 1] - tgrid[n]
        dt_ramp = n == 1 ? dt_next : tgrid[n] - tgrid[n - 1]
        remaining_after = tgrid[end] - tgrid[n + 1]

        Threads.@threads for prev_idx in eachindex(pgrid)
            p_prev = pgrid[prev_idx]
            q_prev = n == 1 ? A[n] + p_prev : A[n - 1] + p_prev

            for j in eachindex(bgrid)
                b = bgrid[j]
                u_target = (terminal_target - b) / (P * dt_next)
                target_candidate_valid = -1.0 <= u_target <= 1.0
                target_candidate_duplicate = target_candidate_valid &&
                    abs(ugrid[nearest_grid_index(ugrid, u_target)] - u_target) <= 1e-12
                best_val = Inf
                best_u = NaN

                for candidate_idx in 1:(length(ugrid) + 1)
                    if candidate_idx <= length(ugrid)
                        u0 = ugrid[candidate_idx]
                    else
                        target_candidate_valid || continue
                        target_candidate_duplicate && continue
                        u0 = u_target
                    end

                    b_next = bess_next_state(b, u0, dt_next; E = E, P = P)
                    abs(b_next - terminal_target) <= P * remaining_after + 1e-12 || continue
                    battery_power = (b_next - b) / dt_next
                    Q = A[n] + battery_power
                    terms = duck_curve_running_terms(
                        tgrid[n],
                        Q,
                        q_prev,
                        u0;
                        dt = dt_ramp,
                        P = P,
                        q_ref = q_ref_level,
                        lambda_flat = lambda_flat,
                        lambda_ramp = lambda_ramp,
                        throughput_weight = throughput_weight,
                        battery_power = battery_power,
                    )
                    next_power_idx = nearest_grid_index(pgrid, battery_power)
                    continuation = interp1_terminal_feasible(
                        V,
                        n + 1,
                        next_power_idx,
                        b_next,
                        bgrid,
                    )
                    isfinite(continuation) || continue
                    val = terms.total * dt_next + continuation

                    if val < best_val - 1e-12 ||
                       (abs(val - best_val) <= 1e-12 && (isnan(best_u) || abs(u0) < abs(best_u)))
                        best_val = val
                        best_u = u0
                    end
                end

                V[n, j, prev_idx] = best_val
                policy[n, j, prev_idx] = best_u
            end
        end
    end

    return (
        V = V,
        policy = policy,
        bgrid = bgrid,
        ugrid = ugrid,
        pgrid = pgrid,
        E = E,
        P = P,
        q_ref = q_ref_level,
        lambda_flat = lambda_flat,
        lambda_ramp = lambda_ramp,
        throughput_weight = throughput_weight,
        terminal_soc_target = terminal_target,
        terminal_soc_enforced = true,
    )
end

function simulate_duck_curve_bess(case, sol; B0 = 0.0, u_prev0 = 0.0)
    tgrid = case.tgrid
    A = case.A
    Nt = length(tgrid)

    B = zeros(Nt)
    u = zeros(Nt)
    P_bess = zeros(Nt)
    Q = zeros(Nt)
    duck_running = zeros(Nt)
    flatness_stress = zeros(Nt)
    ramp_stress = zeros(Nt)
    throughput_stress = zeros(Nt)

    B[1] = clamp(B0, 0.0, sol.E)
    prev_power = sol.P * clamp(u_prev0, -1.0, 1.0)

    for n in 1:(Nt - 1)
        dt_next = tgrid[n + 1] - tgrid[n]
        dt_ramp = n == 1 ? dt_next : tgrid[n] - tgrid[n - 1]
        b_idx = nearest_grid_index(sol.bgrid, B[n])
        prev_idx = nearest_grid_index(sol.pgrid, prev_power)
        raw_u = sol.policy[n, b_idx, prev_idx]
        isfinite(raw_u) || error("The simulated planner path entered a terminal-infeasible DP state at time index $(n).")
        raw_u = clamp(raw_u, -1.0, 1.0)

        b_next = bess_next_state(B[n], raw_u, dt_next; E = sol.E, P = sol.P)
        remaining_after = tgrid[end] - tgrid[n + 1]
        max_terminal_distance = sol.P * remaining_after
        if abs(b_next - sol.terminal_soc_target) > max_terminal_distance + 1e-12
            desired_next = clamp(
                b_next,
                sol.terminal_soc_target - max_terminal_distance,
                sol.terminal_soc_target + max_terminal_distance,
            )
            raw_u = clamp((desired_next - B[n]) / (sol.P * dt_next), -1.0, 1.0)
            b_next = bess_next_state(B[n], raw_u, dt_next; E = sol.E, P = sol.P)
        end

        if n == Nt - 1
            raw_u = (sol.terminal_soc_target - B[n]) / (sol.P * dt_next)
            abs(raw_u) <= 1.0 + 1e-10 ||
                error("The hard terminal SOC target is unreachable from the final pre-terminal state.")
            raw_u = clamp(raw_u, -1.0, 1.0)
            b_next = sol.terminal_soc_target
        end

        u[n] = raw_u
        B[n + 1] = b_next
        P_bess[n] = (B[n + 1] - B[n]) / dt_next
        Q[n] = A[n] + P_bess[n]

        q_prev = n == 1 ? A[n] + prev_power : A[n - 1] + prev_power
        terms = duck_curve_running_terms(
            tgrid[n],
            Q[n],
            q_prev,
            u[n];
            dt = dt_ramp,
            P = sol.P,
            q_ref = sol.q_ref,
            lambda_flat = sol.lambda_flat,
            lambda_ramp = sol.lambda_ramp,
            throughput_weight = sol.throughput_weight,
            battery_power = P_bess[n],
        )

        flatness_stress[n] = terms.flatness_stress
        ramp_stress[n] = terms.ramp_stress
        throughput_stress[n] = terms.throughput_stress
        duck_running[n] = terms.total

        prev_power = P_bess[n]
    end

    abs(B[end] - sol.terminal_soc_target) <= 1e-12 ||
        error("The simulated planner path failed the hard terminal SOC condition.")
    Q[end] = A[end]

    return (
        tgrid = tgrid,
        A = A,
        B = B,
        u = u,
        P_bess = P_bess,
        Q = Q,
        price = case.r0 .+ XI_DEFAULT .* Q,
        signal = fill(NaN, Nt),
        duck_running = duck_running,
        flatness_stress = flatness_stress,
        ramp_stress = ramp_stress,
        throughput_stress = throughput_stress,
        battery_regularization = throughput_stress,
    )
end
