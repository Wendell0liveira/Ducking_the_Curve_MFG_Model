function interp_on_grid(vals, x, grid)
    if x <= grid[1]
        return vals[1]
    elseif x >= grid[end]
        return vals[end]
    end
    i = searchsortedlast(grid, x)
    i = min(i, length(grid) - 1)
    x0 = grid[i]
    x1 = grid[i + 1]
    w = (x - x0) / (x1 - x0)
    return (1.0 - w) * vals[i] + w * vals[i + 1]
end

function format_elapsed_hms(seconds)
    total_seconds = max(0, round(Int, seconds))
    hours, remainder = divrem(total_seconds, 3600)
    minutes, secs = divrem(remainder, 60)
    return @sprintf("%02d:%02d:%02d", hours, minutes, secs)
end

function make_grid(;
    Nb,
    Nd,
    Nt,
    Bmin = 0.0,
    Bmax,
    dmin = D0_DIST_MIN,
    dmax = D0_DIST_MAX
)
    bgrid = collect(range(Bmin, Bmax, length = Nb))
    dgrid = collect(range(dmin, dmax, length = Nd))
    tgrid = collect(range(0.0, T_HOURS, length = Nt))
    return (
        Nb = Nb,
        Nd = Nd,
        Nt = Nt,
        Bmin = Bmin,
        Bmax = Bmax,
        dmin = dmin,
        dmax = dmax,
        bgrid = bgrid,
        dgrid = dgrid,
        tgrid = tgrid,
        db = (Bmax - Bmin) / (Nb - 1),
        dd = (dmax - dmin) / (Nd - 1),
        dt = T_HOURS / (Nt - 1),
    )
end

@inline function interp2_box(V, bq, dq, grid)
    bq = clamp(bq, grid.Bmin, grid.Bmax)
    dq = clamp(dq, grid.dmin, grid.dmax)

    xb = (bq - grid.Bmin) / grid.db
    xd = (dq - grid.dmin) / grid.dd

    i0 = clamp(floor(Int, xb) + 1, 1, grid.Nb - 1)
    j0 = clamp(floor(Int, xd) + 1, 1, grid.Nd - 1)

    wb = clamp(xb - (i0 - 1), 0.0, 1.0)
    wd = clamp(xd - (j0 - 1), 0.0, 1.0)

    return (
        (1.0 - wb) * (1.0 - wd) * V[i0, j0] +
        wb * (1.0 - wd) * V[i0 + 1, j0] +
        (1.0 - wb) * wd * V[i0, j0 + 1] +
        wb * wd * V[i0 + 1, j0 + 1]
    )
end

function interp_feedback_time_space(u_grid, hour, B, D, tgrid, grid)
    if hour <= tgrid[1]
        return interp2_box(@view(u_grid[:, :, 1]), B, D, grid)
    elseif hour >= tgrid[end]
        return interp2_box(@view(u_grid[:, :, end]), B, D, grid)
    end

    n0 = searchsortedlast(tgrid, hour)
    n1 = min(n0 + 1, length(tgrid))
    tau = (hour - tgrid[n0]) / (tgrid[n1] - tgrid[n0])

    u0 = interp2_box(@view(u_grid[:, :, n0]), B, D, grid)
    u1 = interp2_box(@view(u_grid[:, :, n1]), B, D, grid)
    return (1.0 - tau) * u0 + tau * u1
end

@inline function interp2_box_fast(V, bq, dq, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
    bqc = ifelse(bq < Bmin, Bmin, ifelse(bq > Bmax, Bmax, bq))
    dqc = ifelse(dq < dmin, dmin, ifelse(dq > dmax, dmax, dq))

    xb = (bqc - Bmin) / db
    xd = (dqc - dmin) / dd

    i0 = clamp(floor(Int, xb) + 1, 1, Nb - 1)
    j0 = clamp(floor(Int, xd) + 1, 1, Nd - 1)

    wb = xb - (i0 - 1)
    wd = xd - (j0 - 1)
    wb = ifelse(wb < 0.0, 0.0, ifelse(wb > 1.0, 1.0, wb))
    wd = ifelse(wd < 0.0, 0.0, ifelse(wd > 1.0, 1.0, wd))

    return (
        (1.0 - wb) * (1.0 - wd) * V[i0, j0] +
        wb * (1.0 - wd) * V[i0 + 1, j0] +
        (1.0 - wb) * wd * V[i0, j0 + 1] +
        wb * wd * V[i0 + 1, j0 + 1]
    )
end

@inline function sl_objective_u_fast(
    V, u, B, D, D_plus, D_minus, r, g_now,
    dt, control_sign, Pmax, beta, throughput_cost, gamma,
    Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd
)
    commanded_power = control_sign * Pmax * u
    B_next = clamp(B + dt * commanded_power, Bmin, Bmax)
    power_from_battery = (B_next - B) / dt

    V_plus = interp2_box_fast(V, B_next, D_plus, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
    V_minus = interp2_box_fast(V, B_next, D_minus, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
    V_expect = 0.5 * (V_plus + V_minus)

    Q = D - g_now + power_from_battery
    running_cost = household_running_cost(r, Q, u, Pmax, beta, throughput_cost, gamma)
    return dt * running_cost + V_expect
end

@inline function golden_search_sl_local_fast(
    V, B, D, D_plus, D_minus, r, g_now,
    umin_loc, umax_loc, golden_tol, golden_maxiter,
    dt, control_sign, Pmax, beta, throughput_cost, gamma,
    Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd
)
    if umax_loc <= umin_loc
        u = 0.5 * (umin_loc + umax_loc)
        val = sl_objective_u_fast(
            V, u, B, D, D_plus, D_minus, r, g_now,
            dt, control_sign, Pmax, beta, throughput_cost, gamma,
            Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd,
        )
        return u, val
    end

    phi = 0.6180339887498949
    a = umin_loc
    b = umax_loc
    c = b - phi * (b - a)
    d = a + phi * (b - a)

    fc = sl_objective_u_fast(V, c, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
    fd = sl_objective_u_fast(V, d, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)

    iter = 0
    while abs(b - a) > golden_tol && iter < golden_maxiter
        if fc < fd
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = sl_objective_u_fast(V, c, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
        else
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = sl_objective_u_fast(V, d, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
        end
        iter += 1
    end

    u_best = 0.5 * (a + b)
    val_best = sl_objective_u_fast(V, u_best, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
    for candidate in (umin_loc, umax_loc, clamp(0.0, umin_loc, umax_loc))
        value = sl_objective_u_fast(V, candidate, B, D, D_plus, D_minus, r, g_now, dt, control_sign, Pmax, beta, throughput_cost, gamma, Bmin, Bmax, dmin, dmax, db, dd, Nb, Nd)
        if value < val_best
            u_best = candidate; val_best = value
        end
    end
    return u_best, val_best
end

function make_no_battery_solution(r_path, spec; tgrid=HOURGRID)
    feedback(hour, B, D) = 0.0
    return (
        name = "No-battery policy",
        grid_exchange_weight = 0.0,
        household_cost_version = "exchange_only_v2",
        V = zeros(1, 1),
        uB = zeros(1, 1, length(tgrid)),
        bgrid = [spec.Bmin],
        dgrid = [D0_DIST_MIN],
        tgrid = tgrid,
        grid = (Bmin = spec.Bmin, Bmax = spec.Bmax, dmin = D0_DIST_MIN, dmax = D0_DIST_MAX),
        feedback = feedback,
        price = copy(r_path),
        runtime = 0.0,
        max_abs_u = 0.0,
    )
end

"""Exact minimum of the discrete Bellman objective on every reachable SOC segment.

The interpolated continuation value is affine on each segment. With the
quadratic exchange/control costs and absolute throughput cost, its minimizer
is a clipped soft threshold. Searching all reachable segments is global even
when the tabulated continuation value is not convex.
"""
@inline function segment_control_minimum(W,j,B,D,r,g,dt,P,beta,wear,gamma,Bmin,Bmax,db,Nb,control_sign)
    lower=max(-P,(Bmin-B)/dt);upper=min(P,(Bmax-B)/dt)
    first=clamp(floor(Int,(B+dt*lower-Bmin)/db)+1,1,Nb-1)
    last=clamp(floor(Int,(B+dt*upper-Bmin)/db)+1,1,Nb-1)
    curvature=beta/P^2+gamma;best=Inf;bestu=0.0
    for l in first:last
        left=Bmin+(l-1)*db
        lo=max(lower,(left-B)/dt);hi=min(upper,(left+db-B)/dt)
        lo>hi && continue
        slope=(W[l+1,j]-W[l,j])/db
        linear=r+gamma*(D-g)+slope
        z=clamp(-sign(linear)*max(abs(linear)-wear,0.0)/curvature,lo,hi)
        u=z/(control_sign*P);q=D-g+z
        value=dt*household_running_cost(r,q,u,P,beta,wear,gamma)+W[l,j]+slope*(B+dt*z-left)
        if value<best;best=value;bestu=u;end
    end
    return bestu,best
end

function solve_HJB_type_given_price(
    r_path,
    spec,
    cal::Calibration;
    Nb = 141,
    Nd = 141,
    Nt = 1001,
    price_grid = HOURGRID,
    price_mode = :nodes,
    dmin = D0_DIST_MIN,
    dmax = D0_DIST_MAX,
    battery_control_weight = HOUSEHOLD_CONTROL_WEIGHT,
    battery_throughput_cost = BATTERY_THROUGHPUT_COST,
    household_exchange_scale = HOUSEHOLD_EXCHANGE_SCALE,
    exchange_penalty_ratio = HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
    golden_tol = 1e-6,
    golden_maxiter = 50,
    control_solver = :segments
)
    if !spec.has_battery || spec.Pmax <= 0.0 || spec.Bmax <= spec.Bmin
        times=collect(range(0,T_HOURS;length=Nt))
        vals=project_price_to_grid(r_path,price_grid,times,price_mode)
        return make_no_battery_solution(vals,spec;tgrid=times)
    end

    grid = make_grid(; Nb = Nb, Nd = Nd, Nt = Nt, Bmin = spec.Bmin, Bmax = spec.Bmax, dmin = dmin, dmax = dmax)

    Nb_loc = Int(grid.Nb)
    Nd_loc = Int(grid.Nd)
    Nt_loc = Int(grid.Nt)
    Bmin_loc = Float64(grid.Bmin)
    Bmax_loc = Float64(grid.Bmax)
    dmin_loc = Float64(grid.dmin)
    dmax_loc = Float64(grid.dmax)
    db_loc = Float64(grid.db)
    dd_loc = Float64(grid.dd)
    dt_loc = Float64(grid.dt)
    sqrt_dt = sqrt(dt_loc)

    control_sign_loc = Float64(CONTROL_SIGN)
    Pmax_loc = Float64(spec.Pmax)
    beta_loc = Float64(battery_control_weight)
    isfinite(beta_loc) && beta_loc >= 0 || throw(ArgumentError("Household control weight must be finite and nonnegative."))
    throughput_cost_loc = Float64(battery_throughput_cost)
    gamma_loc = household_exchange_weight(spec, household_exchange_scale; exchange_penalty_ratio)
    beta_loc / Pmax_loc^2 + gamma_loc > 0 || throw(ArgumentError("Household Bellman solver requires positive exchange or command curvature."))
    sigmaD_loc = Float64(SIGMA_D)
    u_min_loc_global = Float64(U_MIN)
    u_max_loc_global = Float64(U_MAX)

    bgrid = grid.bgrid
    dgrid = grid.dgrid
    tgrid = grid.tgrid

    r_vals = project_price_to_grid(r_path,price_grid,tgrid,price_mode)
    a_vals = [aL(cal, t) for t in tgrid]
    g_vals = [g_type(cal, t, spec) for t in tgrid]

    V = zeros(Nb_loc, Nd_loc)
    V_new = similar(V)
    control_solver in (:segments,:golden) || error("Unknown household control solver")
    abs(control_sign_loc)==1 || error("Control sign must be +1 or -1")
    uB_star = zeros(Float64, Nb_loc, Nd_loc, Nt_loc)
    expected_value = similar(V)
    Nstates = Nb_loc * Nd_loc

    runtime = @elapsed begin
        for n in (Nt_loc - 1):-1:1
            r = r_vals[n]
            aD = a_vals[n]
            g_now = g_vals[n]
            shock = sigmaD_loc * sqrt_dt
            drift = (aD - 0.5 * sigmaD_loc^2) * dt_loc
            V_read = V
            V_write = V_new

            if control_solver==:segments
                Threads.@threads for j in 1:Nd_loc
                    D=dgrid[j]
                    xp=clamp((D*exp(drift+shock)-dmin_loc)/dd_loc,0.0,Nd_loc-1.0)
                    xm=clamp((D*exp(drift-shock)-dmin_loc)/dd_loc,0.0,Nd_loc-1.0)
                    jp=clamp(floor(Int,xp)+1,1,Nd_loc-1);jm=clamp(floor(Int,xm)+1,1,Nd_loc-1)
                    wp=xp-(jp-1);wm=xm-(jm-1)
                    for i in 1:Nb_loc
                        expected_value[i,j]=.5*((1-wp)*V_read[i,jp]+wp*V_read[i,jp+1]+(1-wm)*V_read[i,jm]+wm*V_read[i,jm+1])
                    end
                end
            end

            Threads.@threads for idx in 1:Nstates
                i = ((idx - 1) % Nb_loc) + 1
                j = div(idx - 1, Nb_loc) + 1

                B = bgrid[i]
                D = dgrid[j]
                D_plus = D * exp(drift + shock)
                D_minus = D * exp(drift - shock)

                u_best, val_best = if control_solver==:segments
                    segment_control_minimum(expected_value,j,B,D,r,g_now,dt_loc,Pmax_loc,beta_loc,
                        throughput_cost_loc,gamma_loc,Bmin_loc,Bmax_loc,db_loc,Nb_loc,control_sign_loc)
                else
                    golden_search_sl_local_fast(
                    V_read, B, D, D_plus, D_minus, r, g_now,
                    max(u_min_loc_global, (Bmin_loc-B)/(dt_loc*Pmax_loc)),
                    min(u_max_loc_global, (Bmax_loc-B)/(dt_loc*Pmax_loc)), golden_tol, golden_maxiter,
                    dt_loc, control_sign_loc, Pmax_loc, beta_loc, throughput_cost_loc, gamma_loc,
                    Bmin_loc, Bmax_loc, dmin_loc, dmax_loc, db_loc, dd_loc, Nb_loc, Nd_loc,
                    )
                end

                V_write[i, j] = val_best
                uB_star[i, j, n] = u_best
            end

            V = V_write
            V_new = V_read
        end
        uB_star[:, :, end] .= @view(uB_star[:, :, end - 1])
    end

    function feedback(hour, B, D)
        if price_mode == :intervals
            n = clamp(searchsortedlast(grid.tgrid, hour), 1, Nt_loc-1)
            return interp2_box(@view(uB_star[:, :, n]), B, D, grid)
        end
        return interp_feedback_time_space(uB_star, hour, B, D, grid.tgrid, grid)
    end

    return (
        name = "Type SL HJB: $(spec.short_label)",
        grid_exchange_weight = gamma_loc,
        exchange_penalty_ratio = exchange_penalty_ratio,
        household_control_weight = beta_loc,
        household_exchange_scale = household_exchange_scale,
        household_cost_version = beta_loc == 0 ? "exchange_only_v2" : "quadratic_exchange_command_v1",
        control_solver = control_solver,
        V = V,
        uB = uB_star,
        bgrid = grid.bgrid,
        dgrid = grid.dgrid,
        tgrid = grid.tgrid,
        grid = grid,
        feedback = feedback,
        price = copy(r_vals),
        price_mode = price_mode,
        runtime = runtime,
        max_abs_u = maximum(abs, uB_star),
    )
end

function solve_type_policies_for_price(
    r_current,
    type_specs,
    cal::Calibration;
    Nb = 141,
    Nd = 141,
    Nt = 1001,
    price_grid = HOURGRID,
    price_mode = :nodes,
    battery_control_weight = HOUSEHOLD_CONTROL_WEIGHT,
    battery_throughput_cost = BATTERY_THROUGHPUT_COST,
    household_exchange_scale = HOUSEHOLD_EXCHANGE_SCALE,
    exchange_penalty_ratio = HOUSEHOLD_EXCHANGE_PENALTY_RATIO,
    golden_tol = 1e-6,
    golden_maxiter = 50,
    control_solver = :segments
)
    solutions = Any[]
    ntypes = length(type_specs)
    for (k, spec) in enumerate(type_specs)
        solve_started = time()
        effective_Nb = spec.has_battery ? Nb : 2
        println(
            "[HJB $(k)/$(ntypes)] starting $(spec.short_label), " *
            "grid=$(effective_Nb)x$(Nd)x$(Nt)",
        )
        flush(stdout)
        solution = solve_HJB_type_given_price(
            r_current,
            spec,
            cal;
            Nb = effective_Nb,
            Nd = Nd,
            Nt = Nt,
            price_grid = price_grid,
            price_mode = price_mode,
            battery_control_weight = battery_control_weight,
            battery_throughput_cost = battery_throughput_cost,
            household_exchange_scale = household_exchange_scale,
            exchange_penalty_ratio = exchange_penalty_ratio,
            golden_tol = golden_tol,
            golden_maxiter = golden_maxiter,
            control_solver = control_solver,
        )
        push!(solutions, solution)
        println(
            "[HJB $(k)/$(ntypes)] finished $(spec.short_label), " *
            "elapsed=$(format_elapsed_hms(time() - solve_started))",
        )
        flush(stdout)
        GC.gc()
    end
    return solutions
end
