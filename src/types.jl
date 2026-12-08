function split_counts_by_share(Ntotal, shares)
    weights = collect(Float64.(shares))
    weights ./= sum(weights)
    raw_counts = Ntotal .* weights
    counts = floor.(Int, raw_counts)
    remainder = Ntotal - sum(counts)
    if remainder > 0
        order = sortperm(raw_counts .- counts, rev = true)
        for k in order[1:remainder]
            counts[k] += 1
        end
    end
    return counts, weights
end

const TYPE_MEAN_DAILY_KWH_NO_SOLAR = 5.532587452388542
const TYPE_MEAN_DAILY_KWH_SMALL_PV = 10.530289219750081
const TYPE_MEAN_DAILY_KWH_MEDIUM_PV = 15.224614820715566
const TYPE_MEAN_DAILY_KWH_LARGE_PV = 23.353738632575208
const DAILY_KWH_PER_KW_L0 = 32.21400087145404

function demand_mean_kw_for_pv_capacity(Kpv)
    if Kpv <= 1e-12
        return TYPE_MEAN_DAILY_KWH_NO_SOLAR / DAILY_KWH_PER_KW_L0
    elseif isapprox(Kpv, SMALL_PV_CAPACITY_KWP; atol = 1e-3)
        return TYPE_MEAN_DAILY_KWH_SMALL_PV / DAILY_KWH_PER_KW_L0
    elseif isapprox(Kpv, MEDIUM_PV_CAPACITY_KWP; atol = 1e-3)
        return TYPE_MEAN_DAILY_KWH_MEDIUM_PV / DAILY_KWH_PER_KW_L0
    elseif isapprox(Kpv, LARGE_PV_CAPACITY_KWP; atol = 1e-3)
        return TYPE_MEAN_DAILY_KWH_LARGE_PV / DAILY_KWH_PER_KW_L0
    else
        return L0_MEAN
    end
end

function make_lognormal_D0_values(N; seed = 2025, dmin = D0_DIST_MIN, dmax = D0_DIST_MAX, mean_kw = L0_MEAN)
    rng = MersenneTwister(seed)
    mu = log(mean_kw) - 0.5 * LOG_L0_SIGMA^2
    vals = exp.(mu .+ LOG_L0_SIGMA .* randn(rng, N))
    return sort(clamp.(vals, dmin, dmax))
end

function base_agent_type(name, label, share, Kpv, Bcap, Pcap, Nsim, seed)
    demand_mean_kw = demand_mean_kw_for_pv_capacity(Kpv)
    return (
        name = String(name),
        label = String(label),
        short_label = String(label),
        share = Float64(share),
        Nsim = Int(Nsim),
        solar_kwp = Float64(Kpv),
        Bmin = 0.0,
        Bmax = Float64(Bcap),
        Pmax = Float64(Pcap),
        has_battery = Bcap > 0.0 && Pcap > 0.0,
        demand_mean_kw = demand_mean_kw,
        demand_mean_daily_kwh = demand_mean_kw * DAILY_KWH_PER_KW_L0,
        D0_values = make_lognormal_D0_values(Nsim; seed = seed, mean_kw = demand_mean_kw),
    )
end

function make_alpha_type_specs(alpha;
    pv_target_share = 0.25,
    Ntotal = 1200,
    c_rate = 0.5
)
    shares = pv_shares_for_target(pv_target_share)
    pv_rows = [
        ("small", "Small PV battery", shares.small, SMALL_PV_CAPACITY_KWP),
        ("medium", "Medium PV battery", shares.medium, MEDIUM_PV_CAPACITY_KWP),
        ("large", "Large PV battery", shares.large, LARGE_PV_CAPACITY_KWP),
    ]

    raw = Any[("no_solar", "No solar", shares.no, 0.0, 0.0, 0.0)]
    for (name, label, share, Kpv) in pv_rows
        E = alpha * Kpv
        P = c_rate * E
        push!(raw, ("$(name)_pv_batt", label, share, Kpv, E, P))
    end

    raw = [row for row in raw if row[3] > 1e-12]
    Ntotal >= length(raw) || error("Need at least one particle per positive-share type.")
    counts, weights = split_counts_by_share(Ntotal-length(raw), [row[3] for row in raw])
    counts .+= 1
    return [
        base_agent_type(row[1], row[2], weights[k], row[4], row[5], row[6], counts[k], 700 + 17 * k)
        for (k, row) in enumerate(raw)
    ]
end

function total_battery_capacity_per_household(type_specs)
    total_share = sum(spec.share for spec in type_specs)
    E = sum(((spec.share / total_share) * spec.Bmax for spec in type_specs if spec.has_battery); init = 0.0)
    P = sum(((spec.share / total_share) * spec.Pmax for spec in type_specs if spec.has_battery); init = 0.0)
    return E, P
end

function aggregate_battery_capacity_from_alpha(alpha; pv_target_share = 0.25, c_rate = 0.5)
    s = pv_shares_for_target(pv_target_share)
    E =
        s.small * alpha * SMALL_PV_CAPACITY_KWP +
        s.medium * alpha * MEDIUM_PV_CAPACITY_KWP +
        s.large * alpha * LARGE_PV_CAPACITY_KWP
    P = c_rate * E
    return (
        E_kwh_per_household = E,
        P_kw_per_household = P,
        alpha = alpha,
        c_rate = c_rate,
        pv_target_share = pv_target_share,
    )
end

g_type(cal::Calibration, hour, spec) = spec.solar_kwp * gbar(cal, hour)

battery_increment_type(u, spec) = CONTROL_SIGN * spec.Pmax * u

battery_next_type(u, B, spec, dt) =
    clamp(B + dt * battery_increment_type(u, spec), spec.Bmin, spec.Bmax)

realized_battery_power_type(u, B, spec, dt) =
    (battery_next_type(u, B, spec, dt) - B) / dt

grid_exchange_type(cal::Calibration, D, u, spec, hour, B, dt) =
    D - g_type(cal, hour, spec) + realized_battery_power_type(u, B, spec, dt)
