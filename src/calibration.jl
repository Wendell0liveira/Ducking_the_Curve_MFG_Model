const T_HOURS = 24.0
const HOURGRID = collect(range(0.0, T_HOURS, length = 145))

const DEMAND_LEVEL_SCALE = 1.1097861273910101
const PPH_RHO0_KW = 0.12401 * DEMAND_LEVEL_SCALE
const LOG_L0_MU_RAW = -1.9693731569383421
const LOG_L0_SIGMA = 0.5807636963970636
const LOG_L0_MU = LOG_L0_MU_RAW + log(DEMAND_LEVEL_SCALE)
const L0 = 0.139436770148973 * DEMAND_LEVEL_SCALE
const L0_MEAN = 0.16605751663044496 * DEMAND_LEVEL_SCALE
const L0_P10 = 0.0665915165821263 * DEMAND_LEVEL_SCALE
const L0_P90 = 0.2956249295728799 * DEMAND_LEVEL_SCALE
const SIGMA_D = 0.16626485568760613

const PV_ADOPTION_SHARE = 0.0362836702330571
const PV_OWNER_SHARE_SMALL = 0.3481
const PV_OWNER_SHARE_MEDIUM = 0.3866
const PV_OWNER_SHARE_LARGE = 0.2653

const SMALL_PV_CAPACITY_KWP = 2.9946
const MEDIUM_PV_CAPACITY_KWP = 5.2089
const LARGE_PV_CAPACITY_KWP = 11.9278

const CONTROL_SIGN = 1.0
const U_MIN = -1.0
const U_MAX = 1.0
const BETA = 0.16 # central-storage quadratic weight
const HOUSEHOLD_CONTROL_WEIGHT = 0.0
const HOUSEHOLD_EXCHANGE_SCALE = 0.112
const BATTERY_THROUGHPUT_COST = 0.003
const HOUSEHOLD_EXCHANGE_PENALTY_RATIO = 1.0 # multiplier on the independently calibrated exchange scale
const XI_DEFAULT = 0.15

const D0_DIST_MIN = 0.01
const D0_DIST_MAX = 1.20

struct Calibration
    pph_hours::Vector{Float64}
    pph_kw::Vector{Float64}
    pph_slopes::Vector{Float64}
    solar_hours::Vector{Float64}
    gbar_kw_per_kwp::Vector{Float64}
    gbar_slopes::Vector{Float64}
    pph_path::String
    solar_path::String
end

function pchip_slopes(x, y)
    n = length(x)
    n == length(y) || error("x and y must have the same length")
    n >= 2 || error("PCHIP needs at least two points")

    h = diff(x)
    delta = diff(y) ./ h
    d = zeros(n)

    if n == 2
        d[1] = delta[1]
        d[2] = delta[1]
        return d
    end

    for k in 2:(n - 1)
        if delta[k - 1] * delta[k] > 0.0
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        else
            d[k] = 0.0
        end
    end

    d[1] = ((2.0 * h[1] + h[2]) * delta[1] - h[1] * delta[2]) / (h[1] + h[2])
    if sign(d[1]) != sign(delta[1])
        d[1] = 0.0
    elseif sign(delta[1]) != sign(delta[2]) && abs(d[1]) > abs(3.0 * delta[1])
        d[1] = 3.0 * delta[1]
    end

    d[n] = ((2.0 * h[end] + h[end - 1]) * delta[end] - h[end] * delta[end - 1]) /
           (h[end] + h[end - 1])
    if sign(d[n]) != sign(delta[end])
        d[n] = 0.0
    elseif sign(delta[end]) != sign(delta[end - 1]) && abs(d[n]) > abs(3.0 * delta[end])
        d[n] = 3.0 * delta[end]
    end

    return d
end

function pchip_eval(x, y, d, tq)
    t = clamp(tq, x[1], x[end])
    k = searchsortedlast(x, t)
    k = clamp(k, 1, length(x) - 1)

    h = x[k + 1] - x[k]
    s = (t - x[k]) / h

    h00 = 2.0 * s^3 - 3.0 * s^2 + 1.0
    h10 = s^3 - 2.0 * s^2 + s
    h01 = -2.0 * s^3 + 3.0 * s^2
    h11 = s^3 - s^2

    return h00 * y[k] + h10 * h * d[k] + h01 * y[k + 1] + h11 * h * d[k + 1]
end

function pchip_derivative(x, y, d, tq)
    t = clamp(tq, x[1], x[end])
    k = searchsortedlast(x, t)
    k = clamp(k, 1, length(x) - 1)

    h = x[k + 1] - x[k]
    s = (t - x[k]) / h

    return (
        (6.0 * s^2 - 6.0 * s) * y[k] +
        (3.0 * s^2 - 4.0 * s + 1.0) * h * d[k] +
        (-6.0 * s^2 + 6.0 * s) * y[k + 1] +
        (3.0 * s^2 - 2.0 * s) * h * d[k + 1]
    ) / h
end

function load_calibration(; data_root = input_data_root())
    pph_path = joinpath(data_root, "raw", "pph", "pph_2019_powerbi_main_demand_curve.csv")
    solar_path = joinpath(data_root, "processed", "solar", "pvgis_rio_model_ready_gbar_hourly_reference.csv")
    isfile(pph_path) || error("Missing PPH load-shape CSV: $(pph_path)")
    isfile(solar_path) || error("Missing PVGIS gbar CSV: $(solar_path)")

    pph_kw_24 = numeric_column_from_csv(pph_path, "total_kw_per_residence") .* DEMAND_LEVEL_SCALE
    pph_hours = collect(0.0:24.0)
    pph_kw = vcat(pph_kw_24, pph_kw_24[1])
    pph_slopes = pchip_slopes(pph_hours, pph_kw)

    solar_hours_24, gbar_kwp_24 = numeric_columns_from_csv(
        solar_path,
        ["hour", "gbar_kw_per_kwp_hourly_mean"],
    )
    solar_hours = vcat(solar_hours_24, 24.0)
    gbar_kwp = vcat(gbar_kwp_24, gbar_kwp_24[1])
    gbar_slopes = pchip_slopes(solar_hours, gbar_kwp)

    return Calibration(
        Float64.(pph_hours),
        Float64.(pph_kw),
        Float64.(pph_slopes),
        Float64.(solar_hours),
        Float64.(gbar_kwp),
        Float64.(gbar_slopes),
        String(pph_path),
        String(solar_path),
    )
end

rho(cal::Calibration, hour) =
    max(1e-8, pchip_eval(cal.pph_hours, cal.pph_kw, cal.pph_slopes, hour))

rho_prime(cal::Calibration, hour) =
    pchip_derivative(cal.pph_hours, cal.pph_kw, cal.pph_slopes, hour)

aL(cal::Calibration, hour) = rho_prime(cal, hour) / rho(cal, hour)

gbar(cal::Calibration, hour) =
    max(0.0, pchip_eval(cal.solar_hours, cal.gbar_kw_per_kwp, cal.gbar_slopes, hour))

const WHITE_TARIFF_OFFPEAK_PRICE = 0.45
const WHITE_TARIFF_INTERMEDIATE_PRICE = 0.70
const WHITE_TARIFF_PEAK_PRICE = 1.00
const WHITE_TARIFF_INTERMEDIATE_MORNING_START = 17.0
const WHITE_TARIFF_PEAK_START = 18.0
const WHITE_TARIFF_PEAK_END = 21.0
const WHITE_TARIFF_INTERMEDIATE_EVENING_END = 22.0

function white_tariff_price(hour)
    h = mod(hour, 24.0)
    if WHITE_TARIFF_PEAK_START <= h < WHITE_TARIFF_PEAK_END
        return WHITE_TARIFF_PEAK_PRICE
    elseif WHITE_TARIFF_INTERMEDIATE_MORNING_START <= h < WHITE_TARIFF_PEAK_START ||
           WHITE_TARIFF_PEAK_END <= h < WHITE_TARIFF_INTERMEDIATE_EVENING_END
        return WHITE_TARIFF_INTERMEDIATE_PRICE
    else
        return WHITE_TARIFF_OFFPEAK_PRICE
    end
end

function r_base_path(cal::Calibration, tgrid = HOURGRID)
    return [white_tariff_price(t) for t in tgrid]
end

function pv_shares_for_target(pv_target_share)
    0.0 <= pv_target_share < 1.0 || error("pv_target_share must be in [0, 1).")
    return (
        no = 1.0 - pv_target_share,
        small = pv_target_share * PV_OWNER_SHARE_SMALL,
        medium = pv_target_share * PV_OWNER_SHARE_MEDIUM,
        large = pv_target_share * PV_OWNER_SHARE_LARGE,
        total = pv_target_share,
    )
end

function expected_load_profile(cal::Calibration, tgrid = HOURGRID)
    return L0_MEAN .* ([rho(cal, t) for t in tgrid] ./ rho(cal, 0.0))
end

function expected_pv_profile(cal::Calibration; pv_target_share, tgrid = HOURGRID)
    s = pv_shares_for_target(pv_target_share)
    mean_kwp_per_household =
        s.small * SMALL_PV_CAPACITY_KWP +
        s.medium * MEDIUM_PV_CAPACITY_KWP +
        s.large * LARGE_PV_CAPACITY_KWP
    return mean_kwp_per_household .* [gbar(cal, t) for t in tgrid]
end

function deterministic_aggregate_case(cal::Calibration; pv_target_share = 0.25, tgrid = HOURGRID)
    demand = expected_load_profile(cal, tgrid)
    pv = expected_pv_profile(cal; pv_target_share = pv_target_share, tgrid = tgrid)
    return (
        tgrid = collect(tgrid),
        pv_target_share = pv_target_share,
        demand = demand,
        pv = pv,
        A = demand .- pv,
        r0 = r_base_path(cal, tgrid),
    )
end

function gbm_step_demand(cal::Calibration, D, hour, dt, z)
    return max(0.0, D * exp((aL(cal, hour) - 0.5 * SIGMA_D^2) * dt + SIGMA_D * sqrt(dt) * z))
end
