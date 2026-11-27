"""Household exchange penalty with an independent calibration scale.

gamma_k = ratio * exchange_scale / P_k^2. Types without batteries have gamma=0.
The exchange scale is independent of the quadratic command weight.
The penalty is on realized individual net exchange, including exports.
"""
function household_exchange_weight(spec, exchange_scale; exchange_penalty_ratio = HOUSEHOLD_EXCHANGE_PENALTY_RATIO)
    isfinite(exchange_scale) && exchange_scale >= 0 || throw(ArgumentError("Household exchange scale must be finite and nonnegative."))
    isfinite(exchange_penalty_ratio) && exchange_penalty_ratio >= 0 ||
        throw(ArgumentError("Exchange penalty ratio must be finite and nonnegative."))
    return spec.has_battery && spec.Pmax > 0 ? exchange_penalty_ratio * exchange_scale / spec.Pmax^2 : 0.0
end

@inline household_exchange_cost(q, gamma) = 0.5 * gamma * q^2

@inline function household_running_cost(r, q, u, P, beta, throughput_cost, gamma)
    return r*q + household_exchange_cost(q, gamma) + 0.5*beta*u^2 + throughput_cost*P*abs(u)
end
