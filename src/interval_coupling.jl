"""Exact overlap of two interval partitions; price projection is its weighted adjoint.

Household q is constant on each HJB time step. M*q averages that step function
on the operator intervals. adjoint*p is the price averaged on each HJB step.
Thus sum(dt_h .* q .* (adjoint*p)) == sum(dt_o .* (M*q) .* p).
"""
function interval_coupling(household_edges, operator_edges)
    h = Float64.(household_edges); o = Float64.(operator_edges)
    all(diff(h) .> 0) && all(diff(o) .> 0) || error("Time edges must increase.")
    isapprox(h[1],o[1];atol=1e-12) && isapprox(h[end],o[end];atol=1e-12) ||
        error("Household and operator grids must cover the same horizon.")
    overlap = [max(0.0,min(o[i+1],h[j+1])-max(o[i],h[j]))
               for i in 1:length(o)-1, j in 1:length(h)-1]
    dh=diff(h); do_=diff(o)
    return (average=overlap ./ do_, adjoint=transpose(overlap) ./ dh,
            household_dt=dh, operator_dt=do_)
end

function project_price_to_grid(r_path,price_grid,tgrid,price_mode)
    all(diff(price_grid) .> 0) || error("price_grid must be strictly increasing.")
    if price_mode == :intervals
        length(r_path)+1==length(price_grid) || error("Interval prices need one more edge than values.")
        vals=interval_coupling(tgrid,price_grid).adjoint*r_path
        return vcat(vals,vals[end])
    elseif price_mode == :nodes
        length(r_path)==length(price_grid) || error("Price values and price_grid must have the same length.")
        return [interp_on_grid(r_path,t,price_grid) for t in tgrid]
    end
    error("Unknown price_mode: $price_mode")
end
