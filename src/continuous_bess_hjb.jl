# Same semi-Lagrangian Bellman equation as central_bess.jl, xi=0.
# Minimize over continuous feasible control exactly on each linear-value segment.
# Controls beyond a clipped SOC boundary are dominated by the boundary-reaching
# control because beta>0 and kappa>=0; they need not be searched.
function solve_continuous_bess_hjb(case; E, P, Nb, Nu=151,
    xi=0.0, control_weight=0.16, throughput_cost=0.003)
    @assert xi == 0 && control_weight > 0 && throughput_cost >= 0
    tgrid, A, price = case.tgrid, case.A, case.r0
    bgrid = collect(range(0.0, E, length=Nb))
    V = zeros(length(tgrid), Nb)
    policy = zeros(size(V))
    for n in (length(tgrid)-1):-1:1
        dt = tgrid[n+1]-tgrid[n]
        for j in eachindex(bgrid)
            b=bgrid[j]; best=Inf; best_u=0.0
            first_segment=clamp(searchsortedlast(bgrid,max(0.0,b-P*dt)),1,Nb-1)
            last_segment=clamp(searchsortedlast(bgrid,min(E,b+P*dt)),1,Nb-1)
            for l in first_segment:last_segment
                lo=max(-1.0, (bgrid[l]-b)/(P*dt))
                hi=min(1.0, (bgrid[l+1]-b)/(P*dt))
                lo > hi && continue
                slope=(V[n+1,l+1]-V[n+1,l])/(bgrid[l+1]-bgrid[l])
                linear=P*(price[n]+slope)
                # Soft threshold gives the minimizer of quadratic + |u|.
                candidate=-sign(linear)*max(abs(linear)-throughput_cost*P,0)/control_weight
                u=clamp(candidate,lo,hi)
                bn=clamp(b+P*dt*u,0,E)
                # Baseline settlement is independent of storage/control. Keep it
                # outside the Bellman comparisons to avoid cancellation when
                # narrow operator transitions require highly accurate policies.
                value=dt*(price[n]*(bn-b)/dt+control_weight*u^2/2+throughput_cost*P*abs(u)) +
                    V[n+1,l]+slope*(bn-bgrid[l])
                if value < best
                    best=value;best_u=u
                end
            end
            V[n,j]=best;policy[n,j]=best_u
        end
    end
    baseline_value=0.0
    for n in (length(tgrid)-1):-1:1
        baseline_value+=(tgrid[n+1]-tgrid[n])*price[n]*A[n]
        V[n,:].+=baseline_value
    end
    return (V=V,policy=policy,bgrid=bgrid,ugrid=collect(range(-1.0,1.0,length=Nu)),
        E=E,P=P,xi=xi,control_weight=control_weight,throughput_cost=throughput_cost)
end
