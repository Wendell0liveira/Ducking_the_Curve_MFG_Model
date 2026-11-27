# Forward probability propagation using the exact transpose of the Bellman
# interpolation/quadrature operator. Introduced for the numerical audit and
# subsequently used in the 20261006 penetration sweep. SOC interpolation defines a
# Markov-chain approximation; individual SOC paths are not physical particles.

function forward_bellman(cal,spec,sol;beta,Nd=141,Nt=1001)
    M=MFGEnergyFlexibility
    active=spec.has_battery
    grid=active ? sol.grid : M.make_grid(;Nb=2,Nd,Nt,Bmax=1.)
    nb=active ? grid.Nb : 1;nd=grid.Nd;nt=grid.Nt;dt=grid.dt
    mass=zeros(nb,nd)
    initial_weights=hasproperty(spec,:D0_weights) ? spec.D0_weights : fill(1/length(spec.D0_values),length(spec.D0_values))
    for (d,probability) in zip(spec.D0_values,initial_weights)
        x=clamp((d-grid.dmin)/grid.dd,0.,nd-1.)
        j=clamp(floor(Int,x)+1,1,nd-1);w=x-(j-1)
        mass[1,j]+=(1-w)*probability
        mass[1,j+1]+=w*probability
    end
    initial_mass=copy(mass)
    B=zeros(nt);Q=zeros(nt);P=zeros(nt);local_rate=zeros(nt);exchange=zeros(nt);throughput=zeros(nt)
    gamma=active ? sol.grid_exchange_weight : 0.
    max_mass_error=0.;max_soc_error=0.
    moved=zeros(nb,nd);next=zeros(nb,nd)
    for n in 1:nt-1
        fill!(moved,0.);fill!(next,0.)
        g=M.g_type(cal,grid.tgrid[n],spec)
        drift=(M.aL(cal,grid.tgrid[n])-.5*M.SIGMA_D^2)*dt
        shock=M.SIGMA_D*sqrt(dt)
        for j in 1:nd,i in 1:nb
            m=mass[i,j];m==0 && continue
            b=active ? grid.bgrid[i] : 0.;d=grid.dgrid[j]
            u=active ? sol.uB[i,j,n] : 0.
            z=active ? M.CONTROL_SIGN*spec.Pmax*u : 0.
            q=d-g+z
            Q[n]+=m*q;P[n]+=m*z;B[n]+=m*b
            throughput[n]+=m*abs(z)
            exchange[n]+=m*.5*gamma*q*q
            local_rate[n]+=m*(.5*gamma*q*q+(active ? .5*beta*u*u+.003*spec.Pmax*abs(u) : 0.))
            if active
                x=clamp((b+dt*z-grid.Bmin)/grid.db,0.,nb-1.)
                l=clamp(floor(Int,x)+1,1,nb-1);w=x-(l-1)
                moved[l,j]+=m*(1-w);moved[l+1,j]+=m*w
            else
                moved[i,j]+=m
            end
        end
        for j in 1:nd
            for sh in (-shock,shock)
                x=clamp((grid.dgrid[j]*exp(drift+sh)-grid.dmin)/grid.dd,0.,nd-1.)
                l=clamp(floor(Int,x)+1,1,nd-1);w=x-(l-1)
                for i in 1:nb
                    next[i,l]+=.5*(1-w)*moved[i,j]
                    next[i,l+1]+=.5*w*moved[i,j]
                end
            end
        end
        max_mass_error=max(max_mass_error,abs(sum(next)-1))
        if active
            nextB=sum(sum(next;dims=2)[:].*grid.bgrid)
            max_soc_error=max(max_soc_error,abs(nextB-B[n]-dt*P[n]))
            n==nt-1 && (B[end]=nextB)
        end
        mass,next=next,mass
    end
    Q[end]=Q[end-1];P[end]=P[end-1];local_rate[end]=local_rate[end-1]
    exchange[end]=exchange[end-1]
    throughput[end]=throughput[end-1]
    realized=active ? dt*sum(sol.price[1:end-1].*Q[1:end-1]+local_rate[1:end-1]) : NaN
    value=active ? sum(initial_mass.*sol.V) : NaN
    return (;Qbar=Q,Bbar=B,Pbar=P,local_rate,exchange,throughput,
        local_cost=dt*sum(local_rate[1:end-1]),bellman_cost=realized,bellman_value=value,
        bellman_error=active ? abs(realized-value) : 0.,mass_error=max_mass_error,soc_error=max_soc_error)
end

function adjoint_response(cal,specs,price,op;beta,exchange_scale=MFGEnergyFlexibility.HOUSEHOLD_EXCHANGE_SCALE,Nb=141,Nd=141,Nt=1001)
    M=MFGEnergyFlexibility
    sols=redirect_stdout(devnull) do
        M.solve_type_policies_for_price(price,specs,cal;Nb,Nd,Nt,
            price_grid=op.edges,price_mode=:intervals,battery_control_weight=beta,household_exchange_scale=exchange_scale)
    end
    Q=zeros(Nt);B=zeros(Nt);P=zeros(Nt);rate=zeros(Nt);throughput=zeros(Nt);exchange=zeros(Nt)
    bellman_error=0.;bellman_aggregate_error=0.;bellman_relative_error=0.;mass_error=0.;soc_error=0.
    for (s,sol) in zip(specs,sols)
        f=forward_bellman(cal,s,sol;beta,Nd,Nt)
        weight=s.share/sum(x.share for x in specs)
        Q.+=weight.*f.Qbar;B.+=weight.*f.Bbar;P.+=weight.*f.Pbar;rate.+=weight.*f.local_rate
        throughput.+=weight.*f.throughput;exchange.+=weight.*f.exchange
        bellman_error=max(bellman_error,f.bellman_error)
        bellman_aggregate_error+=weight*f.bellman_error
        isfinite(f.bellman_value) && (bellman_relative_error=max(bellman_relative_error,f.bellman_error/max(1.,abs(f.bellman_value))))
        mass_error=max(mass_error,f.mass_error);soc_error=max(soc_error,f.soc_error)
    end
    edges=collect(range(0.,24.;length=Nt));mapping=M.interval_coupling(edges,op.edges)
    return (operator_Q=mapping.average*Q[1:end-1],Qbar=Q,Bbar=B,Pbar=P,local_rate=rate,throughput,exchange,
        local_cost=sum(diff(edges).*rate[1:end-1]),bellman_error,bellman_aggregate_error,bellman_relative_error,mass_error,soc_error)
end
