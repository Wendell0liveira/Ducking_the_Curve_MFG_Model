# Directional derivative of the same segment Bellman solve and its exact adjoint.
# At active power, zero-power or interpolation boundaries, keep that active face.
function household_jvp(cal,spec,sol,direction)
    g=sol.grid;nb=g.Nb;nd=g.Nd;nt=g.Nt;dt=g.dt
    dv=zeros(nb,nd);prev=similar(dv);ev=similar(dv)
    dz=zeros(nb,nd,nt-1)
    jp=zeros(Int,nd,nt-1);jm=similar(jp);wp=zeros(nd,nt-1);wm=similar(wp)
    for n in 1:nt-1,j in 1:nd
        drift=(M.aL(cal,g.tgrid[n])-.5*M.SIGMA_D^2)*dt;shock=M.SIGMA_D*sqrt(dt)
        xp=clamp((g.dgrid[j]*exp(drift+shock)-g.dmin)/g.dd,0.,nd-1.)
        xm=clamp((g.dgrid[j]*exp(drift-shock)-g.dmin)/g.dd,0.,nd-1.)
        jp[j,n]=clamp(floor(Int,xp)+1,1,nd-1);jm[j,n]=clamp(floor(Int,xm)+1,1,nd-1)
        wp[j,n]=xp-(jp[j,n]-1);wm[j,n]=xm-(jm[j,n]-1)
    end
    curvature=sol.grid_exchange_weight+sol.household_control_weight/spec.Pmax^2
    for n in nt-1:-1:1
        # Do not close over the swapped buffers: that boxes every array access.
        dv_read=dv::Matrix{Float64};dv_write=prev::Matrix{Float64}
        Threads.@threads for j in 1:nd
            for i in 1:nb
                ev[i,j]=.5*((1-wp[j,n])*dv_read[i,jp[j,n]]+wp[j,n]*dv_read[i,jp[j,n]+1]+(1-wm[j,n])*dv_read[i,jm[j,n]]+wm[j,n]*dv_read[i,jm[j,n]+1])
            end
        end
        gen=M.g_type(cal,g.tgrid[n],spec)
        Threads.@threads for j in 1:nd
            for i in 1:nb
                z=M.CONTROL_SIGN*spec.Pmax*sol.uB[i,j,n]
                x=clamp((g.bgrid[i]+dt*z-g.Bmin)/g.db,0.,nb-1.)
                k=clamp(floor(Int,x)+1,1,nb-1);w=x-(k-1)
                if abs(z)<spec.Pmax-1e-10 && abs(z)>1e-11 && abs(x-round(x))>1e-8
                    dz[i,j,n]=-(direction[n]+(ev[k+1,j]-ev[k,j])/g.db)/curvature
                end
                dv_write[i,j]=dt*direction[n]*(g.dgrid[j]-gen+z)+(1-w)*ev[k,j]+w*ev[k+1,j]
            end
        end
        dv,prev=prev,dv
    end
    mass=zeros(nb,nd);dm=zeros(nb,nd);moved=similar(mass);dmove=similar(mass);next=similar(mass);dn=similar(mass)
    for (d,p) in zip(spec.D0_values,spec.D0_weights)
        x=clamp((d-g.dmin)/g.dd,0.,nd-1.);j=clamp(floor(Int,x)+1,1,nd-1);w=x-(j-1)
        mass[1,j]+=(1-w)*p;mass[1,j+1]+=w*p
    end
    dq=zeros(nt-1)
    for n in 1:nt-1
        fill!(moved,0.);fill!(dmove,0.);fill!(next,0.);fill!(dn,0.)
        gen=M.g_type(cal,g.tgrid[n],spec)
        for j in 1:nd,i in 1:nb
            m=mass[i,j];d=dm[i,j];m==0 && d==0 && continue
            z=M.CONTROL_SIGN*spec.Pmax*sol.uB[i,j,n]
            x=clamp((g.bgrid[i]+dt*z-g.Bmin)/g.db,0.,nb-1.);k=clamp(floor(Int,x)+1,1,nb-1);w=x-(k-1)
            dw=dt/g.db*dz[i,j,n]
            dq[n]+=d*(g.dgrid[j]-gen+z)+m*dz[i,j,n]
            moved[k,j]+=m*(1-w);moved[k+1,j]+=m*w
            dmove[k,j]+=d*(1-w)-m*dw;dmove[k+1,j]+=d*w+m*dw
        end
        for j in 1:nd,i in 1:nb
            m=moved[i,j];d=dmove[i,j]
            for (k,w) in ((jp[j,n],wp[j,n]),(jm[j,n],wm[j,n]))
                next[i,k]+=.5*(1-w)*m;next[i,k+1]+=.5*w*m
                dn[i,k]+=.5*(1-w)*d;dn[i,k+1]+=.5*w*d
            end
        end
        mass,next=next,mass;dm,dn=dn,dm
    end
    dq
end
