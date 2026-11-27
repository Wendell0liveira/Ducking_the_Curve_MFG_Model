"""Compare certified household VPP candidates with the published campaign."""
from improve_vpp_signal import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    rows=[]; series={}; lp_rows=[]; derivative_checks=[]
    for pct in [25,100]:
        dest=EXPERIMENT/f'e20_b1_r0_p{pct}'
        cert=json.loads((dest/'certificate.json').read_text())
        assert cert['converged'] and cert['gap']<=1e-8 and cert['ramp_penalty']==0
        with np.load(dest/'solution.npz') as data:new={k:data[k].copy() for k in data.files}
        with np.load(SOURCE/f'pvowner{pct}pct/vpp/solution.npz') as data:old={k:data[k].copy() for k in data.files}
        baseline=new['baseline'];edges=np.linspace(0,24,289);dt=24/288
        bmp=table(SOURCE/'pvowner100pct/bmp/trajectory.csv');qbm=core.average_saved(bmp['Q'],bmp['hour'],edges)
        denom=sum(shape(baseline,baseline,dt))-sum(shape(qbm,baseline,dt))
        oldcert=json.loads((SOURCE/f'pvowner{pct}pct/vpp/summary.json').read_text())
        for label,data,certificate in [('published',old,oldcert),('candidate',new,cert)]:
            q=data['q'];flat,ramps=shape(q,baseline,dt)
            row=dict(penetration=pct,version=label,bill=float(dt*data['price']@q),
                full_private_objective=float(dt*data['price']@q+.024*sum(data['full'][:,5])),
                recovery=100*(sum(shape(baseline,baseline,dt))-flat-ramps)/denom,
                peak=float(max(q)),maximum_ramp=float(max(abs(np.diff(q)))/dt),
                throughput=float(.024*sum(data['full'][:,4])),signal_total_variation=roughness(data['signal'])['total_variation'],
                largest_signal_jump=roughness(data['signal'])['largest_jump'],
                signal_second_difference_rms=roughness(data['signal'])['second_difference_rms'],
                stationarity_gap=certificate.get('gap',certificate.get('fresh_hjb_gap')))
            rows.append(row);series[pct,label]=data
        lpfile=dest/'lp_comparison.json'
        if lpfile.exists(): lp=json.loads(lpfile.read_text())
        else:
            op=core.Operator(n=288,blocks=800,regional=True,ramp_mode='hourly_average')
            op.seed(dict(hydro=new['hydro'],hour=op.centers))
            solution=op.solve(op.household_load(new['q'],baseline));op.check(solution)
            price=solution['price']*2.9606004068267104/1000
            lp=dict(penetration=pct,price_mean_error=float(np.mean(abs(price-new['price']))),
                price_max_error=float(max(abs(price-new['price']))),
                smooth_physical_cost=cert['physical_cost'],lp_physical_cost=float(solution['objective']/op.cfg['households']*1e6),
                comparison='Independently solved same-demand LP; not an LP household equilibrium')
            lpfile.write_text(json.dumps(lp,indent=2))
        lp_rows.append(lp)
        checkfile=dest/'derivative_check.json'
        if checkfile.exists():check=json.loads(checkfile.read_text())
        else:
            smooth=SmoothOperator(n=288,entropy=.0125,barrier=5e-9)
            smooth.cache_path=dest/'derivative_warm.npz'
            with np.load(dest/'dispatch_warm.npz') as warm:
                smooth.previous=dict(v=warm['v'].copy(),b=warm['b'].copy())
            state=smooth.solve(new['q'],baseline)
            assert max(abs(state['price']-new['price']))<1e-8
            v=smooth.previous['v'].copy(); b=smooth.previous['b'].copy()
            rng=np.random.default_rng(20261103+pct); direction=rng.normal(size=288);direction/=max(abs(direction))
            jac=state['jacobian_action'](direction); eps=2e-6
            smooth.previous=dict(v=v.copy(),b=b.copy()); up=smooth.solve(new['q']+eps*direction,baseline)
            smooth.previous=dict(v=v.copy(),b=b.copy()); dn=smooth.solve(new['q']-eps*direction,baseline)
            check=dict(penetration=pct,price_jacobian_max_error=float(max(abs((up['price']-dn['price'])/(2*eps)-jac))),
                bill_gradient_error=float(abs((up['bill']-dn['bill'])/(2*eps)-dt*state['signal']@direction)))
            check['passed']=check['price_jacobian_max_error']<1e-4 and check['bill_gradient_error']<2e-5
            assert check['passed'];checkfile.write_text(json.dumps(check,indent=2))
        derivative_checks.append(check)
    savecsv(EXPERIMENT/'comparison.csv',rows);savecsv(EXPERIMENT/'lp_comparison.csv',lp_rows)
    fig,axes=plt.subplots(4,2,figsize=(11,11),layout='constrained')
    for col,pct in enumerate([25,100]):
        for label,color,name in [('published','#7b2cbf','Published VPP'),('candidate','#db8500','Stronger-entropy VPP')]:
            data=series[pct,label];t=np.arange(288)/12;tf=np.arange(1000)*.024
            axes[0,col].plot(t,data['price'],color=color,lw=1.4,label=name)
            axes[1,col].plot(t,data['signal'],color=color,lw=1.4)
            axes[2,col].plot(tf,data['full'][:,3],color=color,lw=1.3)
            axes[3,col].plot(t,data['q'],color=color,lw=1.4)
        axes[3,col].plot(t,series[pct,'candidate']['baseline'],color='.5',ls=':',lw=1,label='No battery')
        for ax,title,ylabel in zip(axes[:,col],
                [f'{pct}% ownership: settlement price','VPP optimization signal','Actual battery power','Net demand (five-minute means)'],
                ['R$ / kWh','R$ / kWh','kW / population household','kW / population household']):
            ax.set(title=title,ylabel=ylabel,xlabel='Hour',xlim=(0,24),xticks=[0,6,12,18,24]);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=9);axes[3,1].legend(fontsize=8)
    fig.suptitle('Full household VPP reruns with the same aggregate-bill formulation\nGeneration entropy 0.000625 → 0.0125; barrier unchanged at 5e-9',fontsize=12)
    fig.savefig(EXPERIMENT/'certified_candidate_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    for label,color,name in [('published','#7b2cbf','Published VPP'),('candidate','#db8500','Stronger-entropy VPP')]:
        data=series[100,label]
        axes[0].plot(np.arange(288)/12,data['signal'],color=color,lw=1.5,label=name)
        axes[1].plot(np.arange(288)/12,data['q'],color=color,lw=1.5,label=name)
    axes[0].set(title='100% ownership: evening VPP signal',ylabel='R$ / kWh')
    axes[1].set(title='100% ownership: five-minute net demand',ylabel='kW / population household')
    for ax in axes:ax.set(xlim=(17,23),xlabel='Hour');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(EXPERIMENT/'evening_detail.png',dpi=160);plt.close(fig)
    validation=dict(passed=all(c['passed'] for c in derivative_checks),
        household_grid='141 x 141 states; 1000 intervals',operator_grid='288 intervals',
        reporting_grid='fixed five-minute net-demand averages',stationarity_threshold=1e-8,
        derivative_checks=derivative_checks,publication_files_replaced=False,global_optimality_claim=False)
    (EXPERIMENT/'validation.json').write_text(json.dumps(validation,indent=2))
    print(json.dumps(dict(comparison=rows,same_demand_lp=lp_rows,validation=validation),indent=2))


if __name__=='__main__':main()
