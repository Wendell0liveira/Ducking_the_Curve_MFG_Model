"""Render the ten solved current-PV cases and check their plotted coordinates."""
import csv
import argparse
import json
from ten_type_pilot import OUT, REF, PCTS, P0, SOLAR, PRIOR_MIX, PRIOR_K, np, savecsv, terms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from reporting import average
from paper_plot_style import OWNERSHIP_COLORS, PROFILE_COLORS, PROFILE_STYLE, style_profile


def render(paper_grid=False):
    results=OUT/"paper_grid" if paper_grid else OUT
    old=REF/"pvowner25pct/baseline"
    base_file=np.genfromtxt(old/"trajectory.csv",delimiter=",",names=True)
    base=average(base_file["Q"],base_file["hour"])
    base_price=np.genfromtxt(old/"dispatch.csv",delimiter=",",names=True)["price"]
    with (old/"summary.csv").open() as f:
        base_cost=float(next(csv.DictReader(f))["physical_cost"])
    base_score=terms(base,base)["shape_stress"]
    rows=[]; profiles={}; pathrows=[]; checks=[]
    with (OUT/"fleet.csv").open() as file:
        fleet=list(csv.DictReader(file))
    mix=np.array([float(r["pv_owner_share"]) for r in fleet])
    kw=np.array([float(r["pv_kwp"]) for r in fleet])
    assert len(kw)==len(set(kw))==10 and abs(mix.sum()-1)<1e-12
    profile=np.genfromtxt(SOLAR/"pvgis_rio_model_ready_gbar.csv",delimiter=",",names=True)
    solar_curve=profile["gbar_kw_per_kwp"]
    max_solar_error=float(np.max(abs(P0*(mix@kw)*solar_curve-P0*(PRIOR_MIX@PRIOR_K)*solar_curve)))
    assert max_solar_error<1e-14
    for pct in PCTS:
        for method in ("mfg","vpp"):
            path=results/f"pvowner{pct}pct"/method/"checked.npz"
            with np.load(path) as data:
                q,price=data["q"],data["price"]
                assert max(abs(data["baseline"]-base))<1e-11
                assert max(abs(average(data["full"][:,0],np.arange(1000)*.024)-q))<1e-11
                assert data["gap"]<1e-6 and data["balance_error"]<1e-8
                assert int(data["storage_nodes"])==(141 if paper_grid else 41)
                assert data["reserve_margin_gw"]>0
                assert np.all(np.isfinite(q)) and np.all(np.isfinite(price))
                cohort=np.loadtxt(path.parents[1]/"households_production/population.csv",delimiter=",",skiprows=1)
                assert np.isclose(sum(cohort[cohort[:,2]>0,0]),P0*pct/100,rtol=0,atol=1e-13)
                capacity=cohort[:,0]@cohort[:,2]
                full=data["full"]
                assert min(full[:,1])>=-1e-10 and max(full[:,2])<=capacity+1e-10
                assert max(abs(full[:,3]))<=capacity/2+1e-10
                assert min(full[:,4]-abs(full[:,3]))>=-1e-10
                score=terms(q,base)["shape_stress"]
                independent=np.sum((q-base.mean())**2)/12+24*np.sum(np.diff(np.r_[base[0],q])**2)
                assert abs(score-independent)<1e-12
                checks.append(dict(method=method,ownership_pct=pct,population_capacity_kwh=capacity,
                    no_storage_path_max_error=float(max(abs(data["baseline"]-base))),
                    dispatch_balance_max_error=float(data["balance_error"]),
                    reserve_margin_gw=float(data["reserve_margin_gw"]),
                    fresh_household_gap=float(data["gap"])))
                old_method=REF/f"pvowner{pct}pct"/method
                with np.load(old_method/"solution.npz") as original:
                    old_score=terms(original["q"],base)["shape_stress"]
                with (old_method/"summary.csv").open() as file:
                    old_cost=float(next(csv.DictReader(file))["common_cost"])
                rows.append(dict(pv_owner_battery_pct=pct,method=method,
                    cost_brl_per_household_day=float(data["cost"]),
                    no_battery_cost=base_cost,shape_score=score,no_battery_score=base_score,
                    attenuation_pct=100*(1-score/base_score),
                    three_type_cost_brl_per_household_day=old_cost,
                    three_type_attenuation_pct=100*(1-old_score/base_score),
                    fresh_household_gap=float(data["gap"]),storage_nodes=int(data["storage_nodes"])))
                profiles[method,pct]=(q,price)
                pathrows.extend(dict(hour=t/12,pv_owner_battery_pct=pct,method=method,
                    net_demand_kw_per_household=q[t],retail_price_brl_kwh=price[t],
                    no_battery_net_demand_kw_per_household=base[t],
                    no_battery_price_brl_kwh=base_price[t]) for t in range(288))
    savecsv(results/"summary.csv",rows);savecsv(results/"profiles.csv",pathrows)
    (results/"validation.json").write_text(json.dumps(dict(maximum_pv_curve_error_kw=max_solar_error,
        no_storage_shape_score=base_score,no_storage_cost_brl_per_household_day=base_cost,
        cases=checks),indent=2))
    render_plots(results,rows,profiles,base,base_price,base_cost)


@plt.rc_context(PROFILE_STYLE)
def render_plots(results,rows,profiles,base,base_price,base_cost):
    hours=np.arange(289)/12
    for idx,(fname,title,axis,baseline) in enumerate([
            ("aggregate_demand","Aggregate net demand","kW per household",base),
            ("price","Retail settlement price","R$ per kWh",base_price)]):
        fig,axs=plt.subplots(1,2,figsize=(10.2,4.0),sharex=True,sharey=True)
        fig.subplots_adjust(top=.80,bottom=.27,left=.09,right=.98,wspace=.12)
        fig.suptitle(title+" at current PV adoption",x=.09,ha="left",fontsize=16,weight="bold")
        for ax,method in zip(axs,("mfg","vpp")):
            style_profile(ax,zero=False)
            ax.step(hours,np.r_[baseline,baseline[-1]],where="post",color=PROFILE_COLORS['baseline'],
                    lw=1.35,ls="--",label="No battery")
            for pct,col in zip(PCTS,OWNERSHIP_COLORS):
                y=profiles[method,pct][idx]
                ax.step(hours,np.r_[y,y[-1]],where="post",color=col,lw=2.15 if pct==100 else 1.35,label=f"{pct}%")
            ax.set_title(method.upper(),loc="left",weight="bold")
            ax.set(xlim=(0,24),xticks=[0,4,8,12,16,20,24],xlabel="Hour of day")
        axs[0].set_ylabel(axis)
        fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=6,
                   title="PV owners with batteries",bbox_to_anchor=(.5,-.005))
        fig.savefig(results/f"{fname}.png",dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.7,4.8))
    fig.subplots_adjust(left=.13,bottom=.16,right=.73,top=.84)
    fig.suptitle("Operating cost and duck-curve attenuation",x=.09,ha="left",weight="bold",fontsize=16)
    colors={method:PROFILE_COLORS[method] for method in ("mfg","vpp")}
    markers=["o","s","^","D","p"]
    for method,col in colors.items():
        subset=[r for r in rows if r["method"]==method]
        x=[r["cost_brl_per_household_day"] for r in subset]
        y=[r["attenuation_pct"] for r in subset]
        ax.plot(x,y,color=col,lw=1.8)
        for xx,yy,m in zip(x,y,markers):
            ax.scatter(xx,yy,s=70,marker=m,c=col,edgecolors="white",linewidth=.8,zorder=3)
    ax.axhline(0,color=PROFILE_COLORS['baseline'],ls="--",lw=1)
    ax.scatter(base_cost,0,s=130,marker="*",c=PROFILE_COLORS['baseline'],zorder=4)
    ax.set_xlabel("Operating cost (R$ per household per day)")
    ax.set_ylabel("Shape-score reduction vs. no battery (%)")
    ax.ticklabel_format(useOffset=False,axis="x")
    style_profile(ax,zero=False)
    handles=[Line2D([],[],color=col,label=method.upper(),lw=2) for method,col in colors.items()]
    handles.append(Line2D([],[],marker="*",color="#444",ls="",label="No battery",ms=10))
    handles += [Line2D([],[],marker=m,color="#76858a",ls="",label=f"{pct}% of PV owners") for pct,m in zip(PCTS,markers)]
    ax.legend(handles=handles,loc="center left",bbox_to_anchor=(1.02,.5))
    fig.savefig(results/"cost_attenuation.png",dpi=170);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--paper-grid",action="store_true")
    render(parser.parse_args().paper_grid)
