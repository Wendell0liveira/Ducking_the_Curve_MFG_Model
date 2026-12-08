"""Render the ten-size calibration and update its manuscript sources."""
import csv
import sys
from statistics import NormalDist
import sys

from ten_type_paper import P0, ROOT, STUDY, np
from publish_cemig_recalibration import block, edit
from paper_plot_style import INK, OWNERSHIP_COLORS, PROFILE_COLORS, PROFILE_STYLE, PV_BAND_COLORS, style_profile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

sys.path.insert(0,str(ROOT/"scripts"))
from plot_calibration import demand, solar_profile_plot
from paper_plot_style import INK, OWNERSHIP_COLORS, PROFILE_COLORS, PROFILE_STYLE, PV_BAND_COLORS, style_profile

sys.path.insert(0,str(ROOT/"scripts"))
from plot_calibration import demand, solar_profile_plot


def stylized_types(figures):
    # Same illustrative masses, affordability kernels and lognormal law as
    # the original three-size example in Data Grounded Model Parameters.
    with (ROOT/"data/processed/demand/pph_2019_model_ready_scaling_summary.csv").open() as stream:
        params={row["quantity"]:row["value"] for row in csv.DictReader(stream)}
    mu,sigma=(float(params[key]) for key in ("log_L0_mu","log_L0_sigma"))
    y=np.linspace(-4,4,2400)
    demand=np.exp(mu+sigma*y)
    standard=np.exp(-.5*y*y)/np.sqrt(2*np.pi)
    centers=np.array([.12,.20,.34])
    kernels=np.exp(-.5*(np.log(demand[:,None]/centers)/.34)**2)
    target=np.array([.08,.08,.04])
    weights=np.full(3,.05)
    for _ in range(600):
        odds=kernels*weights
        shares=odds/(1+odds.sum(axis=1,keepdims=True))
        adjustment=target/np.trapezoid(shares*standard[:,None],y,axis=0)
        weights*=adjustment
        if max(abs(np.log(adjustment)))<1e-11:
            break
    odds=kernels*weights
    probabilities=np.column_stack((np.ones(len(y)),odds))/(1+odds.sum(axis=1,keepdims=True))
    density=standard/(demand*sigma)
    upper=np.percentile(np.exp(mu+sigma*np.random.default_rng(20260616).normal(size=200000)),99.3)
    shown=demand<=upper
    x=demand[shown]
    labels=("No PV","Small PV","Medium PV","Large PV")
    colors=(PROFILE_COLORS["baseline"],PV_BAND_COLORS[0],PROFILE_COLORS["mfg"],PROFILE_COLORS["vpp"])
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.0),layout="constrained")
    axes[0].stackplot(x,(probabilities[shown]*density[shown,None]).T,colors=colors,alpha=.74)
    axes[0].plot(x,density[shown],color=INK,ls="--",lw=1.6,label="Total lognormal density")
    for center,color in zip(centers,colors[1:]):
        axes[0].axvline(center,color=color,ls=":",lw=1.2)
    for p,label,color in zip(probabilities.T,labels,colors):
        axes[1].plot(x,p[shown],color=color,lw=1.8,label=label)
    for axis in axes:
        style_profile(axis,zero=False)
        axis.set(xlim=(0,upper),xlabel="Initial demand (kW)")
    axes[0].set_title("Lognormal demand by PV type",loc="left",weight="bold")
    axes[1].set_title("Illustrative assignment probabilities",loc="left",weight="bold")
    axes[0].set_ylabel("Density")
    axes[1].set(ylabel="Assignment probability",ylim=(0,1.04))
    axes[0].legend(loc="upper right",fontsize=8)
    fig.legend(*axes[1].get_legend_handles_labels(),loc="outside lower center",ncol=4,fontsize=9)
    fig.savefig(figures/"model_stylized_initial_distribution.pdf")
    plt.close(fig)


def london_bands(figures):
    data=ROOT/"data/processed/demand"
    # Normalized quantiles from the original 99-household London sample.
    bands=np.genfromtxt(data/"lcl_normalized_empirical_bands.csv",delimiter=",",names=True)
    with (data/"lcl_band_matching_sigma_estimate.csv").open() as stream:
        sigma=float(next(csv.DictReader(stream))["value"])
    hours=bands["hour"]
    fig,ax=plt.subplots(figsize=(7.5,3.35),layout="constrained")
    empirical=PROFILE_COLORS["bess"]
    for lo,hi,alpha,label in (("q10","q90",.15,"London 10th–90th percentile"),
                             ("q25","q75",.32,"London 25th–75th percentile")):
        ax.fill_between(hours,bands[lo],bands[hi],color=empirical,alpha=alpha,label=label)
    ax.plot(hours,bands["q50"],color=INK,ls="--",label="London median")
    for p,ls in ((.10,":"),(.25,"--"),(.50,"-"),(.75,"--"),(.90,":")):
        line=np.exp(-.5*sigma*sigma*hours+sigma*np.sqrt(hours)*NormalDist().inv_cdf(p))
        ax.plot(hours,line,ls=ls,color=PROFILE_COLORS["tou"],lw=2.05 if p==.50 else 1.45,
                label=rf"GBM fit, $\sigma_D={sigma:.3f}$" if p==.50 else None)
    ax.set(xlim=(0,23),ylim=(0,3.9),xticks=np.arange(0,24,4),xlabel="Hour of day",
           ylabel="Normalized stochastic factor")
    style_profile(ax,zero=False)
    ax.legend(loc="upper left",ncol=2,fontsize=8)
    fig.savefig(figures/"appendix_london_model_band_match.pdf")
    plt.close(fig)


def load_and_solar(paper, laws, mix, kw):
    figure_dir=paper/"figures"
    solar_dir=ROOT/"data/processed/solar"
    raw=np.genfromtxt(solar_dir/"pvgis_rio_model_ready_gbar_hourly_reference.csv",delimiter=",",names=True)
    starts=np.arange(1000)*.024
    solar=PchipInterpolator(np.r_[raw["hour"],24],np.r_[raw["gbar_kw_per_kwp_hourly_mean"],0])(starts)
    solar=np.maximum(solar,0)
    pph=np.genfromtxt(ROOT/"data/raw/pph/pph_2019_powerbi_main_demand_curve.csv",delimiter=",",names=True)
    use=pph["total_kw_per_residence"]
    drift=PchipInterpolator(np.arange(25),np.r_[use,use[0]])
    grid=laws[:,0]
    conditional=laws[:,1:].copy()
    normalized=np.empty((1000,11))
    sigma=.16626485568760613
    shift=(drift.derivative()(starts)/drift(starts)-.5*sigma**2)*.024
    for time,trend in enumerate(shift):
        normalized[time]=grid@conditional
        dest=np.zeros_like(conditional)
        for shock in (-sigma*np.sqrt(.024),sigma*np.sqrt(.024)):
            loc=np.clip((grid*np.exp(trend+shock)-grid[0])/(grid[1]-grid[0]),0,len(grid)-1)
            lo=np.minimum(loc.astype(int),len(grid)-2)
            u=(loc-lo)[:,None]
            np.add.at(dest,lo,.5*(1-u)*conditional)
            np.add.at(dest,lo+1,.5*u*conditional)
        conditional=dest
    gross=normalized@np.r_[1-P0,P0*mix]
    pv_demand=normalized[:,1:]@mix
    consumers=82_681_823
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    for ax,title,load,generation,count in zip(axes,["All households","PV owners"],
            [gross,pv_demand],[P0*(mix@kw)*solar,(mix@kw)*solar],[consumers,P0*consumers]):
        for values,name,color in ((load,"Demand",PROFILE_COLORS["bess"]),(generation,"PV generation",PV_BAND_COLORS[0]),
                                   (load-generation,"Net exchange",PROFILE_COLORS["mfg"])):
            ax.plot(starts,count*values/1e6,label=name,color=color)
        ax.set_title(title,loc="left",weight="bold")
        ax.set(xlabel="Hour of day",xlim=(0,24),xticks=np.arange(0,25,4),ylabel="GW")
        style_profile(ax)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
    fig.savefig(figure_dir/"calibration_residential_grid_gw.pdf")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.8,3.7),layout="constrained")
    ax.plot(starts,gross,ls="--",color=PROFILE_COLORS["baseline"],label="No PV")
    for multiple,color in zip((1,1.1,1.25,1.5,2),OWNERSHIP_COLORS):
        ax.plot(starts,gross-multiple*P0*(mix@kw)*solar,ls="-" if multiple==1 else "--",
                color=color,lw=1.9 if multiple in (1,2) else 1.45,
                label="Calibrated PV" if multiple==1 else f"+{(multiple-1)*100:g}% PV output")
    style_profile(ax)
    ax.set(xlabel="Hour of day",ylabel="Net demand (kW per household)",xlim=(0,24),xticks=np.arange(0,25,4))
    ax.legend(ncol=3)
    fig.savefig(figure_dir/"simulations/pv_adoption_growth_monte_carlo_net_load.pdf")
    plt.close(fig)

def remove_path_example(text):
    label=r"\label{fig:pv-adoption-growth-monte-carlo-agents}"
    if label not in text:
        return text
    position=text.index(label)
    start=text.rindex(r"\begin{figure}",0,position)
    end=text.index(r"\end{figure}",position)+len(r"\end{figure}")
    return text[:start]+text[end:].lstrip("\n")

@plt.rc_context(PROFILE_STYLE)
def render(paper):
    figures=paper/"figures"
    demand(output=figures)
    solar_profile_plot(output=figures)
    stylized_types(figures)
    london_bands(figures)
    with (STUDY/"fleet.csv").open() as stream:
        fleet=list(csv.DictReader(stream))
    labels=[row["band"] for row in fleet]
    mix=np.array([float(row["pv_owner_share"]) for row in fleet])
    kw=np.array([float(row["pv_kwp"]) for row in fleet])
    weights=np.array([float(row["kernel_weight"]) for row in fleet])
    laws=np.loadtxt(STUDY/"initial_distributions.csv",delimiter=",",skiprows=1)
    grid=laws[:,0]
    table=[r"\begin{table}[H]\centering\small",r"\begin{tabular}{lrrrr}",r"\toprule",
           r"PV band (kWp) & PV owners (\%) & PV (kWp) & Battery (kWh) & Power (kW)\\",r"\midrule"]
    table.extend(rf"\({label}\) & {100*p:.2f} & {k:.3f} & {2*k:.3f} & {k:.3f}\\"
                 for label,p,k in zip(labels,mix,kw))
    table.extend([r"\bottomrule",r"\end{tabular}",
        r"\caption{Ten PV capacity bands and battery ratings. PV owners constitute 3.6284\% of households.}",
        r"\label{tab:pv-types}",r"\end{table}"])
    (paper/"tables/ten_pv_types.tex").write_text("\n".join(table)+"\n",encoding="utf-8")

    colors=PV_BAND_COLORS
    ticks=np.arange(len(kw))
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout="constrained")
    for ax,values,label in zip(axs,[100*mix,kw],["Share of PV owners (%)","Representative capacity (kWp)"]):
        ax.bar(ticks,values,color=colors)
        ax.set(xticks=ticks,xticklabels=labels,xlabel="PV capacity band (kWp)",ylabel=label)
        ax.tick_params(axis="x",labelrotation=35)
        style_profile(ax,zero=False)
    fig.savefig(figures/"calibration_aneel_ten_types.pdf")
    plt.close(fig)

    density=np.genfromtxt(ROOT/"data/processed/solar/model_ready_solar_type_density_decomposition.csv",
                         delimiter=",",names=True)
    monthly=density["monthly_demand_kwh"]
    centers=121.5531675*kw
    odds=np.exp(-.5*(np.log(monthly[:,None]/centers)/.25)**2)*weights
    p=odds/(1+odds.sum(axis=1,keepdims=True))
    fig,ax=plt.subplots(figsize=(7.7,3.45),layout="constrained")
    for i,color in enumerate(colors):
        ax.plot(monthly/30,100*p[:,i],color=color,lw=1.8,label=f"{kw[i]:.2f}")
    ax.set(xlabel="Mean daily demand (kWh/day)",ylabel="Assignment probability (%)",xlim=(0,58),ylim=(0,104))
    style_profile(ax,zero=False)
    fig.legend(*ax.get_legend_handles_labels(),loc="outside lower center",ncol=5,title="Assigned PV size (kWp)")
    fig.savefig(figures/"calibration_solar_coupling.pdf")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7.2,3.2),layout="constrained")
    ax.bar(ticks-.2,grid@laws[:,2:]*32.21400087145404*30,.4,color=PROFILE_COLORS["bess"],label="Demand")
    ax.bar(ticks+.2,centers,.4,color=PV_BAND_COLORS[0],label="PV generation")
    ax.set(xticks=ticks,xticklabels=labels,xlabel="PV capacity band (kWp)",
           ylabel="Energy per PV owner (kWh/month)")
    ax.legend()
    style_profile(ax,zero=False)
    fig.savefig(figures/"calibration_solar_energy_balance.pdf")
    plt.close(fig)

    load_and_solar(paper,laws,mix,kw)

    section=paper/"sections/06_calibration.tex"
    if r"\input{tables/ten_pv_types}" in section.read_text(encoding="utf-8"):
        return
    edit(section,lambda text:block(text,"The PV capacity marginal is calibrated",r"\begin{figure}[H]",
        r"""We calibrate ten capacity bands from the ANEEL sample for residential
systems with physical-person ownership and one credited consumer unit.
Each band uses its installation share and mean capacity. The last band
pools the upper tail above 15~kWp. A common scale factor of 1.00000743
matches the original simulation mean of 6.220626~kWp per PV owner.
All types use the same PVGIS curve, so this calibration preserves total
solar generation at each time in every PV scenario.

\input{tables/ten_pv_types}"""))
    edit(section,lambda text:remove_path_example(text).replace("calibration_aneel_three_type.pdf","calibration_aneel_ten_types.pdf")
        .replace("Three-type ANEEL capacity reduction used for the residential PV\ncapacity marginal.",
                 "ANEEL installation shares and representative capacities for the ten PV bands.")
        .replace("recovers the ANEEL owner shares for small,\nmedium, and large PV systems.",
                 "recovers the ANEEL installation shares across the ten capacity bands.")
        .replace("EPE-scaled household-demand data.}","EPE-scaled household-demand data. Each curve gives the probability of assignment to the indicated PV size.}")
        .replace("Because the same Monte Carlo demand realization is used for every\ncurve, the differences isolate the effect of additional PV adoption.",
                 "Every curve uses the same expected demand, so the differences isolate the effect of added PV generation.")
        .replace("holding the Monte Carlo aggregate demand path fixed.","holding expected aggregate demand fixed.")
        .replace("calibration_residential_grid_gw.png","calibration_residential_grid_gw.pdf")
        .replace("The medium PV system in Table~\\ref{tab:pv-types},\nfor example, receives a 10.4~kWh battery with a 5.2~kW power limit.",
                 r"The 4--5~kWp band in Table~\ref{tab:pv-types} receives a 9.631~kWh battery with a 4.815~kW power limit.")
        .replace(r"\subsection{PV-Adoption Exploration",r"""The conditional means anchor the clipped-lognormal initial laws on
the numerical demand grid. Proportional fitting preserves the original
population demand marginal and the ten PV band shares. At higher PV
adoption, we fit the new population masses using the same ten-band prior.
Battery ownership is independent of demand within each band.

\subsection{PV-Adoption Exploration"""))
    edit(paper/"sections/03_models.tex",lambda text:text.replace("model_stylized_initial_distribution.png","model_stylized_initial_distribution.pdf")
        .replace("illustrates a stylized representation of the total distribution of agents.",
                 "illustrates how three PV sizes can be assigned along a common lognormal demand distribution. Section~\\ref{sec:calibration} calibrates the ten PV sizes used in the simulations.")
        .replace("Stylized initial demand distribution and type probabilities. It\nillustrates how household types can be layered over the same demand\nstate.",
                 "Stylized assignment of three PV sizes and a no-PV group on the same lognormal initial demand distribution. Shading shows each group's contribution to the total density. The right panel shows the illustrative assignment probabilities."))
    edit(paper/"sections/appendix.tex",lambda text:text.replace("appendix_london_model_band_match.png",
                                                              "appendix_london_model_band_match.pdf"))
    edit(paper/"sections/05_numerical_methods.tex",lambda text:text.replace(
        "Limited-memory Anderson updates accelerate\nthis signal iteration.",
        "We use Anderson acceleration for low-sensitivity cases. Coupled secant and Newton updates solve for aggregate demand and price jointly using dispatch derivatives and household responses.")
        .replace(r"VPP requires $g\le10^{-8}$",r"VPP requires $g\le10^{-6}$")
        .replace("These are finite-grid consistency and stationarity tests, not a theorem\nthat Anderson iteration converges or a certificate of global VPP optimality.",
                 "These tests measure numerical equilibrium consistency and VPP stationarity on the finite grid."))
    edit(paper/"sections/appendix_results_validation.tex",lambda text:text.replace(
         "the three new-PV sizes","the ten new-PV sizes"))
