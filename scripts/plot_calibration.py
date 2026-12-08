"""Rebuild calibration figures from saved inputs, without rerunning calibration.

Run with Python, NumPy, pandas, SciPy and Matplotlib installed. Both PNG and
vector PDF copies are written; the paper uses PDF for legible printed labels.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model_extensions/ons_operator_production'))
from paper_plot_style import INK, PROFILE_COLORS, PROFILE_STYLE, PV_BAND_COLORS, style_profile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

DATA = ROOT / "data"
SOURCES = {}
COLORS = [PROFILE_COLORS[key] for key in ("tou","vpp","bess","mfg")]

def read(relative, base=DATA):
    import pandas as pd
    return pd.read_csv(input_path(relative,base))


def input_path(relative,base=DATA):
    path = base / relative
    SOURCES[str(path.relative_to(base))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def save(fig, name, simulation=False, *, output=None):
    folders=(ROOT / "results/figures/calibration", ROOT / "paper/figures" / ("simulations" if simulation else ""))
    for folder in folders if output is None else (output,):
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf") if output is None else ("pdf",):
            fig.savefig(folder / f"{name}.{ext}", dpi=240, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)

def hours(ax):
    ax.set(xlim=(0, 24), xticks=np.arange(0, 25, 4), xlabel="Hour of day")

@plt.rc_context(PROFILE_STYLE)
def demand(*, output=None):
    p = np.genfromtxt(input_path("raw/pph/pph_2019_powerbi_main_demand_curve.csv"),delimiter=",",names=True)
    h = np.arange(24); fine = np.linspace(0, 24, 1000)
    total = p['total_wh_per_h_residence']
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.1), constrained_layout=True, sharex=True)
    cols = ["freezer", "refrigerador", "maquina_de_lavar", "tv", "lampada", "ar_condicionado", "chuveiro", "outros"]
    labels = ["Freezer", "Refrigerator", "Washer", "TV", "Lighting", "Air conditioning", "Shower", "Other"]
    axes[0].stackplot(h, [p[c] for c in cols], labels=labels,colors=PV_BAND_COLORS[:8],alpha=.8)
    axes[0].plot(h, total, color=INK, label="Total")
    axes[0].set(ylabel="Wh/h per residence", title="PPH 2019 residential load by component", ylim=(0, 440))
    axes[0].legend(ncol=3, loc="upper left", frameon=False, fontsize=7.8)
    axes[1].plot(fine, PchipInterpolator(np.arange(25), np.r_[total, total[0]] / total[0])(fine), color=INK, label="PCHIP")
    axes[1].scatter(h, total / total[0], s=13, color=COLORS[0], label="Hourly PPH points", zorder=3)
    axes[1].axhline(1, color="gray", lw=.7)
    axes[1].set(ylabel=r"$\bar L(t)$", title="Normalized demand shape")
    axes[1].legend(frameon=False); hours(axes[1])
    for axis in axes: style_profile(axis,zero=False)
    save(fig, "calibration_demand_load_shape",output=output)

    p = np.genfromtxt(input_path("raw/pph/pph_2019_monthly_consumption_distribution.csv"),delimiter=",",names=True)
    c=p['mean_monthly_kwh']; c=c[np.isfinite(c)]
    s=p['scale_vs_pph_curve']; s=s[np.isfinite(s)]
    logc = np.log(c); mu = logc.mean(); sd = logc.std(ddof=1)
    x = np.linspace(max(1e-6, c.min()), np.percentile(c, 99.5), 600)
    z = np.linspace(logc.min(), logc.max(), 600)
    fig, aa = plt.subplots(2, 2, figsize=(7.6, 5.2), constrained_layout=True)
    a = aa[0, 0]; a.hist(c, bins=45, density=True, color=COLORS[2], alpha=.55, label="PPH empirical")
    a.plot(x, norm.pdf(x, c.mean(), c.std(ddof=1)), color=COLORS[0], label="Normal fit")
    a.plot(x, norm.pdf(np.log(x), mu, sd)/x, color=COLORS[3], label="Lognormal fit")
    a.set(title="Monthly consumption", xlabel="kWh/month", ylabel="Density", xlim=(0, np.percentile(c, 99.5)))
    a.legend(frameon=False)
    a = aa[0, 1]; a.hist(logc, bins=45, density=True, color=COLORS[2], alpha=.55, label="Log empirical")
    a.plot(z, norm.pdf(z, mu, sd), color=COLORS[3], label="Normal fit")
    a.set(title="Log monthly consumption", xlabel="log(kWh/month)", ylabel="Density"); a.legend(frameon=False)
    a = aa[1, 0]; y = np.sort((logc-mu)/sd); q = norm.ppf((np.arange(len(y))+.5)/len(y))
    a.scatter(q, y, s=3, color=COLORS[2],alpha=.4); lo=min(q.min(), y.min()); hi=max(q.max(), y.max())
    a.plot([lo, hi], [lo, hi], color=INK, lw=.8)
    a.set(title="Normal Q-Q plot of log consumption", xlabel="Theoretical normal quantile", ylabel="Standardized log consumption")
    a = aa[1, 1]; a.hist(s, bins=45, density=True, color=PV_BAND_COLORS[0], alpha=.65)
    a.axvline(1, color=INK, lw=1, label="PPH curve scale"); a.axvline(np.median(s), color=COLORS[1], ls="--", label="Median scale")
    a.set(title="Household scale distribution", xlabel="Monthly demand / PPH monthly baseline", ylabel="Density", xlim=(0, np.percentile(s, 99.5)))
    a.legend(frameon=False)
    for axis in aa.flat: style_profile(axis,zero=False)
    save(fig, "calibration_demand_lognormal_fit",output=output)

@plt.rc_context(PROFILE_STYLE)
def solar_profile_plot(*,output=None):
    p = np.genfromtxt(input_path("processed/solar/pvgis_rio_model_ready_gbar_hourly_reference.csv"),delimiter=",",names=True)
    h = p['hour']; g = p['gbar_kw_per_kwp_hourly_mean']; fine=np.linspace(0,24,1000)
    fig, a = plt.subplots(figsize=(7.6, 2.8), constrained_layout=True)
    a.plot(fine, PchipInterpolator(np.r_[h, 24], np.r_[g, g[0]])(fine), color=PV_BAND_COLORS[0], label="Model curve (PCHIP)")
    a.scatter(h, g, s=12, color=INK, label="PVGIS hourly mean", zorder=3)
    a.set(ylabel="kW per installed kWp", title="PVGIS generation profile, Rio de Janeiro"); hours(a)
    style_profile(a,zero=False)
    a.legend(frameon=False); save(fig, "calibration_pvgis_smooth_curve",output=output)

def solar():
    import pandas as pd
    solar_profile_plot()
    hist = read("processed/solar/aneel_pv_capacity_histogram_density.csv")
    bins = read("processed/solar/aneel_pv_capacity_size_bins.csv")
    summary = read("processed/solar/aneel_pv_capacity_distribution_summary.csv")
    group = "residential_pf_one_credit_unit"
    hist = hist[(hist.group == group) & (hist.bin_left_kw <= 30)]
    bins = bins[bins.group == group]
    parts = [bins[bins.bin.isin(["(0,1]", "(1,2]", "(2,3]", "(3,4]"])], bins[bins.bin.isin(["(4,5]", "(5,6]"])]]
    parts.append(bins[~bins.bin.isin(pd.concat(parts).bin)])
    shares = np.array([p['count'].sum()/bins['count'].sum() for p in parts])
    capacities = [(p['count']*p['mean']).sum()/p['count'].sum() for p in parts]
    fig, aa = plt.subplots(1, 2, figsize=(7.6, 2.9), constrained_layout=True)
    a=aa[0]; a.bar(hist.bin_mid_kw, hist.density_per_kw, width=hist.bin_right_kw-hist.bin_left_kw, color=COLORS[2], alpha=.7)
    for v,label,color,ls in [(4,"Small / medium",COLORS[1],":"),(6,"Medium / large","black",":"),(float(summary.loc[summary.group==group,'mean_kw'].iloc[0]),"ANEEL mean",COLORS[0],"--")]:
        a.axvline(v, label=label, color=color, ls=ls, lw=1.2)
    a.set(title="Residential PV capacity", xlabel="Installed capacity (kWp)", ylabel="Density", xlim=(0,30)); a.legend(frameon=False)
    a=aa[1]; a.bar(np.arange(3), shares, color=COLORS[1:]); a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set(xticks=range(3), xticklabels=["Small PV","Medium PV","Large PV"], ylabel="Share of PV owners", title="Three representative types", ylim=(0,.50))
    for i,(s,k) in enumerate(zip(shares,capacities)): a.text(i,s+.012,f"{s:.1%}\n{k:.2f} kWp",ha="center",fontsize=8)
    save(fig,"calibration_aneel_three_type")

def coupling():
    p = read("processed/solar/model_ready_solar_type_density_decomposition.csv"); x=p.monthly_demand_kwh/30
    types=["no","small","medium","large"]; labels=["No solar","Small PV","Medium PV","Large PV"]
    fig, aa = plt.subplots(2,2,figsize=(7.6,4.7),constrained_layout=True,sharex=True)
    aa[0,0].stackplot(x,[30*p[f"density_{t}_solar_monthly_kwh"] for t in types],colors=COLORS,alpha=.8)
    aa[0,1].stackplot(x,[30*p[f"pv_adopter_density_{t}_solar_monthly_kwh"] for t in types[1:]],colors=COLORS[1:],alpha=.8)
    prob=np.array([p[f"prob_{t}_solar_given_L0"] for t in types]); den=prob[1:].sum(axis=0)
    for i in range(4): aa[1,0].plot(x,prob[i],color=COLORS[i],label=labels[i])
    for i in range(1,4): aa[1,1].plot(x,np.divide(prob[i],den,out=np.full_like(den,np.nan),where=den>1e-7),color=COLORS[i])
    for a in aa.flat: a.set(xlim=(0,60),xticks=np.arange(0,61,15))
    aa[0,0].set(title="All households",ylabel="Density"); aa[0,1].set(title="PV owners only",ylabel="Conditional density")
    for a in aa[1]: a.set(xlabel="Daily demand (kWh/day)",ylabel="Type probability",ylim=(0,1.04))
    fig.legend(*aa[1,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1.07),ncol=4,frameon=False)
    save(fig,"calibration_solar_coupling")

    p=read("processed/solar/model_ready_solar_type_daily_balance_summary.csv"); p=p[p.type!='No solar']; x=np.arange(3)
    fig,aa=plt.subplots(1,2,figsize=(7.6,2.9),constrained_layout=True)
    a=aa[0]; a.bar(x-.19,p.mean_daily_demand_kwh*30,.36,label="Mean demand",color=COLORS[2])
    a.bar(x+.19,p.monthly_pv_generation_kwh,.36,label="PV generation",color=COLORS[1])
    a.set(title="PV-owner monthly energy",ylabel="Monthly energy (kWh)",ylim=(0,p.monthly_pv_generation_kwh.max()*1.28)); a.legend(frameon=False)
    a=aa[1]; a.bar(x,p.generation_over_mean_demand,.58,color=COLORS[1]); a.axhline(1,color="gray",ls="--",lw=1)
    a.set(title="Generation relative to demand",ylabel="PV generation / demand",ylim=(0,2.5))
    for i,v in enumerate(p.generation_over_mean_demand): a.text(i,v+.06,f"{v:.2f}",ha="center",fontsize=9)
    for a in aa: a.set(xticks=x,xticklabels=p.type.tolist()); a.grid(axis='x',visible=False)
    save(fig,"calibration_solar_energy_balance")

def adoption():
    p=read("results/simulations/pv_adoption_growth/pv_adoption_growth_monte_carlo_profiles.csv",ROOT)
    fig,a=plt.subplots(figsize=(7.6,3.8),constrained_layout=True)
    a.plot(p.hour,p.demand_without_pv_kw_per_household,color="#666666",ls="--",label="Demand without PV")
    ids=["current_pv","pv_plus_010_pct","pv_plus_025_pct","pv_plus_050_pct","pv_plus_100_pct"]
    labels=["Current PV (3.63%)","+10% PV (3.99%)","+25% PV (4.54%)","+50% PV (5.44%)","+100% PV (7.26%)"]
    for i,(name,label,color) in enumerate(zip(ids,labels,["#0057b8","#39834a","#dfad24","#d76b68","#8e6bbd"])):
        a.plot(p.hour,p[f"net_load_{name}_kw_per_household"],color=color,label=label,ls="-" if i==0 else "--",lw=2 if i==0 else 1.5)
    a.axhline(0,color="gray",lw=.8); hours(a); a.set(ylabel="kW per household",title="PV adoption stress tests with Monte Carlo demand")
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
    save(fig,"pv_adoption_growth_monte_carlo_net_load",True)

if __name__ == "__main__":
    plt.rcParams.update(PROFILE_STYLE)
    demand(); solar(); coupling(); adoption()
    manifest=ROOT/'results/figures/calibration/source_hashes.json'
    manifest.write_text(json.dumps(SOURCES,indent=2)+'\n')
    print('Rebuilt seven calibration figures from unchanged saved inputs.')
