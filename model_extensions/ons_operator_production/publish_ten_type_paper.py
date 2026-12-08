"""Build the ten-type paper from validated results and checked replay paths."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

from ten_type_paper import ATTACHMENT, CHI, COMMON_EXCHANGE, DISPATCH_ENTROPY, EDGES, EXCHANGE_MODEL, LEGACY_STUDY, P0, PV_SHARES, REFRESH_DISPATCH, ROOT, STUDY
from ten_type_paper import attachment_path, average, cemig, core_path, np, read_summary, reference_power, tariff, terms
from campaign import JULIA
from new_pv_battery_threshold import score
from plot_ten_type_pilot import render_plots
from plot_ten_type_calibration import render as calibration
from publish_cemig_recalibration import block, edit, run_build

sys.path.insert(0,str(ROOT/"paper"))
import render_comparison as plots
import matplotlib.pyplot as plt

PUBLICATION=STUDY/"publication"
PAPER=PUBLICATION/"paper"
FIGURES=PAPER/"figures"
RESULTS=FIGURES/"results_study"
SECTIONS=PAPER/"sections"
TABLES=PAPER/"tables"
LABELS={"baseline":"No battery","tou":"ToU","mfg":"MFG","vpp":"VPP","bess":"BESS"}


def table(name, layout, header, rows, caption, label):
    text=[r"\begin{table}[H]\centering\small",rf"\begin{{tabular}}{{{layout}}}",
          r"\toprule",header+r"\\",r"\midrule"]
    text.extend(" & ".join(row)+r"\\" for row in rows)
    text.extend([r"\bottomrule",r"\end{tabular}",rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",r"\end{table}"])
    (TABLES/name).write_text("\n".join(text)+"\n",encoding="utf-8")


def trajectory(case, method):
    return np.genfromtxt(case/method/"trajectory.csv",delimiter=",",names=True)


def reference_plots():
    """Create the five-point MFG and VPP comparison from the paper's saved cases."""
    def series(case,method):
        q=trajectory(case,method)
        prices=np.genfromtxt(case/method/"dispatch.csv",delimiter=",",names=True)
        return average(q["Q"],q["hour"]),prices["price"]

    case=core_path(P0,25)
    base,base_price=series(case,"baseline")
    baseline=terms(base,base)["shape_stress"]
    base_cost=float(read_summary(case/"baseline/summary.csv")["common_cost"])
    rows=[]
    profiles={}
    for pct in plots.SHARES:
        case=core_path(P0,pct)
        for method in ("mfg","vpp"):
            q,price=series(case,method)
            profiles[method,pct]=(q,price)
            cost=float(read_summary(case/method/"summary.csv")["common_cost"])
            attenuation=100*(1-terms(q,base)["shape_stress"]/baseline)
            rows.append(dict(method=method,cost_brl_per_household_day=cost,attenuation_pct=attenuation))
    output=PUBLICATION/"reference_plots"
    output.mkdir(exist_ok=True,parents=True)
    with plt.rc_context():
        render_plots(output,rows,profiles,base,base_price,base_cost)


def household(case, include_vpp):
    dest=STUDY/"mechanisms"/case.name/"band5"
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(case/"mfg/solution.npz") as result:
        signals={"mfg":result["signal"].copy(),"tou":tariff()}
    if include_vpp:
        with np.load(case/"vpp/solution.npz") as result:
            active=np.flatnonzero(result["weights"]>1e-10)
            weights=result["weights"][active].copy()
            assert abs(1-weights.sum()) < 1e-9
            weights /= weights.sum()
            for i in active:
                signals[f"vpp_{i}"]=result["policy_signals"][i]
    filenames=[]
    changed=False
    for name,signal in signals.items():
        path=dest/(name+".csv")
        changed |= not path.exists() or not np.array_equal(signal,np.loadtxt(path,delimiter=","))
        np.savetxt(path,signal,delimiter=",")
        filenames.append(str(path))
    if changed or not all((dest/(name+"_power.csv")).exists() for name in signals):
        replay_households(case,dest,"5",filenames)
    demand=np.loadtxt(dest/"demand_paths.csv",delimiter=",")[:,:-1]
    power={name:np.loadtxt(dest/(name+"_power.csv"),delimiter=",") for name in signals}
    if include_vpp:
        draws=np.random.default_rng(20261025).random(len(demand))
        assigned=np.searchsorted(np.cumsum(weights),draws)
        power["vpp"]=np.stack([power[f"vpp_{i}"] for i in active])[assigned,np.arange(len(demand))]
    with (STUDY/"fleet.csv").open() as stream:
        pv=float(list(csv.DictReader(stream))[4]["pv_kwp"])
    return demand,power,pv


def replay_households(case,destination,bands,signals):
    script=ROOT/"model_extensions/ons_operator_production/ten_type_replay.jl"
    env=os.environ.copy()
    env["JULIA_LOAD_PATH"]=os.pathsep.join(("@", "@stdlib"))
    subprocess.run([JULIA,"--startup-file=no","--project="+str(ROOT),"--threads=3",str(script),
        str(case/"households_production"),str(destination),bands,*map(str,signals)],env=env,check=True)


@plt.rc_context(plots.PROFILE_STYLE)
def household_figures(*, synchronization=True, output=RESULTS):
    case=core_path(P0,25)
    demand,power,pv=household(case,True)
    solar=pv*plots.solar_profile()
    sample=int(np.argmin(abs(solar.sum()/demand.sum(axis=1)-.9)))
    base=demand[sample]-solar
    t=np.arange(1000)*.024
    ts=np.r_[t,24.]
    curves={}
    for method in ("mfg","tou","vpp"):
        z=power[method][sample]
        soc=np.r_[0.,.024*np.cumsum(z)]
        assert min(soc)>-1e-8 and max(soc)<2*pv+1e-8 and max(abs(z))<=pv+1e-8
        curves[method]=(base+z,z,soc)
    labels=("Grid exchange\n(kW)","Battery power\n(kW)","Stored energy\n(kWh)")
    fig,axes=plt.subplots(4,1,figsize=(7.3,5.8),sharex=True,layout="constrained")
    for i,(ax,series,label) in enumerate(zip(axes,[trajectory(case,"mfg")["market_price"],*curves["mfg"]],
                                              ["Price\n(R$/kWh)",*labels])):
        ax.plot(ts if i==3 else t,series,lw=2.1,color=plots.PROFILE_COLORS["mfg" if i else "bess"],
                label="With battery")
        plots.style_profile(ax,zero=i in (1,2))
        ax.set(ylabel=label,xlim=(0,24),xticks=np.arange(0,25,4))
    axes[1].plot(t,base,"--",color=plots.PROFILE_COLORS["baseline"],lw=1.45,label="No battery")
    axes[1].legend(loc="lower right",ncol=2)
    axes[-1].set_xlabel("Hour of day")
    fig.savefig(output/"01_mfg_household.pdf")
    plt.close(fig)

    plots.household(output,paths=(base,curves))

    if not synchronization:
        return
    case=core_path(P0,100)
    _,power,pv=household(case,False)
    fig=plt.figure(figsize=(8.2,6.7),layout="constrained")
    grid=fig.add_gridspec(3,2)
    for i,method in enumerate(("tou","mfg")):
        ax=fig.add_subplot(grid[0,i])
        ax.imshow(power[method]/pv,aspect="auto",extent=(0,24,len(power[method]),0),
                  vmin=-1,vmax=1,cmap="RdBu_r",interpolation="nearest")
        ax.tick_params(length=0,pad=5)
        ax.set_title(f"({chr(97+i)}) {LABELS[method]} schedules",loc="left",weight="bold")
        ax.set(xlabel="Hour of day",
               xticks=[0,6,12,18,24],
               ylabel="Matched households" if i==0 else None)
    ax=fig.add_subplot(grid[1,:])
    for method in ("tou","mfg"):
        ax.plot(t,trajectory(case,method)["power"],label=LABELS[method],color=plots.PROFILE_COLORS[method])
    plots.style_profile(ax)
    ax.set_title("(c) Aggregate battery power",loc="left",weight="bold")
    ax.set(xlim=(0,24),xticks=[0,6,12,18,24],ylabel="kW / household")
    ax.legend()
    for i in (0,1):
        ax=fig.add_subplot(grid[2,i])
        for method in ("baseline","tou","mfg"):
            q=average(trajectory(case,method)["Q"],t)
            ax.plot(EDGES[1:-1] if i==0 else EDGES[:-1],np.diff(q)*12 if i==0 else q,
                    color=plots.PROFILE_COLORS[method],ls=":" if method=="baseline" else "-")
        plots.style_profile(ax,zero=i==0)
        ax.set_title(["(d) Five-minute ramps","(e) Evening net demand"][i],loc="left",weight="bold")
        ax.set(ylabel=["kW / household / h","kW / household"][i],xlabel="Hour of day",
               xlim=(0,24) if i==0 else (17,22))
    fig.savefig(FIGURES/"mechanism_comparisons/synchronization.pdf")
    plt.close(fig)


def calibration_stage():
    shutil.copytree(ROOT/"paper",PAPER,dirs_exist_ok=True,ignore=shutil.ignore_patterns(
        "tmp",".codex_tmp",".vscode","__pycache__","*.aux","*.log","*.bbl","*.blg","*.out"))
    files={str(path.relative_to(PAPER)):hashlib.sha256(path.read_bytes()).hexdigest()
           for path in PAPER.rglob("*") if path.is_file() and (ROOT/"paper"/path.relative_to(PAPER)).is_file()}
    (PUBLICATION/"source_hashes.json").write_text(json.dumps(files,indent=2))
    backup=PUBLICATION/"paper_before_ten_types.zip"
    calibration_section=SECTIONS/"06_calibration.tex"
    if not COMMON_EXCHANGE and backup.exists() and r"\input{tables/ten_pv_types}" in calibration_section.read_text(encoding="utf-8"):
        activated=json.loads((PUBLICATION/"activated_tex_hashes.json").read_text())
        with zipfile.ZipFile(backup) as archive:
            for name in archive.namelist():
                path=ROOT/name
                if path.suffix!=".tex" or not path.is_relative_to(ROOT/"paper"):
                    continue
                relative=path.relative_to(ROOT/"paper")
                if files.get(str(relative))!=activated.get(str(relative)):
                    raise RuntimeError(f"Generated manuscript source changed after activation: {path}")
                (PAPER/relative).write_bytes(archive.read(name))
    plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    edit(SECTIONS/"appendix_dispatch_regularization.tex",lambda t:re.sub(
        r"(The entropy coefficient is \$\\mu=)[0-9.]+",lambda m:m[1]+f"{DISPATCH_ENTROPY:g}",t,count=1))
    calibration(PAPER)
    if COMMON_EXCHANGE:
        power=reference_power()
        calibration_text=rf"""We charge 0.003~R\$/kWh of battery throughput for wear. At each ownership
rate $f$, all ten battery-owning types use the same coefficient
\[
 \gamma_f=\frac{{\chi_f}}{{\sum_k\pi_kP_k^2}}, \qquad
 \chi_f=\frac{{{cemig.EXCHANGE_NUMERATOR:.6f}}}{{p_0 f}} .
\]
Here $p_0$ is the current PV share and $\pi_k$ is type $k$'s share among
PV owners. The denominator is the probability-weighted mean of squared
battery power, equal to $({power:.4f}~\mathrm{{kW}})^2$. This preserves
the fleet's average inverse quadratic curvature from the size-normalized
calibration. We use the same coefficient for ToU, MFG and VPP at each
ownership rate. Households without a battery have zero exchange penalty.
"""
        edit(calibration_section,lambda t:block(t,"We charge 0.003",r"\subsection{Time-of-Use Tariff}",
                                                  calibration_text))
        appendix=SECTIONS/"appendix_results_validation.tex"
        edit(appendix,lambda t:block(t,"Battery owners use the common reference coefficient"
            if "Battery owners use the common reference coefficient" in t else "All households use the fixed exchange coefficient",
            "MFG equilibria are solved",rf"""Battery owners use the common reference coefficient
$\gamma_{{0.25}}={CHI/power**2:.6f}$ for every new-PV size and attachment rate.
It is calibrated at 25\% battery ownership among current PV owners. Each
battery has $E_k=2K_k$ kWh and $P_k=K_k$ kW for PV capacity $K_k$ kWp.
ToU uses the bill-matched tariff from the main comparison. MFG uses
1,000 household time intervals, $141\times141$ states and 288 regional
dispatch intervals."""))


def reference_text(rows, checks):
    ref={r["method"]:r for r in rows if r["pv_share"]==P0 and r["battery_ownership"]==100}
    base,mfg,vpp,tou,bess=(ref[name] for name in ("baseline","mfg","vpp","tou","bess"))
    ratio=100*(base["shape_stress"]-mfg["shape_stress"])/(base["shape_stress"]-vpp["shape_stress"])
    recovery=100*(base["common_cost"]-mfg["common_cost"])/(base["common_cost"]-bess["common_cost"])
    reduction=100*(1-mfg["maximum_absolute_ramp"]/tou["maximum_absolute_ramp"])
    headline=rf"""At current PV adoption and full battery uptake, MFG achieves {ratio:.1f}\%
of VPP's duck-curve improvement and {recovery:.1f}\% of BESS operating cost
savings. The largest five-minute ramp is {reduction:.1f}\% smaller under
MFG than under the fixed tariff."""
    abstract_context = ("The simulations use ten PV and battery sizes calibrated to ANEEL installation counts "
                        "and a common quadratic exchange coefficient across sizes. " if COMMON_EXCHANGE else
                        "The simulations use ten PV and battery sizes calibrated to ANEEL installation counts. ")
    edit(PAPER/"main.tex",lambda t:block(t,"The simulations use ten PV" if "The simulations use ten PV" in t
        else "On the modeled day,",r"\end{abstract}",abstract_context+headline))
    edit(SECTIONS/"08_conclusion.tex",lambda t:block(t,"The MFG price links",
        "When batteries go to new PV systems" if "When batteries go to new PV systems" in t else "When only new PV systems",
        "The MFG price links household incentives to constrained regional hydrothermal dispatch. "+headline))
    ramp=rf"""The largest five-minute net-demand ramp at full ownership is
{tou['maximum_absolute_ramp']:.3f}~kW per household per hour under ToU and
{mfg['maximum_absolute_ramp']:.3f} under MFG."""
    edit(SECTIONS/"07_mechanism_results.tex",lambda t:block(t,"The largest five-minute net-demand ramp",
        "Tariff transitions",ramp).replace("medium-PV","4.815-kWp PV"))
    edit(SECTIONS/"07_operation_results.tex",lambda t:t.replace("medium-PV","4.815-kWp PV"))
    section=SECTIONS/"07_penetration_results.tex"
    def replace_penetration_ramp(t):
        if "The largest five-minute net-demand ramp" in t:
            t=re.sub(r"The largest five-minute net-demand ramp at full ownership is.*? under MFG\.",
                     lambda _: ramp,t,count=1,flags=re.S)
        else:
            t=block(t,"At full\nownership the largest",r"Figure~\ref{fig:household-synchronization}",ramp)
        return t
    edit(section,replace_penetration_ramp)
    best=min((r for r in rows if r["method"]=="tou" and r["pv_share"]==P0),key=lambda r:r["shape_stress"])
    best_vpp=min((r for r in rows if r["method"]=="vpp" and r["pv_share"]==P0),key=lambda r:r["shape_stress"])
    vpp_turn=rf"""
The VPP shape score reaches its minimum on the grid at
{best_vpp['battery_ownership']}\% ownership. From that point to full ownership,
the operating cost falls from {best_vpp['common_cost']:.4f} to
{vpp['common_cost']:.4f}~R\$ per household per day and the shape score rises
from {best_vpp['shape_stress']:.3f} to {vpp['shape_stress']:.3f}. The flatness
term falls from {best_vpp['shape_flatness']:.4f} to {vpp['shape_flatness']:.4f},
and the weighted five-minute ramp term rises from {best_vpp['shape_ramp']:.4f}
to {vpp['shape_ramp']:.4f}, mainly in the late evening. The VPP objective
combines the collective retail bill and local household costs.
""" if best_vpp["battery_ownership"]<100 else ""
    endpoint_audit=STUDY/"vpp_endpoint_audit"
    refined_paths=[endpoint_audit/f"ownership_{pct}_seed_{pct}/audit.json" for pct in (95,100)]
    if vpp_turn and all(path.is_file() for path in refined_paths):
        refined=[json.loads(path.read_text()) for path in refined_paths]
        if all(row["fresh_hjb_gap"]<1e-8 for row in refined):
            vpp_turn=vpp_turn.rstrip()+rf""" Re-solving the 95\% and 100\% cases
with fresh response gaps below $10^{{-8}}$ gave shape scores of
{refined[0]['shape_stress']:.3f} and {refined[1]['shape_stress']:.3f}, respectively.
"""
    blends=endpoint_audit/"endpoint_blend_check.csv"
    if vpp_turn and blends.is_file():
        with blends.open() as stream:
            tested=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(stream)]
        smoothest=min(tested,key=lambda row:row["shape_stress"])
        increment=smoothest["collective_bill_objective"]-tested[0]["collective_bill_objective"]
        if increment>0:
            vpp_turn=vpp_turn.rstrip()+rf""" A feasible policy mixture at full
ownership scored {smoothest['shape_stress']:.3f} with an increase of {increment:.6f}~R\$
per household per day in the VPP objective. The shape score is sensitive
among these nearly equal-objective schedules.
"""
    if COMMON_EXCHANGE and vpp_turn and not REFRESH_DISPATCH:
        experiment=LEGACY_STUDY/"common_exchange_sensitivity"
        mixture=experiment/"vpp_evening_ramp/full_ownership_policy_mix.csv"
        endpoints=[(core_path(P0,pct)/"vpp/solution.npz",
                    experiment/f"pvowner{pct}pct/vpp/solution.npz") for pct in (90,100)]
        if mixture.is_file() and all(src.is_file() and current.read_bytes()==src.read_bytes()
                                    for current,src in endpoints):
            with mixture.open(newline="") as stream:
                trials={float(row["fraction_on_90pct_policy"]):row for row in csv.DictReader(stream)
                        if row["coefficient"]=="common"}
            reduction=100*(1-float(trials[.1]["evening_ramp_score"])/float(trials[0.]["evening_ramp_score"]))
            increment=float(trials[.1]["objective_change"])
            vpp_turn=vpp_turn.rstrip()+rf""" At full battery ownership, assigning
10\% of each type the policy from the 90\% case reduced the evening
ramp term by {reduction:.1f}\%. Repricing this feasible mixture raised the VPP
objective by {increment:.6f}~R\$ per household per day.
"""
    tou_cost=(rf"It costs {tou['common_cost']:.4f}~R\$ per household per day."
              if tou["operator_feasible"] else "The corresponding demand path has no feasible regional dispatch.")
    edit(section,lambda t:t[:t.index("At full ownership, the shape score" if
        "At full ownership, the shape score" in t else "At full ownership, MFG lowers")]+rf"""At full ownership, the shape score of {base['shape_stress']:.3f} without
batteries falls to {mfg['shape_stress']:.3f} under MFG and {vpp['shape_stress']:.3f}
under VPP. MFG costs {mfg['common_cost']:.4f}~R\$ per household per day.
The corresponding BESS cost is {bess['common_cost']:.4f}~R\$.
{headline}
{vpp_turn}

The lowest ToU shape score on the ownership grid is {best['shape_stress']:.3f},
at {best['battery_ownership']}\% ownership. At full ownership, ToU has
a shape score of {tou['shape_stress']:.3f}. {tou_cost}
""")
    matching=json.loads((STUDY/"matching_checks.json").read_text())
    bill=rf"({matching['mfg_reference_bill_brl']:.4f}~R\$ per household per day)"
    edit(SECTIONS/"06_calibration.tex",lambda t:re.sub(
        r"\(\d+(?:\.\d+)?~R\\\$ per household per day\)",lambda _:bill,t,count=1))
    def scientific(number):
        coefficient,exp=f"{number:.2e}".split("e")
        return "$"+rf"{coefficient}\times10^{{{int(exp)}}}$"
    baseline_proof=("At each PV share, dispatch is evaluated at the fixed no-battery demand profile.\n"
                    if REFRESH_DISPATCH else "Baseline, BESS and BMP use the verified solutions for identical no-storage\ndemand paths and aggregate storage ratings. ")
    edit(SECTIONS/"appendix_results_validation.tex",lambda t:block(t,"Regional dispatch is feasible",
        r"\input{tables/regularization_lp_comparison}",
        rf"""Regional dispatch is feasible for {checks['core_dispatch_feasible']} of
{checks['core_records']} records on the scenario and dense ownership grids.
The largest MFG price residual is {scientific(checks['max_mfg_residual'])}
R\$/kWh. The largest MFG, VPP and BESS gaps are
{scientific(checks['max_mfg_gap'])}, {scientific(checks['max_vpp_gap'])}
and {scientific(checks['max_bess_gap'])} R\$/household/day, respectively.
{baseline_proof}The VPP response-gap tolerance
is $10^{{-6}}$ R\$/household/day, as in the ten-type pilot.

The regional LP checks {checks['same_demand_lp_cases']} final net-demand
profiles. The largest absolute physical cost difference is
{checks['max_lp_cost_difference_pct']:.5f}\%, and the largest mean absolute
price difference is {checks['max_lp_price_mae']:.6f} R\$/kWh."""))
    with (STUDY/"same_demand_lp.csv").open() as stream:
        records=[r for r in csv.DictReader(stream) if r["penetration"]=="100"]
    data=[[LABELS[r["method"]],f"{float(r['lp_cost']):.5f}",f"{float(r['smooth_physical_cost']):.5f}",
           f"{float(r['signed_cost_difference_pct']):+.5f}"] for r in records]
    table("regularization_lp_comparison.tex","lrrr",r"Case & Regional LP & Smooth dispatch & Difference (\%)",
        data,r"Physical dispatch costs at full ownership, in R\$/household/day.","tab:regularized-results")


@plt.rc_context(plots.PROFILE_STYLE)
def growth(rows, checks):
    thresholds=[json.loads((attachment_path(s,0).parent/"thresholds.json").read_text()) for s in PV_SHARES[1:]]
    columns=[]
    fixed_tariff_findings=[]
    above_target=[]
    for row in thresholds:
        brackets=", ".join(rf"({p['failing_percent']:.1f}, {p['passing_percent']:.1f}]\%"
                           for p in row["mfg_crossings"]) or "No passing bracket"
        columns.append([rf"{100*row['pv_share']:g}\%",brackets,rf"{row['optimal_attachment_percent']:.1f}\%",
                        rf"{row['minimum_pct_reference']:.1f}\%"])
        adoption=rf"{100*row['pv_share']:g}\%"
        intervals=row["tou_passing_intervals_percent"]
        if intervals:
            rates=" or ".join(rf"{lo:.1f}--{hi:.1f}\%" for lo,hi in intervals)
            fixed_tariff_findings.append(rf"At {adoption} PV, ToU meets the target over {rates} attachment.")
        else:
            above_target.append(adoption)
    if above_target:
        shares=" and ".join(above_target)
        fixed_tariff_findings.append(f"At {shares} PV, ToU exceeds the target at every attachment rate.")
    table("new_pv_battery_threshold.tex","lrrr",
          r"PV adoption & MFG passing bracket & Best ToU uptake & Minimum ToU $D/D_0$",
          columns,"Failing and passing battery attachment rates for the current-PV shape target.",
          "tab:new-pv-threshold")
    ends={r["method"]:r for r in rows if r["pv_share"]==.1 and r["attachment_percent"]==100}
    detail=rf"""At 10\% PV and full battery attachment, the shape score is
{ends['mfg']['score']:.3f} under MFG and {ends['tou']['score']:.3f} under ToU,
against {thresholds[0]['reference_score']:.3f} at current PV without batteries."""
    base=trajectory(core_path(P0,25),"baseline")
    baseline_terms=score(average(base["Q"],base["hour"]))
    tou=trajectory(attachment_path(.10,100),"tou")
    ramp_squares=np.diff(average(tou["Q"],tou["hour"]))**2
    tariff_steps=EDGES[1:-1][np.diff(tariff())!=0]
    near_step=np.min(abs(EDGES[1:-1,None]-tariff_steps),axis=1)<=1/6+1e-10
    near_share=100*ramp_squares[near_step].sum()/ramp_squares.sum()
    decomposition=rf"""Under ToU the flatness term changes from
{baseline_terms['flatness']:.3f} to {ends['tou']['flatness']:.3f}, and the weighted
ramping term changes from {baseline_terms['ramping']:.3f} to {ends['tou']['ramping']:.3f}.
{near_share:.1f}\% of that ramping term occurs within ten minutes of a tariff change."""
    section=SECTIONS/"07_pv_growth_results.tex"
    stop="\n".join([r"\begin{figure}[H]\centering",
                    r"\includegraphics[width=\linewidth]{results_study/09_pv_net_demand_profiles.pdf}"])
    edit(section,lambda t:block(t,r"Table~\ref{tab:new-pv-threshold} gives" if r"Table~\ref{tab:new-pv-threshold} gives" in t
        else r"At 5\% PV, the first tested",stop,
        r"""Table~\ref{tab:new-pv-threshold} gives the MFG threshold brackets and the
lowest ToU shape score at each PV share. The bracket spans at most half a
percentage point. """+" ".join(fixed_tariff_findings)+r"""

\input{tables/new_pv_battery_threshold}

Figure~\ref{fig:new-pv-profiles} compares demand at full attachment. """+detail+" "+decomposition))
    edit(SECTIONS/"08_conclusion.tex",lambda t:block(t,"When batteries go to new PV systems"
        if "When batteries go to new PV systems" in t else "When only new PV systems","The convex potential",
        r"When batteries go to new PV systems, Table~\ref{tab:new-pv-threshold} gives the uptake needed to meet the current-PV shape target. "+detail))
    appendix=SECTIONS/"appendix_results_validation.tex"
    edit(appendix,lambda t:block(t,"All positive-storage MFG cases" if "All positive-storage MFG cases" in t
        else "The 26 positive-storage","At the fixed ToU tariff",
        "All positive-storage MFG cases meet the price residual and fresh-response tolerances. "
        f"Regional dispatch is feasible for {checks['attachment_dispatch_feasible']} of "
        f"{checks['attachment_records']} attachment records.")
        .replace("bracket to at most one percentage point.","bracket to at most half a percentage point.")
        .replace("in $a$. Independent solves at the seven policy shares verify this identity\nwithin $10^{-10}$ kW/household. We compute every passing interval of the\nquadratic and check ToU feasibility with independent LPs. Dispatch was feasible in 58 of 58 new method records.",
                 r"in $a$. We propagate the endpoint ToU policy and reweight its forward law. The saved trajectories satisfy this affine identity within $10^{-10}$ kW/household."))
    fig,axes=plt.subplots(1,3,figsize=(8.2,3.4),sharex=True,sharey=True,layout="constrained")
    for ax,share in zip(axes,PV_SHARES[1:]):
        plots.style_profile(ax)
        ax.plot(EDGES[:-1],average(base["Q"],base["hour"]),ls="--",color=plots.PROFILE_COLORS["baseline"],label="Current PV, no battery")
        for name in ("baseline","mfg","tou"):
            q=trajectory(attachment_path(share,100),name)
            ax.plot(EDGES[:-1],average(q["Q"],q["hour"]),color=plots.PROFILE_COLORS[name],label=LABELS[name],
                    lw=1.35 if name=="baseline" else 1.9)
        ax.set_title(f"{100*share:g}% PV",loc="left",weight="bold")
        ax.set(xlabel="Hour of day",xlim=(0,24),xticks=[0,6,12,18,24])
    axes[0].set_ylabel("Net demand (kW per household)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4)
    fig.savefig(RESULTS/"09_pv_net_demand_profiles.pdf")
    plt.close(fig)


def publish():
    checks=json.loads((STUDY/"validation.json").read_text())
    assert checks["passed"]
    if COMMON_EXCHANGE:
        assert checks["exchange_model"]=="common"
    if REFRESH_DISPATCH:
        assert checks["entropy"]==DISPATCH_ENTROPY
    calibration_stage()
    plots.STUDY,plots.GROWTH=STUDY,ATTACHMENT
    rows=json.loads((STUDY/"summary.json").read_text())
    growth_rows=json.loads((ATTACHMENT/"summary.json").read_text())
    plots.aggregate_profiles(RESULTS)
    plots.cost_shape_score(RESULTS)
    plots.tariff_curve(FIGURES)
    plots.attachment_shape_score(RESULTS)
    plots.attachment_cost(RESULTS)
    reference_plots()
    household_figures()
    reference_text(rows,checks)
    growth(growth_rows,checks)
    if COMMON_EXCHANGE and REFRESH_DISPATCH:
        readme=PAPER/"README.md"
        edit(readme,lambda t:re.sub(r"The campaign writes results under .*?\. It checks",
            lambda _:f"The campaign uses dispatch entropy `{DISPATCH_ENTROPY:g}` and writes results under "
            f"`results/simulations/{STUDY.name}/` and `results/simulations/{ATTACHMENT.name}/`. It checks",t,count=1))
    if not COMMON_EXCHANGE:
        (PAPER/"README.md").write_text(
        "# Ducking the Curve\n\n"
        "`main.tex` is the editable manuscript and `main.pdf` is the compiled paper.\n\n"
        "The manuscript uses the ten ANEEL PV capacity bands calibrated in the current-PV pilot. "
        "The numbered paper scenarios and the 5 percentage-point ownership sweep use the same "
        "battery capacity-to-PV and power-to-PV ratios. The new-PV experiment holds the "
        "reference fleet fixed and assigns batteries within the new cohorts. "
        "The fixed tariff retains the Cemig B1 residential price differences and matches "
        "the no-battery reference bill at the 25% MFG price.\n\n"
        "Run the campaign from the project root with:\n\n"
        "\x60\x60\x60powershell\npython model_extensions/ons_operator_production/finish_ten_type_paper.py\n\x60\x60\x60\n\n"
        "The campaign writes ten-type results under "
        "\x60results/simulations/paper_cemig_ten_types/\x60 and "
        "\x60results/simulations/new_pv_cemig_ten_types/\x60. "
        "It validates the regional dispatch, household balance, and threshold brackets, "
        "then rebuilds the staged paper with pdfLaTeX and BibTeX. "
        "The Overleaf package is `exports/overleaf/ducking_the_curve_ten_types.zip`.\n",
        encoding="utf-8")
    pages=run_build(PAPER,bibliography=True)
    review=PUBLICATION/"review"
    review.mkdir(exist_ok=True)
    for old_page in review.glob("page-*.png"):
        old_page.unlink()
    subprocess.run(["pdftoppm","-scale-to","1000","-png",str(PAPER/"main.pdf"),str(review/"page")],check=True)
    assert len(list(review.glob("page-*.png")))==pages
    with zipfile.ZipFile(PUBLICATION/"ducking_the_curve_ten_types.zip","w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(overleaf_sources()):
            z.write(path,path.relative_to(PAPER))
    (PUBLICATION/"build.json").write_text(json.dumps(dict(
        pages=pages,numerical_validation=True,exchange_model=EXCHANGE_MODEL,entropy=DISPATCH_ENTROPY),indent=2))


def overleaf_sources():
    files={PAPER/"arxiv.sty",PAPER/"references.bib",RESULTS/"08_new_pv_cost.pdf"}
    pending=[PAPER/"main.tex"]
    while pending:
        path=pending.pop()
        if path in files:
            continue
        files.add(path)
        source=path.read_text(encoding="utf-8")
        pending.extend(PAPER/(name+".tex") for name in re.findall(r"\\input\{([^}]+)\}",source))
        files.update(FIGURES/name for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",source))
    return files


def activate():
    status=json.loads((PUBLICATION/"build.json").read_text())
    assert status["numerical_validation"]
    original=json.loads((PUBLICATION/"source_hashes.json").read_text())
    target_paper=ROOT/"paper"
    changed={}
    for staged in PAPER.rglob("*"):
        if not staged.is_file() or staged.suffix not in (".tex",".md",".pdf",".png"):
            continue
        name=str(staged.relative_to(PAPER))
        destination=target_paper/name
        digest=hashlib.sha256(staged.read_bytes()).hexdigest()
        if digest==original.get(name):
            continue
        if destination.exists():
            current=hashlib.sha256(destination.read_bytes()).hexdigest()
            if current==digest:
                continue
            if current!=original.get(name):
                raise RuntimeError(f"Paper source changed during the build: {destination}")
        changed[destination]=staged
    changed[ROOT/"output/pdf/ducking_the_curve_regional_operator.pdf"]=PAPER/"main.pdf"
    changed[ROOT/"exports/overleaf/ducking_the_curve_ten_types.zip"]=PUBLICATION/"ducking_the_curve_ten_types.zip"
    backup=PUBLICATION/"paper_before_ten_types.zip"
    if not backup.exists():
        with zipfile.ZipFile(backup,"w",zipfile.ZIP_DEFLATED) as z:
            for path in changed:
                if path.exists():
                    z.write(path,path.relative_to(ROOT))
    tex_hashes={str(path.relative_to(PAPER)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in PAPER.rglob("*.tex")}
    (PUBLICATION/"activated_tex_hashes.json").write_text(json.dumps(tex_hashes,indent=2))
    for dest,source in changed.items():
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix(dest.suffix+".ten-type")
        shutil.copyfile(source,tmp)
        os.replace(tmp,dest)
    status["activated"]=True
    (PUBLICATION/"build.json").write_text(json.dumps(status,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_mutually_exclusive_group()
    commands.add_argument("--calibration-only",action="store_true")
    commands.add_argument("--reference-only",action="store_true")
    commands.add_argument("--activate",action="store_true")
    args=parser.parse_args()
    if args.calibration_only:
        calibration_stage()
    elif args.reference_only:
        reference_plots()
    elif args.activate:
        activate()
    else:
        publish()
