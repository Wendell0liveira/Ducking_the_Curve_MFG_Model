"""Source-based, common LFP cycle-wear accounting for saved poster schedules.

This revalues all methods at one replacement-cost rate. It does not claim
that the saved household/BESS policies are optimal at the new wear rate.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_figures import (
    ROOT, POSTER, COLORS, LABELS, METHODS, PCTS, MARKERS,
    source_folder, digest, np, plt, font_manager, Line2D, csv, json,
)

OUT = POSTER / "diagnostics/calibrated_battery_wear"
STEM = "calibrated_cost_vs_recovery"
PRICE = 8550.00
ENERGY = 5.12
DOD = .90
CYCLES = 6000
SALVAGE = 0.
OLD_RATE = .003
WEAR_RATE = (PRICE - SALVAGE) / (2 * ENERGY * DOD * CYCLES)
PRICE_URL = "https://meusolar.com.br/produto/bateria-solar-de-litio-deye-se-g51-pro-b-512kwh-48v-100ah-lifepo4"
MANUAL_URL = "https://deye.com/wp-content/uploads/2026/03/deye-ess-user-manualse-g5.1-pro-b-deen-v05_202603141.pdf"
HIGH_PRICE_URL = "https://www.energyshop.com.br/bateria-estacionaria/bateria-de-litio/bateria-litio-deye-lv-5-12kwh-se-g5-1pro-b-48v"
LOW_STOCK_URL = "https://www.meugerador.com.br/products/bateria-solar-de-litio-deye-se-g5-1-pro-b-5-12kwh-51-2v-100ah-lifepo4"


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [POSTER/"main.pdf", POSTER/"main.tex", POSTER/"results_macros.tex",
                  POSTER/"results_original_weight.json", POSTER/"figures/cost_recovery_detail.pdf"]
    }
    calibration = dict(
        retrieved_on="2026-11-11", currency="BRL", model="Deye SE-G5.1 Pro-B LFP",
        reference_price_brl=PRICE, nominal_energy_kwh=ENERGY,
        depth_of_discharge=DOD, energy_per_test_discharge_kwh=ENERGY*DOD,
        cycle_count=CYCLES, cycle_count_interpretation="Manufacturer minimum at the stated test conditions; not a field-life guarantee",
        tested_end_of_life_soh=.70, tested_temperature_celsius="25 +/- 3",
        tested_charge_discharge_rate_c=.5, salvage_value_brl=SALVAGE,
        lifetime_charge_plus_discharge_kwh=2*ENERGY*DOD*CYCLES,
        wear_rate_brl_per_throughput_kwh=WEAR_RATE,
        equivalent_brl_per_discharged_kwh_in_lossless_model=2*WEAR_RATE,
        old_wear_rate_brl_per_throughput_kwh=OLD_RATE, increase_factor=WEAR_RATE/OLD_RATE,
        formula="(replacement_price - salvage) / (2 * nominal_energy * DoD * cycles)",
        sources=[
            dict(role="Reference battery-only replacement price", url=PRICE_URL,
                 seller="Meu Solar", model="SE-G5.1 Pro-B", cash_price_brl=8550.00,
                 installment_total_brl=9000.00, availability="Listed in stock", terms="Pix; freight/installation/inverter excluded"),
            dict(role="Manufacturer specification", url=MANUAL_URL,
                 publisher="Deye", issue="05, 2026-03-11", pages_one_based=[5,52],
                 extracted_facts="5.12 kWh nominal; at least 6000 cycles at 90% DoD, 0.5C, 25 +/- 3 C, 70% SOH"),
            dict(role="Available-price sensitivity", url=HIGH_PRICE_URL,
                 seller="Energy Shop", model="SE-G5.1PRO-B", cash_price_brl=11888.48,
                 availability="Available in 10 business days"),
            dict(role="Excluded from reference-price selection", url=LOW_STOCK_URL,
                 seller="MeuGerador", model="SE-G5.1 Pro B", cash_price_brl=7948.55,
                 availability="Out of stock on direct page", reason="Search snippet incorrectly suggested in stock; direct page used"),
        ],
        assumptions=[
            "Same reference replacement price per kWh and cycle life for all household, VPP, BMP and BESS batteries; no scale discount",
            "Zero residual value at the selected cycle endpoint; replacement labor, freight and inverter not included",
            "Constant rated capacity during life in the reference linear-throughput model; fading-capacity case reported separately",
            "No calendar-aging, discounting or charging-loss adjustment; this is cycle-wear allocation, not full LCOS",
            "Current replacement-price scenario with original reference-day dispatch costs held fixed; no historical price deflation",
            "Only reported cost accounting changes; saved controls, state paths, capacities and recovery remain unchanged",
            "Household q-squared and quadratic command penalties are excluded from the plotted cost",
            "The old throughput term is replaced, not added a second time",
        ],
    )
    (OUT/"calibration.json").write_text(json.dumps(calibration, indent=2)+"\n")
    scenarios = [
        dict(scenario="reference cash price; constant rated capacity", price_brl=8550., cycles=6000,
             average_capacity_fraction=1., rate=WEAR_RATE),
        dict(scenario="higher available cash quote; constant rated capacity", price_brl=11888.48, cycles=6000,
             average_capacity_fraction=1., rate=11888.48/(2*ENERGY*DOD*CYCLES)),
        dict(scenario="reference price; illustrative linear fade 100% to 70%", price_brl=8550., cycles=6000,
             average_capacity_fraction=.85, rate=WEAR_RATE/.85),
    ]
    save_csv(OUT/"calibration_sensitivity.csv", scenarios)

    saved = json.loads((POSTER/"results_original_weight.json").read_text())
    rows, inputs = [], []
    maximum_throughput_error = maximum_old_cost_error = 0.
    for entry in saved["results"]:
        method, pct = entry["method"], entry["battery_ownership"]
        folder = source_folder(method, pct)
        summary, trajectory = folder/"summary.csv", folder/"trajectory.csv"
        raw = next(csv.DictReader(summary.open()))
        physical, oldwear, throughput = (float(raw[k]) for k in
                                        ["physical_cost", "throughput_cost", "throughput_kwh"])
        old_error = abs(physical + oldwear - entry["common_cost"])
        assert old_error < 1e-10 and abs(oldwear-OLD_RATE*throughput) < 1e-10
        a = np.genfromtxt(trajectory, delimiter=",", names=True)
        dt = np.diff(np.r_[a["hour"], 24.])
        # For distributed fleets this is E[|power|], not |E[power]|.
        measured = float(dt @ a["absolute_power"])
        error = abs(measured-throughput)
        assert error < 1e-9
        maximum_old_cost_error = max(maximum_old_cost_error, old_error)
        maximum_throughput_error = max(maximum_throughput_error, error)
        wear = WEAR_RATE * throughput
        rows.append(dict(
            method=method, battery_ownership_percent=pct,
            energy_dispatch_cost=physical, throughput_kwh=throughput,
            old_battery_wear_cost=oldwear, old_total_cost=entry["common_cost"],
            calibrated_wear_rate=WEAR_RATE, calibrated_battery_wear_cost=wear,
            calibrated_total_cost=physical+wear,
            delta_cost=(WEAR_RATE-OLD_RATE)*throughput,
            higher_price_total_cost=physical+scenarios[1]["rate"]*throughput,
            fading_capacity_total_cost=physical+scenarios[2]["rate"]*throughput,
            recovery_percent=entry["recovery_full_percent"],
            capacity_kwh=float(raw["capacity_kwh"]), power_kw=float(raw["power_kw"]),
        ))
        inputs.extend(dict(path=str(p.relative_to(ROOT)), sha256=digest(p))
                      for p in [summary, trajectory])
    assert len(rows) == 30
    assert all(r["calibrated_battery_wear_cost"] >= r["old_battery_wear_cost"] for r in rows)
    save_csv(OUT/"cost_components.csv", rows)

    font_manager.fontManager.addfont("C:/Windows/Fonts/times.ttf")
    plt.rcParams.update({"font.family":"Times New Roman", "font.size":13,
                        "axes.titlesize":16, "axes.labelsize":14,
                        "axes.spines.top":False, "axes.spines.right":False,
                        "pdf.fonttype":42, "mathtext.fontset":"stix"})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.066, right=.985, bottom=.29, top=.80, wspace=.12)
    fig.suptitle("Cost vs recovery with replacement-based battery wear", fontsize=22, y=.98)
    fig.text(.5, .915,
             f"One common rate for every method: R${WEAR_RATE:.4f}/kWh of charging + discharging ({WEAR_RATE/OLD_RATE:.1f}× the old rate)",
             ha="center", fontsize=14)
    metrics = ["old_total_cost", "calibrated_total_cost"]
    titles = ["Previous cost accounting\nR$0.003/kWh throughput", f"Calibrated cycle-wear accounting\nR${WEAR_RATE:.4f}/kWh throughput"]
    baseline = next(r for r in rows if r["method"]=="baseline")
    values = [r[k] for r in rows for k in metrics]
    span = max(values)-min(values)
    xlim = (min(values)-.035*span, max(values)+.045*span)
    for ax, metric, title in zip(axes, metrics, titles):
        for method in METHODS:
            rr = sorted((r for r in rows if r["method"]==method), key=lambda r:r["battery_ownership_percent"])
            ax.plot([r[metric] for r in rr], [r["recovery_percent"] for r in rr],
                    color=COLORS[method], lw=2.1, label=LABELS[method])
            for r in rr:
                ax.scatter(r[metric], r["recovery_percent"], color=COLORS[method],
                           marker=MARKERS[r["battery_ownership_percent"]], s=68,
                           edgecolor="white", linewidth=.65, zorder=4)
        ax.scatter(baseline[metric], 0, marker="*", s=155,
                   color=COLORS["baseline"], zorder=5, label="No battery")
        ax.axvline(baseline[metric], color=".45", ls=":", lw=1)
        for y in [0,100]: ax.axhline(y, color=".65", lw=.8, zorder=0)
        ax.set(title=title, xlim=xlim, ylim=(-15,118), yticks=np.arange(0,101,20))
        ax.grid(alpha=.18)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.locator_params(axis="x", nbins=5)
        tou=sorted((r for r in rows if r["method"]=="tou"), key=lambda r:r["battery_ownership_percent"])
        shown=next(r for r in reversed(tou) if r["recovery_percent"]>=-15)
        hidden=next(r for r in tou if r["recovery_percent"]< -15)
        f=(-18-shown["recovery_percent"])/(hidden["recovery_percent"]-shown["recovery_percent"])
        tip=shown[metric]+f*(hidden[metric]-shown[metric])
        ax.annotate("",xy=(tip,-18),xytext=(shown[metric],shown["recovery_percent"]),annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>",color=COLORS["tou"],lw=1.8,clip_on=False))
    ownership=[Line2D([],[],color=".3",marker=MARKERS[p],linestyle="none",markersize=7,label=f"{p}%") for p in PCTS]
    axes[0].legend(handles=ownership,title="Battery ownership among PV owners",loc="upper right",ncol=2,
                   frameon=False,fontsize=11.5,title_fontsize=12)
    axes[0].set_ylabel("Duck-curve recovery (%)")
    fig.text(.5,.235,"ToU at 100% ownership: -139.0% recovery, below the displayed range in both panels.",
             ha="center",fontsize=11,color="#a86a00")
    fig.supxlabel("Energy dispatch + battery cycle wear (R$ / population household / day)", y=.195,fontsize=15)
    fig.legend(*axes[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.115),ncol=6,
               frameon=False,fontsize=14,columnspacing=1.8,handlelength=2)
    fig.text(.5,.089,"Reference: R$8,550 replacement / [2 × 5.12 kWh × 90% DoD × 6,000 cycles]; zero salvage.",
             ha="center",fontsize=12)
    fig.text(.5,.057,"Fixed saved schedules, not re-optimized at the new wear rate. Recovery unchanged; q² penalties excluded.",
             ha="center",fontsize=12)
    fig.text(.5,.025,"Price: Meu Solar; cycle conditions: Deye manual issue 05. Quotes checked 11 Nov 2026. Dotted line: no-battery cost.",
             ha="center",fontsize=11,color=".3")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in [fig._suptitle, fig._supxlabel, axes[0].get_legend(), *fig.legends, *fig.texts]:
        bb=artist.get_window_extent(renderer)
        assert bb.x0>=0 and bb.x1<=fig.bbox.width+1 and bb.y0>=0 and bb.y1<=fig.bbox.height+1
    for ext in ["pdf","png"]: fig.savefig(OUT/f"{STEM}.{ext}",dpi=210)
    plt.close(fig)
    assert all(digest(ROOT/p)==h for p,h in protected.items())
    report=dict(
        passed=True, case_count=len(rows), same_wear_rate_every_method=True,
        rate_brl_per_throughput_kwh=WEAR_RATE, q_squared_in_cost=False,
        old_wear_replaced_not_double_counted=True, maximum_old_cost_error=maximum_old_cost_error,
        maximum_individual_throughput_reconstruction_error_kwh=maximum_throughput_error,
        simulations_run=False, policies_reoptimized=False, recovery_unchanged=True,
        warning="BESS curve is the previously optimized BESS policy, not a new optimum for the calibrated cost",
        inputs=inputs, protected_poster_files=protected,
        output_hashes={f"{STEM}.{ext}":digest(OUT/f"{STEM}.{ext}") for ext in ["pdf","png"]},
    )
    (OUT/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Calibrated uniform wear rate:",WEAR_RATE)
    for r in rows:
        if r["battery_ownership_percent"]==10 and r["method"]!="baseline":
            print(json.dumps({k:r[k] for k in ["method","energy_dispatch_cost","calibrated_battery_wear_cost","calibrated_total_cost","recovery_percent"]}))


if __name__=="__main__": main()
