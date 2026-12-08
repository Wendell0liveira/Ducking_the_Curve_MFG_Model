"""Compare cost accounting for saved poster schedules, without re-optimization."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_figures import (
    POSTER, ROOT, COLORS, LABELS, METHODS, PCTS, MARKERS,
    source_folder, digest, np, plt, font_manager, Line2D, csv, json,
)

OUT = POSTER / "diagnostics/energy_battery_cost"
WEAR_RATE = .003
STEM = "energy_vs_energy_plus_battery_operation"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    saved = json.loads((POSTER / "results_original_weight.json").read_text())
    rows, sources = [], []
    maximum_cost_error = maximum_throughput_error = 0.
    for entry in saved["results"]:
        method, pct = entry["method"], entry["battery_ownership"]
        folder = source_folder(method, pct)
        path = folder / "summary.csv"
        raw = next(csv.DictReader(path.open()))
        physical, battery, throughput = (float(raw[k]) for k in
                                         ["physical_cost", "throughput_cost", "throughput_kwh"])
        cost_error = abs(physical + battery - entry["common_cost"])
        assert cost_error < 1e-10
        assert abs(battery - WEAR_RATE * throughput) < 1e-10
        trajectory = folder / "trajectory.csv"
        a = np.genfromtxt(trajectory, delimiter=",", names=True)
        dt = np.diff(np.r_[a["hour"], 24.])
        # Household expected absolute power is retained. Taking abs(mean power)
        # would undercount concurrent charge/discharge across households.
        measured = float(dt @ a["absolute_power"])
        throughput_error = abs(measured - throughput)
        assert throughput_error < 1e-9
        maximum_cost_error = max(maximum_cost_error, cost_error)
        maximum_throughput_error = max(maximum_throughput_error, throughput_error)
        rows.append(dict(method=method, battery_ownership_percent=pct,
                         energy_dispatch_cost=physical,
                         battery_operation_cost=battery, throughput_kwh=throughput,
                         energy_plus_battery_cost=physical + battery,
                         recovery_percent=entry["recovery_full_percent"]))
        sources.extend(dict(path=str(p.relative_to(ROOT)), sha256=digest(p))
                       for p in [path, trajectory])
    with (OUT / "cost_components.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    font_manager.fontManager.addfont("C:/Windows/Fonts/times.ttf")
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13,
                         "axes.titlesize": 16, "axes.labelsize": 14,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.072, right=.985, bottom=.25, top=.81, wspace=.10)
    fig.suptitle("Cost vs duck-curve recovery", fontsize=22, y=.98)
    fig.text(.5, .91, "Same saved schedules; only cost accounting changes. Household q² penalties excluded.",
             ha="center", fontsize=14)
    metrics = ["energy_dispatch_cost", "energy_plus_battery_cost"]
    titles = ["Energy dispatch only", "Energy dispatch + battery operation\n(current poster metric)"]
    low, high = -15., 118.
    min_cost = min(r[k] for r in rows for k in metrics)
    max_cost = max(r[k] for r in rows for k in metrics)
    xmin, xmax = min_cost - .0014, max_cost + .0014
    for ax, metric, title in zip(axes, metrics, titles):
        for method in METHODS:
            values = sorted((r for r in rows if r["method"] == method),
                            key=lambda r: r["battery_ownership_percent"])
            ax.plot([r[metric] for r in values], [r["recovery_percent"] for r in values],
                    color=COLORS[method], lw=2, label=LABELS[method])
            for r in values:
                ax.scatter(r[metric], r["recovery_percent"], color=COLORS[method],
                           marker=MARKERS[r["battery_ownership_percent"]], s=65,
                           edgecolor="white", linewidth=.65, zorder=4)
        baseline = next(r for r in rows if r["method"] == "baseline")
        ax.scatter(baseline[metric], 0, marker="*", color=COLORS["baseline"],
                   s=145, label="No battery", zorder=5)
        for y in [0, 100]:
            ax.axhline(y, color=".65", lw=.8, zorder=0)
        ax.set(title=title, xlim=(xmin, xmax), ylim=(low, high),
               yticks=np.arange(0, 101, 20))
        ax.grid(alpha=.18)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.set_xticks([3.20, 3.21, 3.22, 3.23])
        ax.text(.025, .035, "ToU at 100%: -139.0% recovery\n(below plotted range)",
                transform=ax.transAxes, color="#a86a00", fontsize=11,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.92, pad=3))
        # The hidden point retains its original coordinates and recovery.
        tou = sorted((r for r in rows if r["method"] == "tou"),
                     key=lambda r: r["battery_ownership_percent"])
        shown = next(r for r in reversed(tou) if r["recovery_percent"] >= low)
        hidden = next(r for r in tou if r["recovery_percent"] < low)
        tip_y = low - 3
        fraction = (tip_y-shown["recovery_percent"])/(hidden["recovery_percent"]-shown["recovery_percent"])
        tip_x = shown[metric]+fraction*(hidden[metric]-shown[metric])
        ax.annotate("", xy=(tip_x, tip_y), xytext=(shown[metric], shown["recovery_percent"]),
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["tou"], lw=1.8, clip_on=False))
    ownership = [Line2D([], [], color=".3", marker=MARKERS[p], linestyle="none",
                        markersize=7, label=f"{p}%") for p in PCTS]
    axes[0].legend(handles=ownership, title="Battery ownership among PV owners",
                   loc="upper right", ncol=2, frameon=False, fontsize=11.5, title_fontsize=12)
    axes[0].set_ylabel("Duck-curve recovery (%)")
    fig.supxlabel("Cost (R$ / population household / day)", y=.175, fontsize=15)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .09), ncol=6, frameon=False, fontsize=14,
               columnspacing=1.8, handlelength=2)
    fig.text(.5, .053, "Battery operation = R$0.003 × total kWh charged and discharged; the same rate applies to every method.",
             ha="center", fontsize=12)
    fig.text(.5, .020, "Recovery uses the common no-battery and full-ownership BMP references. Original poster-weight policies; no new solves.",
             ha="center", fontsize=11, color=".3")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [fig._suptitle, fig._supxlabel, axes[0].get_legend(), *fig.legends, *fig.texts]:
        bbox = artist.get_window_extent(renderer)
        assert bbox.x0 >= 0 and bbox.x1 <= fig.bbox.width + 1
        assert bbox.y0 >= 0 and bbox.y1 <= fig.bbox.height + 1
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=200)
    plt.close(fig)
    report = dict(
        simulations_run=False, policies_changed=False,
        exchange_weight_policy="Original poster weight; q² omitted from reported cost, retained in saved household choices",
        battery_operation_rate_brl_per_kwh=WEAR_RATE,
        battery_operation_definition="Integral of population expected absolute battery power; charge plus discharge",
        energy_dispatch_definition="Thermal, hydro flexibility and water opportunity costs, excluding dispatch regularization",
        plotted_right_metric_equals_existing_poster_cost=True,
        maximum_cost_identity_error=maximum_cost_error,
        maximum_throughput_reconstruction_error_kwh=maximum_throughput_error,
        case_count=len(rows), sources=sources,
        outputs={f"{STEM}.{ext}": digest(OUT/f"{STEM}.{ext}") for ext in ["pdf", "png"]},
    )
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Created energy-only versus energy-plus-battery comparison; current metric verified for all 30 saved cases.")
    for r in rows:
        if r["battery_ownership_percent"] == 10 and r["method"] != "baseline":
            print(json.dumps(r))


if __name__ == "__main__":
    main()
