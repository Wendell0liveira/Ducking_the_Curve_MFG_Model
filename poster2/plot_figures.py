"""Poster figures using the original exchange weight, independently of the paper."""
from hashlib import sha256
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

POSTER = Path(__file__).resolve().parent
ROOT = POSTER.parent
STUDY = ROOT / "results/simulations/ons_regional_operator_entropy0125_20261103"
BESS = ROOT / "results/simulations/bess_common_cost_20261104"
PV_SHARE = .0362836702330571
EXCHANGE_NUMERATOR = .16
sys.path.insert(0, str(ROOT / ".local/python/ons_bess_dependencies"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

COLORS = dict(tou="#dc9700", mfg="#008c73", vpp="#7b2cbf",
              bess="#0072a8", bmp="#cc3311", baseline="#555555")
LABELS = dict(tou="ToU", mfg="MFG", vpp="VPP", bess="BESS",
              bmp="BMP", baseline="No battery")
METHODS = ["tou", "mfg", "vpp", "bess", "bmp"]
PCTS = [10, 25, 50, 75, 100]
MARKERS = {10: "o", 25: "s", 50: "^", 75: "D", 100: "p"}
FIGURES = POSTER / "figures"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_folder(method, pct):
    if method == "bess":
        return BESS / f"pvowner{pct}pct"
    return STUDY / f"pvowner{pct}pct" / method


def average_trajectory(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    edges = np.linspace(0, 24, 289)
    starts = data["hour"]
    ends = np.r_[starts[1:], 24.0]
    overlap = np.maximum(0, np.minimum(edges[1:, None], ends)
                         - np.maximum(edges[:-1, None], starts))
    q = (overlap @ data["Q"]) / np.diff(edges)
    error = abs(q @ np.diff(edges) - data["Q"] @ (ends-starts))
    assert error < 1e-10
    return q, float(error)


def results():
    records, rows = [], []
    for pct in PCTS:
        config_path = STUDY / f"pvowner{pct}pct/households_production/household_config.csv"
        config = np.loadtxt(config_path, delimiter=",")
        assert abs(config[3] - EXCHANGE_NUMERATOR/(PV_SHARE*pct/100)) < 1e-11
        coefficients = STUDY / f"pvowner{pct}pct/household_coefficients.csv"
        for row in csv.DictReader(coefficients.open()):
            if float(row["power_kw"]) > 0:
                assert abs(float(row["gamma"])*float(row["power_kw"])**2-config[3]) < 1e-11
        for path in [config_path, coefficients]:
            records.append({"path": str(path.relative_to(ROOT)), "sha256": digest(path)})
        baseline, _ = average_trajectory(source_folder("baseline", pct)/"trajectory.csv")
        for method in ["baseline"]+METHODS:
            folder = source_folder(method, pct)
            path = folder / "summary.csv"
            raw = next(csv.DictReader(path.open()))
            q, _ = average_trajectory(folder/"trajectory.csv")
            flat = float(np.sum((q-baseline.mean())**2)/12)
            ramp = float(24*np.sum(np.diff(np.r_[baseline[0], q])**2))
            rows.append(dict(method=method, battery_ownership=pct, penetration_percent=pct,
                             common_cost=float(raw["common_cost"]),
                             shape_flatness=flat, shape_ramp=ramp, shape_stress=flat+ramp))
            records.append({"path": str(path.relative_to(ROOT)), "sha256": digest(path)})
            if method == "bess":
                certificate = folder/"certificate.json"
                assert json.loads(certificate.read_text())["passed"]
                records.append({"path": str(certificate.relative_to(ROOT)), "sha256": digest(certificate)})
    base = next(r for r in rows if r["method"] == "baseline")
    benchmark = next(r for r in rows if r["method"] == "bmp" and r["battery_ownership"] == 100)
    denominator = base["shape_stress"]-benchmark["shape_stress"]
    assert denominator > 0
    for r in rows:
        r["recovery_full_percent"] = 100*(base["shape_stress"]-r["shape_stress"])/denominator
    assert len(rows) == 30
    return rows, records, denominator


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def cost_detail(rows):
    fig = plt.figure(figsize=(6.5, 6.4))
    ax = fig.add_axes([.145, .34, .82, .63])
    low, high = -15.0, 118.0
    for method in METHODS:
        values = sorted((r for r in rows if r["method"] == method),
                        key=lambda r: r["penetration_percent"])
        ax.plot([r["common_cost"] for r in values],
                [r["recovery_full_percent"] for r in values],
                color=COLORS[method], label=LABELS[method], lw=2)
        for row in values:
            ax.scatter(row["common_cost"], row["recovery_full_percent"],
                       color=COLORS[method],
                       marker=MARKERS[int(row["penetration_percent"])],
                       s=76, edgecolor="white", linewidth=.7, zorder=4)
    baseline = next(r for r in rows if r["method"] == "baseline")
    ax.scatter(baseline["common_cost"], 0, marker="*", s=150,
               color=COLORS["baseline"], label="No battery", zorder=5)
    for value in [0, 100]:
        ax.axhline(value, color=".65", lw=.8)
    ax.set(ylim=(low, high),
           xlabel="Common operating cost\n(R$ / household / day)",
           ylabel="Duck-curve recovery (%)")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.locator_params(axis="x", nbins=4)
    ax.grid(alpha=.18)
    ownership = [Line2D([], [], color=".25", marker=MARKERS[p],
                        linestyle="none", markersize=7, label=f"{p}%")
                 for p in PCTS]
    ax.legend(handles=ownership, title="PV owners with batteries",
              loc="upper right", frameon=False, ncol=2,
              fontsize=14, title_fontsize=14)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.55, .10), ncol=3, frameon=False,
               fontsize=14, handlelength=1.6, columnspacing=1.0)
    tou = sorted((r for r in rows if r["method"] == "tou"),
                 key=lambda r: r["penetration_percent"])
    hidden = [r for r in tou if r["recovery_full_percent"] < low]
    last_shown = next(r for r in reversed(tou) if r["recovery_full_percent"] >= low)
    first_hidden = hidden[0]
    tip_y = low - 4.0
    fraction = ((tip_y - last_shown["recovery_full_percent"]) /
                (first_hidden["recovery_full_percent"] - last_shown["recovery_full_percent"]))
    tip_x = last_shown["common_cost"] + fraction * (
        first_hidden["common_cost"] - last_shown["common_cost"])
    # Draw the continuation to the clipping boundary without relocating a point.
    ax.annotate("", xy=(tip_x, tip_y), annotation_clip=False,
                xytext=(last_shown["common_cost"], last_shown["recovery_full_percent"]),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["tou"], lw=2,
                                clip_on=False))
    note = "; ".join(f'{int(r["penetration_percent"])}%: {r["recovery_full_percent"]:.1f}%'
                     for r in hidden)
    fig.text(.145, .047, "ToU outside plotted range:", fontsize=14,
             color=COLORS["tou"], weight="bold")
    fig.text(.145, .017, note, fontsize=13.5, color=COLORS["tou"])
    save(fig, "cost_recovery_detail")
    return [{"battery_ownership_percent": int(r["penetration_percent"]),
             "recovery_percent": r["recovery_full_percent"]} for r in hidden]


def net_demand():
    fig, axes = plt.subplots(3, 2, figsize=(6.5, 7.7), sharex=True,
                             sharey=True, layout="constrained")
    report_edges = np.linspace(0, 24, 289)
    source_records = []
    max_energy_error = 0.0

    def load(method, pct):
        nonlocal max_energy_error
        source = source_folder(method, pct) / "trajectory.csv"
        source_records.append({"path": str(source.relative_to(ROOT)),
                               "sha256": digest(source)})
        data = np.genfromtxt(source, delimiter=",", names=True)
        starts = data["hour"]
        ends = np.r_[starts[1:], 24.0]
        # Identical held-interval energy averaging to ons_fine_dispatch.average_saved.
        overlap = np.maximum(0, np.minimum(report_edges[1:, None], ends)
                             - np.maximum(report_edges[:-1, None], starts))
        average = (overlap @ data["Q"]) / np.diff(report_edges)
        error = abs(average @ np.diff(report_edges) - data["Q"] @ (ends - starts))
        max_energy_error = max(max_energy_error, float(error))
        assert error < 1e-10
        return average

    baseline = load("baseline", 10)
    shades = plt.cm.viridis(np.linspace(.05, .85, len(PCTS)))
    for ax, method in zip(axes.flat, METHODS):
        for pct, color in zip(PCTS, shades):
            ax.plot(report_edges[:-1], load(method, pct), color=color,
                    lw=1.6, label=f"{pct}%")
        ax.plot(report_edges[:-1], baseline, color=".4", ls="--", lw=1.3,
                label="No battery")
        ax.set(title=LABELS[method], xlim=(0, 24), xticks=[0, 6, 12, 18, 24],
               ylim=(0, .45))
        ax.grid(alpha=.18)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center",
                         title="PV owners\nwith batteries", frameon=False,
                         fontsize=14, title_fontsize=14)
    fig.supxlabel("Hour", fontsize=16)
    fig.supylabel("Net demand (kW / household)", fontsize=16)
    save(fig, "current_net_demand_2col")
    return source_records, max_energy_error


def main():
    assert json.loads((STUDY / "validation.json").read_text())["passed"]
    FIGURES.mkdir(exist_ok=True)
    font_manager.fontManager.addfont("C:/Windows/Fonts/times.ttf")
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 15,
                         "axes.titlesize": 16, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "mathtext.fontset": "stix"})
    rows, summary_sources, denominator = results()
    hidden = cost_detail(rows)
    records, energy_error = net_demand()
    # Keep alternate figure names consistent with the displayed plots.
    shutil.copy2(FIGURES/"cost_recovery_detail.pdf", FIGURES/"cost_recovery.pdf")
    shutil.copy2(FIGURES/"current_net_demand_2col.pdf", FIGURES/"current_net_demand.pdf")
    full = {r["method"]: r for r in rows if r["battery_ownership"] == 100}
    saving_capture = 100*(full["baseline"]["common_cost"]-full["mfg"]["common_cost"])/(full["baseline"]["common_cost"]-full["bess"]["common_cost"])
    macros = {"PosterMFGRecovery": f'{full["mfg"]["recovery_full_percent"]:.1f}',
              "PosterVPPRecovery": f'{full["vpp"]["recovery_full_percent"]:.1f}',
              "PosterToURecovery": f'{full["tou"]["recovery_full_percent"]:.1f}',
              "PosterBESSRecovery": f'{full["bess"]["recovery_full_percent"]:.1f}',
              "PosterMFGCost": f'{full["mfg"]["common_cost"]:.4f}',
              "PosterBESSCost": f'{full["bess"]["common_cost"]:.4f}',
              "PosterMFGSavingCapture": f'{saving_capture:.1f}',
              "PosterExchangeNumerator": f'{EXCHANGE_NUMERATOR:.2f}'}
    (POSTER/"results_macros.tex").write_text(
        "% Generated by plot_figures.py from the original exchange-weight results.\n"+
        "".join("\\newcommand{\\"+key+"}{"+value+"}\n" for key, value in macros.items()))
    (POSTER/"results_original_weight.json").write_text(json.dumps(
        dict(exchange_numerator=EXCHANGE_NUMERATOR, reference_pv_share=PV_SHARE,
             recovery_denominator=denominator, mfg_bess_cost_saving_capture_percent=saving_capture,
             results=rows), indent=2)+"\n")
    manifest = {
        "data_namespace": str(STUDY.relative_to(ROOT)),
        "bess_data_namespace": str(BESS.relative_to(ROOT)),
        "exchange_numerator": EXCHANGE_NUMERATOR,
        "exchange_weight_policy": "gamma_k P_k^2 = 0.16 / (PV_share * battery_ownership_fraction)",
        "source_summaries_and_coefficients": summary_sources,
        "builder_sha256": digest(Path(__file__)),
        "reference_pv_share": PV_SHARE,
        "net_demand_grid": {"rows": 3, "columns": 2, "reporting_intervals": 288,
                            "figure_size_inches": [6.5, 7.7]},
        "maximum_energy_averaging_error_kwh": energy_error,
        "cost_recovery_y_limits_percent": [-15, 118],
        "off_scale_tou": hidden,
        "trajectory_sources": records,
        "outputs": {name: digest(FIGURES / name) for name in
                    ["cost_recovery_detail.pdf", "current_net_demand_2col.pdf"]},
    }
    (POSTER / "figure_variants.json").write_text(json.dumps(manifest, indent=2) + "\n")
    calibration = ROOT/"paper/figures/simulations/pv_adoption_growth_monte_carlo_net_load.pdf"
    assert digest(calibration) == digest(FIGURES/"calibration_pv_adoption_net_demand.pdf")
    pv_figure = ("figures/pv_adoption_readable.pdf" if "pv_adoption_readable.pdf" in (POSTER/"main.tex").read_text()
                 else "figures/pv_adoption_inside_legend.pdf" if "pv_adoption_inside_legend.pdf" in (POSTER/"main.tex").read_text()
                 else "figures/calibration_pv_adoption_net_demand.pdf")
    (POSTER/"figure_sources.json").write_text(json.dumps(dict(
        rebuilt_at_utc=datetime.now(timezone.utc).isoformat(),
        scenario="Original q-squared exchange weight for poster only; paper unchanged",
        pv_adoption_figure_number=8,
        pv_adoption_source=dict(path=str(calibration.relative_to(ROOT)), sha256=digest(calibration)),
        pv_adoption_variant_manifest="pv_adoption_readable.json" if "readable" in pv_figure else "pv_adoption_layout.json" if "inside_legend" in pv_figure else None,
        dispatch_source_manifest="layout_figure_sources.json",
        results_provenance="figure_variants.json", results_values="results_original_weight.json",
        displayed_figures=[pv_figure,
                           "figures/calibration_dispatch_composition.pdf", "figures/cost_recovery_detail.pdf",
                           "figures/current_net_demand_2col.pdf"]), indent=2)+"\n")
    print("Built poster plots and result macros with the original exchange weight.")
    print(json.dumps(macros, indent=2))


if __name__ == "__main__":
    main()
