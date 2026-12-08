"""Poster-sized labels for the saved Figure 8 profiles; no new results."""
from pathlib import Path
from plot_figures import ROOT, POSTER, FIGURES, digest, np, plt, json


def main():
    source = ROOT / "results/simulations/pv_adoption_growth/pv_adoption_growth_monte_carlo_profiles.csv"
    a = np.genfromtxt(source, delimiter=",", names=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .2, "axes.axisbelow": True,
        "lines.linewidth": 1.7,
    })
    # Match the original paper PDF's outer dimensions exactly. The external
    # legend keeps its six original labels, with additional room for larger type.
    fig = plt.figure(figsize=(549.883 / 72, 313.503 / 72))
    ax = fig.add_axes([.125, .33, .86, .56])
    columns = ["demand_without_pv_kw_per_household"]
    ax.plot(a["hour"], a[columns[0]], color="#666666", ls="--", label="Demand without PV")
    ids = ["current_pv", "pv_plus_010_pct", "pv_plus_025_pct", "pv_plus_050_pct", "pv_plus_100_pct"]
    labels = ["Current PV (3.63%)", "+10% PV (3.99%)", "+25% PV (4.54%)", "+50% PV (5.44%)", "+100% PV (7.26%)"]
    colors = ["#0057b8", "#39834a", "#dfad24", "#d76b68", "#8e6bbd"]
    for i, (name, label, color) in enumerate(zip(ids, labels, colors)):
        column = f"net_load_{name}_kw_per_household"
        columns.append(column)
        ax.plot(a["hour"], a[column], color=color, label=label,
                ls="-" if i == 0 else "--", lw=2 if i == 0 else 1.5)
    ax.axhline(0, color="gray", lw=.8)
    # Original autoscale limits, ticks, profiles and labels are retained.
    ax.set(xlim=(0, 24), xticks=np.arange(0, 25, 4),
           yticks=np.arange(-.1, .5, .1), xlabel="Hour of day",
           ylabel="kW per household", title="PV adoption stress tests with Monte Carlo demand")
    legend = fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
                        bbox_to_anchor=(.53, .015), ncol=3, frameon=False,
                        fontsize=13, columnspacing=1.0, handlelength=1.8,
                        handletextpad=.55, labelspacing=.5)
    for line, column in zip(ax.lines[:6], columns):
        assert np.array_equal(line.get_xdata(), a["hour"])
        assert np.array_equal(line.get_ydata(), a[column])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = legend.get_window_extent(renderer)
    assert bbox.x0 >= 0 and bbox.x1 <= fig.bbox.width, "Legend exceeds figure width"
    xlabel_box = ax.xaxis.label.get_window_extent(renderer)
    assert bbox.y1 < xlabel_box.y0, "Legend overlaps the x-axis label"
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"pv_adoption_readable.{ext}", dpi=240)
    manifest = dict(
        source=str(source.relative_to(ROOT)), source_sha256=digest(source),
        paper_figure="paper/figures/simulations/pv_adoption_growth_monte_carlo_net_load.pdf",
        builder_sha256=digest(Path(__file__)), curves_verified_unchanged=True,
        simulations_run=False, legend="external, below plot, three columns",
        original_outer_dimensions_points=[549.883, 313.503],
        fontsize=dict(axis_labels=14, ticks=13, legend=13, title=14),
        xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()),
        xticks=ax.get_xticks().tolist(), yticks=ax.get_yticks().tolist(),
        outputs={f"pv_adoption_readable.{ext}": digest(FIGURES/f"pv_adoption_readable.{ext}") for ext in ["pdf", "png"]},
    )
    plt.close(fig)
    (POSTER / "pv_adoption_readable.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Enlarged Figure 8 labels; all six saved profiles unchanged; external legend retained.")


if __name__ == "__main__":
    main()
