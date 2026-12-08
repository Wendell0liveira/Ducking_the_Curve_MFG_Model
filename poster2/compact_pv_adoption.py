"""Compact Figure 8 layout from its original saved profiles; no new results."""
from plot_figures import ROOT, POSTER, FIGURES, digest, np, plt, json


def main():
    source = ROOT/"results/simulations/pv_adoption_growth/pv_adoption_growth_monte_carlo_profiles.csv"
    a = np.genfromtxt(source, delimiter=",", names=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .2, "axes.axisbelow": True,
        "lines.linewidth": 1.7, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.6, 2.8))
    ax = fig.add_axes([.085, .19, .90, .69])
    ax.plot(a["hour"], a["demand_without_pv_kw_per_household"],
            color="#666666", ls="--", label="Demand without PV")
    ids = ["current_pv", "pv_plus_010_pct", "pv_plus_025_pct", "pv_plus_050_pct", "pv_plus_100_pct"]
    labels = ["Current PV (3.63%)", "+10% PV (3.99%)", "+25% PV (4.54%)", "+50% PV (5.44%)", "+100% PV (7.26%)"]
    for i, (name, label, color) in enumerate(zip(ids, labels,
            ["#0057b8", "#39834a", "#dfad24", "#d76b68", "#8e6bbd"])):
        ax.plot(a["hour"], a[f"net_load_{name}_kw_per_household"], color=color,
                label=label, ls="-" if i == 0 else "--", lw=2 if i == 0 else 1.5)
    ax.axhline(0, color="gray", lw=.8)
    ax.set(xlim=(0, 24), xticks=np.arange(0, 25, 4), yticks=np.arange(-.1, .5, .1), xlabel="Hour of day",
           ylabel="kW per household", title="PV adoption stress tests with Monte Carlo demand")
    legend = ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
                       edgecolor="none", framealpha=.94, fontsize=8,
                       borderpad=.35, labelspacing=.35, columnspacing=1.2)
    # Verify all six plotted profiles are the unchanged saved values.
    columns = ["demand_without_pv_kw_per_household"]+[f"net_load_{name}_kw_per_household" for name in ids]
    for line, column in zip(ax.lines[:6], columns):
        assert np.array_equal(line.get_xdata(), a["hour"])
        assert np.array_equal(line.get_ydata(), a[column])
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    active = (a["hour"] >= bbox.x0) & (a["hour"] <= bbox.x1)
    highest = max(float(np.max(a[column][active])) for column in columns)
    assert bbox.y0 > highest, ("Legend overlaps plotted profiles", bbox.y0, highest)
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES/f"pv_adoption_inside_legend.{ext}", dpi=240, bbox_inches="tight", pad_inches=.06)
    manifest = dict(source=str(source.relative_to(ROOT)), source_sha256=digest(source),
                    paper_figure="paper/figures/simulations/pv_adoption_growth_monte_carlo_net_load.pdf",
                    builder_sha256=digest(__import__("pathlib").Path(__file__)),
                    curves_verified_unchanged=True, simulations_run=False,
                    legend="inside upper left", legend_overlaps_profiles=False,
                    xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()),
                    xticks=ax.get_xticks().tolist(), yticks=ax.get_yticks().tolist(),
                    outputs={f"pv_adoption_inside_legend.{ext}":digest(FIGURES/f"pv_adoption_inside_legend.{ext}") for ext in ["pdf", "png"]})
    plt.close(fig)
    (POSTER/"pv_adoption_layout.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Preserved six saved profiles and axes; placed legend inside upper left without curve overlap.")


if __name__ == "__main__": main()
