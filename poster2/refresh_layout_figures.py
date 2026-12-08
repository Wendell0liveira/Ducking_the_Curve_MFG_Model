"""Resize the existing net-demand panels and show saved reference dispatch."""
from plot_figures import *


def main():
    font_manager.fontManager.addfont("C:/Windows/Fonts/times.ttf")
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 15,
                         "axes.titlesize": 16, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "mathtext.fontset": "stix"})
    records, error = net_demand()
    shutil.copy2(FIGURES/"current_net_demand_2col.pdf", FIGURES/"current_net_demand.pdf")
    path = STUDY/"pvowner25pct/baseline/dispatch.csv"
    a = np.genfromtxt(path, delimiter=",", names=True)
    assert len(a) == 288 and max(abs(a["hour"]-np.arange(288)/12)) < 1e-10
    columns = ["hydro_gw", "thermal_gw", "wind_gw", "solar_gw"]
    generation = np.array([a[name] for name in columns])
    balance_error = float(max(abs(generation.sum(axis=0)-a["national_grid_requirement_gw"])))
    assert generation.min() > -1e-10 and balance_error < 1e-8
    x = np.r_[a["hour"], 24.]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    fig.subplots_adjust(left=.14, right=.98, bottom=.17, top=.80)
    ax.stackplot(x, np.c_[generation, generation[:, -1]], step="post",
                 labels=["Hydro", "Thermal", "Wind", "Utility solar"],
                 colors=["#0072a8", "#d95f02", "#009e73", "#e6ab02"], alpha=.9)
    ax.plot(x, np.r_[a["national_grid_requirement_gw"], a["national_grid_requirement_gw"][-1]],
            color="#333333", lw=1.3, ls="--", drawstyle="steps-post", label="Grid requirement")
    ax.set(xlim=(0, 24), ylim=(0, float(max(a["national_grid_requirement_gw"]))*1.08),
           xticks=[0, 6, 12, 18, 24], xlabel="Hour", ylabel="Generation (GW)")
    ax.grid(axis="y", alpha=.18)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, 1.),
               ncol=3, frameon=False, fontsize=14, columnspacing=.9, handlelength=1.5)
    save(fig, "calibration_dispatch_composition")
    manifest_path = POSTER/"figure_variants.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["trajectory_sources"] == records
    assert abs(manifest["maximum_energy_averaging_error_kwh"]-error) < 1e-12
    manifest["builder_sha256"] = digest(POSTER/"plot_figures.py")
    manifest["net_demand_grid"]["figure_size_inches"] = [6.5, 7.7]
    manifest["outputs"]["current_net_demand_2col.pdf"] = digest(FIGURES/"current_net_demand_2col.pdf")
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    (POSTER/"layout_figure_sources.json").write_text(json.dumps(dict(
        builder_sha256=digest(Path(__file__)), simulations_run=False,
        dispatch_source=dict(path=str(path.relative_to(ROOT)), sha256=digest(path),
                             scenario="No-battery regional reference dispatch, 5 September 2024",
                             intervals=288, balance_error_gw=balance_error,
                             thermal_includes_fixed_residual=True),
        outputs={name: digest(FIGURES/name) for name in
                 ["calibration_dispatch_composition.pdf", "current_net_demand_2col.pdf"]}), indent=2)+"\n")
    print("Resized net-demand panels with unchanged input data.")
    print("Plotted saved reference dispatch; maximum balance error (GW):", balance_error)


if __name__ == "__main__": main()
