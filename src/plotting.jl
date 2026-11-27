using Plots

function _ensure_figure_dirs(output_figure_dir, paper_figure_dir)
    mkpath(output_figure_dir)
    mkpath(paper_figure_dir)
end

function _save_both(fig, filename, output_figure_dir, paper_figure_dir)
    mkpath(output_figure_dir)
    mkpath(paper_figure_dir)
    savefig(fig, joinpath(output_figure_dir, filename))
    savefig(fig, joinpath(paper_figure_dir, filename))
end

function _arch_label(arch)
    labels = Dict(
        "baseline" => "No battery",
        "fixed_tou" => "ToU",
        "mfg_price" => "DDP",
        "vpp_mfc" => "VPP",
        "bess" => "BESS",
        "planner" => "BMP",
    )
    return get(labels, arch, arch)
end

function _arch_order(arch)
    order = Dict(
        "baseline" => 1,
        "fixed_tou" => 2,
        "mfg_price" => 3,
        "vpp_mfc" => 4,
        "bess" => 5,
        "planner" => 6,
    )
    return get(order, arch, 99)
end

function _same_alpha(row, alpha)
    return !isnan(row.alpha) && isapprox(row.alpha, alpha; atol = 1e-9)
end

function save_simulation_figures(
    case,
    results,
    metrics_rows;
    output_figure_dir = simulation_figure_dir(),
    paper_figure_dir = paper_simulation_figure_dir(),
    alpha_focus = 2.0
)
    _ensure_figure_dirs(output_figure_dir, paper_figure_dir)

    p_base = plot(
        case.tgrid,
        case.demand,
        label = "Demand",
        linewidth = 3,
        xlabel = "Hour",
        ylabel = "kW per household",
        title = "Calibrated no-battery residential net load",
        xticks = 0:2:24,
        xlims = (0, 24),
    )
    plot!(p_base, case.tgrid, case.pv, label = "PV generation", linewidth = 3)
    plot!(p_base, case.tgrid, case.A, label = "Net load", linewidth = 4)
    _save_both(p_base, "simulation_01_no_battery_net_load.png", output_figure_dir, paper_figure_dir)

    selected = [
        r for r in results
        if r.architecture == "baseline" || (!isnan(r.alpha) && isapprox(r.alpha, alpha_focus; atol = 1e-9))
    ]
    selected = sort(selected, by = r -> _arch_order(r.architecture))
    p_net = plot(
        xlabel = "Hour",
        ylabel = "kW per household",
        title = "Net-load comparison, alpha=$(alpha_focus)",
        xticks = 0:2:24,
        xlims = (0, 24),
    )
    for r in selected
        plot!(p_net, r.tgrid, r.Qbar, label = _arch_label(r.architecture), linewidth = 3)
    end
    _save_both(p_net, "simulation_02_alpha2_net_load_comparison.png", output_figure_dir, paper_figure_dir)

    signal_arches = ("fixed_tou", "mfg_price", "vpp_mfc")
    p_signal = plot(
        xlabel = "Hour",
        ylabel = "Signal / price",
        title = "Price and coordination signals, alpha=$(alpha_focus)",
        xticks = 0:2:24,
        xlims = (0, 24),
    )
    for arch in signal_arches
        idx = findfirst(r -> r.architecture == arch && !isnan(r.alpha) && isapprox(r.alpha, alpha_focus; atol = 1e-9), results)
        idx === nothing && continue
        r = results[idx]
        plot!(p_signal, r.tgrid, r.signal, label = "$(_arch_label(arch)) signal", linewidth = 3)
        if arch == "vpp_mfc"
            plot!(p_signal, r.tgrid, r.price, label = "VPP market price", linewidth = 2, linestyle = :dash)
        end
    end
    _save_both(p_signal, "simulation_03_alpha2_price_signal_paths.png", output_figure_dir, paper_figure_dir)

    recovery_rows = [
        row for row in metrics_rows
        if row.architecture != "baseline" && !isnan(row.duck_stress_recovery)
    ]
    alphas = sort(unique(row.alpha for row in recovery_rows))
    arches = ["fixed_tou", "mfg_price", "vpp_mfc", "bess", "planner"]
    p_rec = plot(
        xlabel = "Battery size alpha (kWh/kWp)",
        ylabel = "Recovery ratio",
        title = "Duck-curve attenuation recovered by mechanism",
        xticks = alphas,
        legend = :outertopright,
    )
    for arch in arches
        ys = Float64[]
        xs = Float64[]
        for alpha in alphas
            idx = findfirst(row -> row.architecture == arch && _same_alpha(row, alpha), recovery_rows)
            if idx !== nothing
                push!(xs, alpha)
                push!(ys, recovery_rows[idx].duck_stress_recovery)
            end
        end
        isempty(xs) || plot!(p_rec, xs, ys, label = _arch_label(arch), marker = :circle, linewidth = 3)
    end
    _save_both(p_rec, "simulation_04_recovery_ratios.png", output_figure_dir, paper_figure_dir)

    return (
        baseline = joinpath(output_figure_dir, "simulation_01_no_battery_net_load.png"),
        net_load_comparison = joinpath(output_figure_dir, "simulation_02_alpha2_net_load_comparison.png"),
        signal_paths = joinpath(output_figure_dir, "simulation_03_alpha2_price_signal_paths.png"),
        recovery = joinpath(output_figure_dir, "simulation_04_recovery_ratios.png"),
    )
end
