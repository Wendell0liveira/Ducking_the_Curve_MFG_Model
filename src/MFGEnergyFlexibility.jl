module MFGEnergyFlexibility

using DelimitedFiles
using LinearAlgebra
using Printf
using Random
using Statistics

include("io.jl")
include("config.jl")
include("calibration.jl")
include("types.jl")
include("household_costs.jl")
include("metrics.jl")
include("interval_coupling.jl")
include("household_hjb.jl")
include("mfg_fixed_point.jl")
include("central_bess.jl")
include("continuous_bess_hjb.jl")
include("operator_fixed_point.jl")

const _PLOTTING_LOADED = Ref(false)

function load_plotting!()
    if !_PLOTTING_LOADED[]
        include(joinpath(@__DIR__, "plotting.jl"))
        _PLOTTING_LOADED[] = true
    end
    return nothing
end

export project_root,
       input_data_root,
       simulation_output_dir,
       simulation_figure_dir,
       paper_simulation_figure_dir,
       write_namedtuple_csv,
       write_timeseries_csv,
       read_csv_table

export SimulationConfig,
       default_config,
       smoke_config,
       profile_config

export T_HOURS,
       HOURGRID,
       Calibration,
       load_calibration,
       r_base_path,
       expected_load_profile,
       expected_pv_profile,
       deterministic_aggregate_case,
       pv_shares_for_target

export make_alpha_type_specs,
       total_battery_capacity_per_household,
       aggregate_battery_capacity_from_alpha,
       grid_exchange_type,
       g_type

export interval_coupling, OperatorDispatch, operator_evaluate,
       run_operator_mfg, run_operator_vpp, run_operator_bess, run_operator_price_iteration,
       make_fractional_battery_type_specs,
       solve_HJB_type_given_price,
       solve_type_policies_for_price,
       simulate_type_population,
       run_fixed_tariff_response,
       run_signal_fixed_point

export solve_central_bess_hjb,
       simulate_central_bess,
       solve_duck_curve_bess_dp,
       simulate_duck_curve_bess

export numerical_time_derivative,
       household_exchange_weight,
       household_exchange_cost,
       household_running_cost,
       distributed_exchange_cost_rate,
       distributed_local_penalty_cost_rate,
       distributed_battery_operating_cost_rate,
       scenario_metric_row,
       add_recovery_metrics,
       duck_curve_stress_breakdown

export load_plotting!,
       save_simulation_figures

end
