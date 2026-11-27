function project_root()
    return dirname(@__DIR__)
end

function _has_calibration_inputs(root::AbstractString)
    pph = joinpath(root, "raw", "pph", "pph_2019_powerbi_main_demand_curve.csv")
    solar = joinpath(root, "processed", "solar", "pvgis_rio_model_ready_gbar_hourly_reference.csv")
    return isfile(pph) && isfile(solar)
end

function input_data_root()
    root = joinpath(project_root(), "data")
    _has_calibration_inputs(root) || error("Missing calibration inputs in $(root). See data/README.md.")
    return root
end

function simulation_output_dir()
    return joinpath(project_root(), "results", "simulations", "main_matrix")
end

function simulation_figure_dir()
    return joinpath(project_root(), "results", "figures", "simulations")
end

function paper_simulation_figure_dir()
    return joinpath(project_root(), "paper", "figures", "simulations")
end

function numeric_column_from_csv(path::AbstractString, column_name::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("Empty CSV: $(path)")
    header = split(strip(lines[1]), ",")
    idx = findfirst(==(column_name), header)
    idx === nothing && error("Column $(column_name) not found in $(path)")

    vals = Float64[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(strip(line), ",")
        push!(vals, parse(Float64, parts[idx]))
    end
    return vals
end

function numeric_columns_from_csv(path::AbstractString, column_names)
    return [numeric_column_from_csv(path, String(name)) for name in column_names]
end

function _csv_string(x)
    s = string(x)
    s = replace(s, "," => ";")
    return s
end

function write_namedtuple_csv(path::AbstractString, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        if isempty(rows)
            println(io, "")
            return
        end
        cols = collect(propertynames(rows[1]))
        println(io, join(String.(cols), ","))
        for row in rows
            println(io, join((_csv_string(getproperty(row, col)) for col in cols), ","))
        end
    end
    return path
end

function write_timeseries_csv(path::AbstractString, table::NamedTuple)
    mkpath(dirname(path))
    cols = collect(propertynames(table))
    isempty(cols) && error("Cannot write empty table.")
    n = length(getproperty(table, cols[1]))
    for col in cols
        length(getproperty(table, col)) == n || error("Column $(col) has inconsistent length.")
    end

    open(path, "w") do io
        println(io, join(String.(cols), ","))
        for i in 1:n
            println(io, join((_csv_string(getproperty(table, col)[i]) for col in cols), ","))
        end
    end
    return path
end

function _parse_cell(s::AbstractString)
    x = strip(s)
    if isempty(x)
        return ""
    end
    try
        return parse(Float64, x)
    catch
        return x
    end
end

function read_csv_table(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && error("Empty CSV: $(path)")
    header = Symbol.(split(strip(lines[1]), ","))
    cols = Dict{Symbol, Vector{Any}}(h => Any[] for h in header)
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(strip(line), ",")
        for (j, h) in enumerate(header)
            push!(cols[h], j <= length(parts) ? _parse_cell(parts[j]) : "")
        end
    end
    return cols
end
