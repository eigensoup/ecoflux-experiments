# One Omniscape run, configured as in the EcoScape reproduction archive
# (Notebooks/Omniscape/PrepareRuns.ipynb): conductance = transmission.tif, sources = habitat.tif,
# block size 3, raw cumulative current, parallel with batch size 20, Circuitscape's default
# cg+amg solver in double precision. Launched by scripts/exp_speed_omniscape.py with
#   julia --project=envs/omniscape -t <threads> run_omniscape.jl <state dir> <warm-up dir> <radius> <block> <out dir> [solver]
# with solver cg+amg (default) or cholmod.
# where <warm-up dir> holds a small crop of the same two rasters.
# Prints one line: "omniscape threads=<n> seconds=<wall time>" (excluding Julia start-up and
# compilation, which a warm-up run on the small crop absorbs).
using Omniscape

state_dir, warm_dir, radius, block, out_dir = ARGS[1:5]
solver = length(ARGS) >= 6 ? ARGS[6] : "cg+amg"

# Writes an .ini (Omniscape's run_omniscape takes a file path) and returns its path.
function config(dir, radius, project)
    opts = Dict{String,String}(
        "resistance_file" => joinpath(dir, "transmission.tif"),
        "source_file" => joinpath(dir, "habitat.tif"),
        "radius" => string(radius),
        "block_size" => block,
        "project_name" => project,
        "calc_normalized_current" => "false",
        "calc_flow_potential" => "false",
        "resistance_is_conductance" => "true",
        "parallelize" => "true",
        "parallel_batch_size" => "20",
        "write_raw_currmap" => "true",
        "suppress_cs_messages" => "true",
        "solver" => solver,
    )
    ini = project * ".ini"
    mkpath(dirname(ini))
    open(ini, "w") do io
        println(io, "[Options]")
        for (k, v) in sort(collect(opts))
            println(io, k, " = ", v)
        end
    end
    ini
end

# Warm-up: compile everything on the crop so the timed run measures the computation.
run_omniscape(config(warm_dir, radius, joinpath(out_dir, "warmup")))
rm(joinpath(out_dir, "warmup"); recursive=true, force=true)
rm(joinpath(out_dir, "warmup.ini"); force=true)

t = @elapsed run_omniscape(config(state_dir, radius, joinpath(out_dir, "omniscape")))
println("omniscape threads=$(Threads.nthreads()) seconds=$(round(t; digits=3))")
