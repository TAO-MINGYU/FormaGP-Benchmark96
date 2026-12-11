using DelimitedFiles: readdlm
using FormaGPCore
using Statistics: mean, std

const SR = FormaGPCore

function read_split(path)
    rows = readdlm(path, '\t', Float64)
    return permutedims(rows[:, 1:end-1]), rows[:, end]
end

function search_options(seed, seconds, deadline)
    return SR.Options(;
        binary_operators=(+, -, *, /),
        unary_operators=(sin, cos, exp, log, sqrt),
        seed,
        timeout_in_seconds=seconds,
        early_stop_condition=(loss, complexity) -> time_ns() >= deadline[],
        optimizer_algorithm="LeastSquaresBFGS",
        deterministic=true,
        formula_type=:empirical,
        rnn_gpsr_seeding=false,
        surrogate_enabled=false,
        save_to_file=false,
        input_stream=devnull,
    )
end

function fit(X, y, names, options; niterations=1_000_000)
    return SR.equation_search(
        X,
        y;
        niterations,
        variable_names=names,
        options,
        parallelism=:serial,
        runtests=false,
        verbosity=0,
        progress=false,
        return_state=true,
        return_statistics=true,
    )
end

function evaluate(member, options, split)
    X, y = split
    prediction, complete = SR.eval_tree_array(member.tree, X, options)
    if !complete || prediction === nothing
        return Inf, Inf
    end
    residual = (prediction .- y) ./ std(y)
    return sqrt(mean(abs2, residual)), maximum(abs, residual)
end

function main(args)
    project_core, input, output, seed_text, seconds_text = args
    @assert realpath(pathof(SR)) == realpath(joinpath(project_core, "src", "FormaGPCore.jl"))
    seed = parse(Int, seed_text)
    seconds = parse(Float64, seconds_text)
    train = read_split(joinpath(input, "train.tsv"))
    names = String.(split(readchomp(joinpath(input, "variables.txt")), '\t'))

    # Warm up in this process on synthetic data without the benchmark target.
    X, y = train
    warm_x = reshape(sin.(1:length(X)), size(X))
    deadline = Ref(typemax(UInt64))
    fit(warm_x, warm_x[1, :], names, search_options(887, seconds, deadline); niterations=2)
    options = search_options(seed, seconds, deadline)
    deadline[] = time_ns() + UInt64(round(Int, seconds * 1e9))
    measured = @timed fit(X, y, names, options)
    populations, hall = measured.value.result
    stats = measured.value.statistics
    frontier = SR.calculate_pareto_frontier(hall)
    test = read_split(joinpath(input, "test.tsv"))
    probe = read_split(joinpath(input, "probe.tsv"))

    expr(member) = SR.string_tree(member.tree, options; variable_names=names)
    complexity(member) = SR.compute_complexity(member, options)
    function write_candidates(io, label, members)
        for member in members
            scores = label === :frontier ? (evaluate(member, options, test)...,
                evaluate(member, options, probe)...) : ("", "", "", "")
            println(io, join((label, complexity(member), member.loss, member.cost,
                scores..., expr(member)), '\t'))
        end
    end

    open(output * ".tsv", "w") do io
        println(io, "origin\tcomplexity\ttrain_loss\tcost\ttest_nrmse\ttest_max\tprobe_nrmse\tprobe_max\texpression")
        write_candidates(io, :frontier, frontier)
        write_candidates(io, :hall, hall.members[hall.exists])
        for population in only(populations)
            write_candidates(io, :population, population.members)
        end
    end
    open(output * ".run.tsv", "w") do io
        println(io, "seed\tbudget_seconds\tsearch_seconds\tinitial_dispatch_seconds\tallocated_bytes\tstop_reason\treported_evaluations\tfrontier_count\tcore_path\tjulia_version")
        reason = stats.stop_reason == :loss_threshold ? :wall_deadline : stats.stop_reason
        println(io, join((seed, seconds, measured.time, stats.elapsed_seconds.initial_population_search, measured.bytes, reason,
            sum(sum, stats.reported_evaluations_by_output_population), length(frontier),
            realpath(pathof(SR)), VERSION), '\t'))
    end
end
