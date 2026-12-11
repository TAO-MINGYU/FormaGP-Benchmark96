using DelimitedFiles: readdlm
using SymbolicRegression
using Statistics: mean, std

const SR = SymbolicRegression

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
        ncycles_per_iteration=77,
        maxsize=30,
        populations=31,
        population_size=27,
        optimizer_probability=0.14,
        optimizer_nrestarts=2,
        deterministic=true,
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
    @assert realpath(pathof(SR)) == realpath(joinpath(project_core, "src", "SymbolicRegression.jl"))
    @assert VERSION == v"1.10.3" && Base.pkgversion(SR) == v"2.0.0-beta.8"
    @assert Threads.nthreads() == 1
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
    populations, hall = measured.value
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
        reason = measured.time >= seconds ? :wall_deadline : :search_returned
        println(io, join((seed, seconds, measured.time, "", measured.bytes, reason,
            "", length(frontier),
            realpath(pathof(SR)), VERSION), '\t'))
    end
end
