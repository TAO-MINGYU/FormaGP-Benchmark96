"""Run the installed Operon on frozen R10 data and export its native front."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
from time import perf_counter
import traceback
import warnings

import numpy as np
import pyoperon as op
import pyoperon.sklearn as api


SEEDS = (17, 43, 59, 73, 101)
OPTIONS = {
    "allowed_symbols": "add,sub,mul,div,sin,cos,exp,log,sqrt,constant,variable",
    "objectives": ["mse", "length"],
    "optimizer": "lm",
    "optimizer_iterations": 10,
    "population_size": 1000,
    "max_length": 30,
    "max_depth": 30,
    "generations": 1_000_000,
    "max_evaluations": 2**31 - 1,
    "n_threads": 1,
}
FIELDS = (
    "origin", "complexity", "train_loss", "test_nrmse", "test_max",
    "probe_nrmse", "probe_max", "expression",
)


def allowed_physical_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    physical = {}
    host = socket.gethostname().split(".")[0]
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (topology / "thread_siblings_list").read_text().strip()
        if host == "carbon" and siblings == "0,256":
            continue
        physical.setdefault(siblings, cpu)
    same_core_ids = [cpu for cpu in range(128, 178) if cpu in physical.values()]
    return same_core_ids + [cpu for cpu in physical.values() if cpu not in same_core_ids]


def write_tsv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def errors(prediction, y):
    residual = (prediction.reshape(-1).astype(np.float64) - y) / np.std(y, ddof=1)
    if not np.isfinite(residual).all():
        return math.inf, math.inf
    return float(np.sqrt(np.mean(np.square(residual)))), float(np.max(np.abs(residual)))


def fit_one(task, seed, bank, output, seconds, cpu):
    stem = f"{task['task_id']}.{seed}"
    with np.load(bank / task["data_path"]) as data:
        splits = [(data[f"X_{part}"], data[f"y_{part}"].reshape(-1)) for part in ("train", "test", "probe")]
    X, y = splits[0]
    model = api.SymbolicRegressor(**OPTIONS, random_state=seed, max_time=seconds)
    native_seconds = None
    native_run = op.NSGA2Algorithm.Run
    native_mse = api.mean_squared_error

    def timed_run(algorithm, *args, **kwargs):
        nonlocal native_seconds
        start = perf_counter()
        try:
            return native_run(algorithm, *args, **kwargs)
        finally:
            native_seconds = perf_counter() - start

    def finite_mse(target, prediction, *args, **kwargs):
        if not np.isfinite(prediction).all():
            return math.inf
        return native_mse(target, prediction, *args, **kwargs)

    op.NSGA2Algorithm.Run = timed_run
    api.mean_squared_error = finite_mse
    start = perf_counter()
    try:
        model.fit(X, y)
    finally:
        op.NSGA2Algorithm.Run = native_run
        api.mean_squared_error = native_mse
    fit_seconds = perf_counter() - start
    if native_seconds is None:
        raise RuntimeError("Operon did not call the native search")

    raw = []
    score_candidates = {}
    for row in model.pareto_front_:
        tree = row["tree"]
        complexity = int(row["length"])
        train, test, probe = [model.evaluate_model(tree, x) for x, _ in splits]
        with np.errstate(over="ignore", invalid="ignore"):
            mse = float(np.mean(np.square(train.reshape(-1).astype(np.float64) - y)))
        mse = mse if math.isfinite(mse) else math.inf
        tn, tm = errors(test, splits[1][1])
        pn, pm = errors(probe, splits[2][1])
        entry = {
            "origin": "native_frontier", "complexity": complexity, "train_loss": mse,
            "test_nrmse": tn, "test_max": tm, "probe_nrmse": pn, "probe_max": pm,
            "expression": model.get_model_string(tree, precision=17, names=task["variable_names"]),
        }
        raw.append(entry)
        incumbent = score_candidates.get(complexity)
        if complexity <= 30 and math.isfinite(mse) and (incumbent is None or mse < incumbent["train_loss"]):
            score_candidates[complexity] = entry

    best = math.inf
    frontier = []
    for _, entry in sorted(score_candidates.items()):
        if entry["train_loss"] < best:
            frontier.append(dict(entry, origin="frontier"))
            best = entry["train_loss"]
    write_tsv(output / f"{stem}.tsv", FIELDS, raw + frontier)
    receipt = {
        "seed": seed, "budget_seconds": seconds, "search_seconds": native_seconds,
        "fit_seconds": fit_seconds, "stop_reason": "wall_deadline" if native_seconds >= seconds else "native_stop",
        "frontier_count": len(frontier), "native_frontier_count": len(raw),
        "over_size_count": sum(row["complexity"] > 30 for row in raw),
        "native_dtype": str(model.predict(X[:1]).dtype), "operon_version": version("pyoperon"),
        "cpu": cpu, "node": socket.gethostname(), **model.stats_,
    }
    write_tsv(output / f"{stem}.run.tsv", receipt.keys(), [receipt])
    return {"task_id": task["task_id"], "seed": seed, "cpu": cpu, "seconds": native_seconds, "ok": True}


def run_worker(cpu, jobs, bank, output, seconds):
    os.sched_setaffinity(0, {cpu})
    warnings.filterwarnings("ignore", message="Model contains no variables")
    native = api.SymbolicRegressor(**OPTIONS, random_state=887, max_time=1)
    x = np.linspace(0.5, 1.5, 48).reshape(-1, 1)
    native.fit(x, x[:, 0] ** 2)
    assert native.predict(x[:1]).dtype == np.float64, "Operon must evaluate its tree in Float64"
    receipts = []
    for task, seed in jobs:
        try:
            receipt = fit_one(task, seed, bank, output, seconds, cpu)
        except Exception:
            receipt = {"task_id": task["task_id"], "seed": seed, "cpu": cpu, "ok": False}
            (output / f"{task['task_id']}.{seed}.error.txt").write_text(traceback.format_exc())
        receipts.append(receipt)
        print(json.dumps(receipt), flush=True)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tasks = json.loads((args.bank / "blind/manifest.json").read_text())["tasks"]
    if args.task:
        tasks = [task for task in tasks if task["task_id"] == args.task]
        if not tasks:
            parser.error("Unknown task")
    seeds = SEEDS if args.seed is None else [args.seed]
    pairs = [(task, seed) for seed in seeds for task in tasks]
    pairs = pairs[args.shard_index::args.shards]
    cpus = allowed_physical_cpus()[:min(args.workers, len(pairs))]
    if not cpus:
        raise RuntimeError("No physical cores assigned")
    print(f"FITS_START node={socket.gethostname()} cores={len(cpus)} slots={len(pairs)}", flush=True)
    print("CPU_IDS=" + ",".join(map(str, cpus)), flush=True)
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(run_worker, cpu, pairs[i::len(cpus)], args.bank, args.output, args.seconds)
                   for i, cpu in enumerate(cpus)]
        receipts = [receipt for future in futures for receipt in future.result()]
    failures = sum(not r["ok"] for r in receipts)
    (args.output / "summary.json").write_text(json.dumps({
        "node": socket.gethostname(), "cpus": cpus, "slots": len(receipts), "failures": failures,
        "options": OPTIONS, "seeds": seeds, "budget_seconds": args.seconds,
        "operon_version": version("pyoperon"), "operon_path": op.__file__,
    }, indent=2) + "\n")
    print(f"FITS_FINISH slots={len(receipts)} failures={failures}", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
