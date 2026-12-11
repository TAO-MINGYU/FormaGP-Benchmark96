"""Extend symbolic checking of archived, numerically passing candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import signal
import time

import sympy as sp

from score import OPERATORS, SYMBOLIC_TIMEOUT_SECONDS, symbolic_status, timeout


METHODS = ("formagp", "pysr", "operon")
ROOT = Path(__file__).resolve().parents[1]


def audit_one(task):
    task_id, expr, reference, features, seconds = task
    names = OPERATORS | {name: sp.Symbol(name, real=True) for name in features}
    reference = sp.sympify(reference.replace("^", "**"), locals=names)
    signal.signal(signal.SIGALRM, timeout)
    start = time.monotonic()
    status = symbolic_status(expr, reference, names, seconds=seconds)
    return task_id, expr, status, round(time.monotonic() - start, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "results")
    parser.add_argument("--receipt", type=Path, help="Recheck every expression in a released audit receipt")
    parser.add_argument("--seconds", type=float, default=SYMBOLIC_TIMEOUT_SECONDS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = {t["task_id"]: t for t in json.loads((ROOT / "bank/blind/manifest.json").read_text())["tasks"]}
    refs = {t["task_id"]: t for t in json.loads((ROOT / "bank/blind/scoring.json").read_text())["tasks"]}
    workload = {}
    if args.receipt:
        workload = {(a["task"], a["expression"]): a["origins"]
                    for a in json.loads(args.receipt.read_text())["candidates"]}
    else:
        for method in METHODS:
            with gzip.open(args.source / f"{method}-frontiers.json.gz", "rt") as stream:
                rows = json.load(stream)["rows"]
            for row in rows:
                for i, candidate in enumerate(row["frontier"]):
                    if candidate["symbolic"] == "unresolved_timeout":
                        assert candidate["engineering_equivalent"]
                        key = (row["task_id"], candidate["expression"])
                        workload.setdefault(key, []).append([method, row["task_id"], row["seed"], i])
    tasks = [(task, expr, refs[task]["reference"], manifest[task]["variable_names"], args.seconds)
             for task, expr in workload]
    print(f"{len(tasks)} unique expressions, {sum(map(len, workload.values()))} archived occurrences", flush=True)
    output = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task_id, expr, status, time_seconds in pool.map(audit_one, tasks):
            output.append({"task": task_id, "expression": expr, "symbolic": status,
                           "elapsed_seconds": time_seconds, "origins": workload[task_id, expr]})
    args.output.write_text(json.dumps({"symbolic_timeout_seconds": args.seconds,
                                       "sympy": sp.__version__, "candidates": output}, indent=2) + "\n")


if __name__ == "__main__":
    main()
