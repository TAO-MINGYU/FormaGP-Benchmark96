"""Reapply the frozen symbolic scorer to stored native frontier candidates."""
import argparse
import gzip
import json
from pathlib import Path
import signal

import sympy as sp

from score import OPERATORS, score_one, timeout

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("formagp", "pysr", "operon"))
    parser.add_argument("--task")
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, timeout)
    bank = ROOT / "bank/blind"
    manifest = {row["task_id"]: row for row in json.loads((bank / "manifest.json").read_text())["tasks"]}
    refs = {row["task_id"]: row["reference"] for row in json.loads((bank / "scoring.json").read_text())["tasks"]}
    with gzip.open(ROOT / f"results/{args.method}-frontiers.json.gz", "rt") as f:
        rows = json.load(f)["rows"]
    if args.task:
        if args.task not in manifest:
            parser.error("Unknown task")
        rows = [row for row in rows if row["task_id"] == args.task]
    differences = []
    for row in rows:
        task, seed = row["task_id"], row["seed"]
        names = OPERATORS | {name: sp.Symbol(name, real=True) for name in manifest[task]["variable_names"]}
        expected = sp.sympify(refs[task].replace("^", "**"), locals=names)
        rescored = score_one(row["frontier"], expected, names)
        for field in ("recovered", "engineering_equivalent", "selected_recovered", "selected_engineering_equivalent"):
            if rescored[field] != row[field]:
                differences.append({"task_id": task, "seed": seed, "metric": field,
                                    "archived": row[field], "rescored": rescored[field]})
    print(json.dumps({"method": args.method, "fits": len(rows), "differences": differences}, indent=2))
    return int(bool(differences))


if __name__ == "__main__":
    raise SystemExit(main())
