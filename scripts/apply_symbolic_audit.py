"""Regenerate compact results and frontiers from independently rescored candidates."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from score import SYMBOLIC_MATCHES, default_selected, totals
from plot_task_recovery import task_points, write_points


LABELS = {"formagp": "FormaGP", "pysr": "PySR", "operon": "Operon"}
FIELDS = ("recovered", "engineering_equivalent", "selected_recovered", "selected_engineering_equivalent")
ROOT = Path(__file__).resolve().parents[1]


def recompute(source, receipts):
    verdicts = {}
    for receipt in receipts:
        for item in json.loads(receipt.read_text())["candidates"]:
            for method, task_id, seed, index in item["origins"]:
                key = (method, task_id, seed, index)
                verdicts[key] = (item["expression"], item["symbolic"])

    summaries, fits, remaining = [], [], []
    for method, label in LABELS.items():
        with gzip.open(source / f"{method}-frontiers.json.gz", "rt") as stream:
            data = json.load(stream)
        groups = defaultdict(list)
        cases = Counter()
        for fit in data["rows"]:
            frontier = fit["frontier"]
            for index, candidate in enumerate(frontier):
                key = (method, fit["task_id"], fit["seed"], index)
                if key not in verdicts:
                    continue
                expr, status = verdicts.pop(key)
                assert candidate["expression"] == expr and candidate["engineering_equivalent"], key
                assert candidate["symbolic"] == "unresolved_timeout", key
                candidate["symbolic"] = status
                candidate["recovered"] = status in SYMBOLIC_MATCHES
            selected = default_selected(frontier)
            fit["recovered"] = any(c["recovered"] for c in frontier)
            fit["selected_recovered"] = selected["recovered"]
            if not fit["recovered"] and any(c["symbolic"] == "unresolved_timeout" for c in frontier):
                remaining.append((label, fit["task_id"], fit["seed"]))
            groups[fit["group"]].append(fit)
            cases[fit["task_id"]] += fit["recovered"]
            fits.append({
                "method": label,
                **{k: fit[k] for k in ("task_id", "family_id", "group", "condition", "seed")},
                "completed": int(fit["completed"]),
                "stop_reason": fit["native"]["stop_reason"],
                **{k: int(fit[k]) for k in FIELDS},
                "selected_test_nrmse": fit["selected_test_nrmse"],
                "selected_extrapolation_nrmse": fit["selected_probe_nrmse"],
            })
        data["groups"] = {group: totals(rows) for group, rows in sorted(groups.items())}
        data["totals"] = totals(data["rows"])
        data["cases_with_a_recovery"] = sum(n > 0 for n in cases.values())
        with gzip.GzipFile(ROOT / "results" / f"{method}-frontiers.json.gz", "wb", mtime=0) as stream:
            stream.write((json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode())
        for group, rows in [("overall", data["rows"]), *sorted(groups.items())]:
            task_counts = Counter()
            for fit in rows:
                task_counts[fit["task_id"]] += fit["recovered"]
            summaries.append({
                "method": label, "group": group, "fits": len(rows),
                **{k: sum(r[k] for r in rows) for k in FIELDS},
                "task_count": len(task_counts),
                "at_least_one_strict": sum(n > 0 for n in task_counts.values()),
                "all_five_strict": sum(n == 5 for n in task_counts.values()),
            })
    assert not verdicts, "Some symbolic verdicts did not match the published search archives"
    write_csv(ROOT / "results/by-run.csv", fits)
    write_csv(ROOT / "results/by-group.csv", summaries)
    write_points(task_points())
    print(json.dumps({"counts": [r for r in summaries if r["group"] == "overall"],
                      "fits_with_unconfirmed_timeout_and_no_strict_match": remaining}, indent=2))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Frozen input frontiers from the archived release")
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    recompute(args.source, args.receipts)
