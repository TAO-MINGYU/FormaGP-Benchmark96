"""Check the frozen data and regenerate the paper's summary from all 1,440 fits."""

from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("formagp", "pysr", "operon")
CRITERIA = ("recovered", "engineering_equivalent", "selected_recovered", "selected_engineering_equivalent")


def load(path):
    return json.loads(path.read_text())


def main():
    protocol = load(ROOT / "protocol.json")
    manifest = ROOT / "bank/blind/manifest.json"
    truth = ROOT / "bank/blind/scoring.json"
    for path, key in ((manifest, "manifest_sha256"), (truth, "scoring_manifest_sha256")):
        assert sha256(path.read_bytes()).hexdigest() == protocol[key], path
    tasks = {r["task_id"]: r for r in load(manifest)["tasks"]}
    assert len(tasks) == protocol["tasks"]
    refs = {r["task_id"]: r for r in load(truth)["tasks"]}
    assert tasks.keys() == refs.keys()
    for row in tasks.values():
        path = ROOT / "bank" / row["data_path"]
        assert sha256(path.read_bytes()).hexdigest() == row["data_sha256"], path
    with (ROOT / "catalog/tasks.csv").open() as f:
        catalog = {row["task_id"]: row for row in csv.DictReader(f)}
    assert catalog.keys() == tasks.keys()
    for key, row in catalog.items():
        assert row["reference"] == refs[key]["reference"]
        assert int(row["inputs"]) == tasks[key]["n_features"]
        assert row["data_sha256"] == tasks[key]["data_sha256"]
        assert [int(row[name]) for name in ("train", "test", "extrapolation")] == [
            tasks[key][name] for name in ("n_train", "n_test", "n_probe")
        ]
    expected = {(task, seed) for task in tasks for seed in protocol["seeds"]}
    with (ROOT / "results/by-group.csv").open() as f:
        summary = {(r["method"].lower(), r["group"]): r for r in csv.DictReader(f)}
    with (ROOT / "results/by-run.csv").open() as f:
        run_scores = {(r["method"].lower(), r["task_id"], int(r["seed"])): r for r in csv.DictReader(f)}
    assert len(run_scores) == len(METHODS) * len(expected)
    output = csv.writer(sys.stdout)
    output.writerow(["method", "fits", *CRITERIA, "at_least_one_strict", "all_five_strict"])
    for method in METHODS:
        with gzip.open(ROOT / f"results/{method}-frontiers.json.gz", "rt") as f:
            archive = json.load(f)
        rows = archive["rows"]
        assert len(rows) == len(expected)
        assert {(r["task_id"], r["seed"]) for r in rows} == expected
        for row in rows:
            original = run_scores[method, row["task_id"], row["seed"]]
            assert all(row[key] == bool(int(original[key])) for key in ("completed", *CRITERIA))
        for group in ["overall", *sorted({r["group"] for r in rows})]:
            subset = rows if group == "overall" else [r for r in rows if r["group"] == group]
            assert all(r["completed"] for r in subset)
            counts = [sum(r[key] for r in subset) for key in CRITERIA]
            strict_by_task = Counter(r["task_id"] for r in subset if r["recovered"])
            first = len(strict_by_task)
            all_five = sum(n == len(protocol["seeds"]) for n in strict_by_task.values())
            values = [len(subset), *counts, first, all_five]
            keys = ["fits", *CRITERIA, "at_least_one_strict", "all_five_strict"]
            assert values == [int(summary[method, group][key]) for key in keys]
            if group == "overall":
                output.writerow([method, *values])


if __name__ == "__main__":
    main()
