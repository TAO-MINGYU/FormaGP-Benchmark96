"""Verify that candidate-level audit evidence matches the archived scores."""

from hashlib import sha256
import gzip
import json
import math
from pathlib import Path

from score import (
    ERROR_KEYS, ERROR_LIMITS, SYMBOLIC_MATCHES, default_selected,
)

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("formagp", "pysr", "operon")


def load(path):
    return json.loads(path.read_text())


def normalized_error(candidate, key):
    value = float(candidate[key])
    return value if math.isfinite(value) else None


def main():
    protocol = load(ROOT / "protocol.json")
    audit = protocol["symbolic_audit"]
    assert sha256((ROOT / "scripts/score.py").read_bytes()).hexdigest() == audit["scorer_sha256"]
    audit_dir = ROOT / "results/audit"
    for filename, digest in audit["receipts"].items():
        assert sha256((audit_dir / filename).read_bytes()).hexdigest() == digest

    extended = load(audit_dir / "extended-symbolic.json")["candidates"]
    interval = load(audit_dir / "interval-counterexamples.json")["candidates"]
    assert len(extended) == audit["extended_candidates"]
    assert len(interval) == audit["completed_by_interval_counterexample"]
    assert len(extended) - len(interval) == audit["structural_and_identity_checks_completed"]
    interval_verdicts = {(item["task"], item["expression"]): item for item in interval}
    assert len(interval_verdicts) == len(interval)

    verdicts = {}
    for item in extended:
        key = item["task"], item["expression"]
        status = item["symbolic"]
        if status == "unresolved_timeout":
            proof = interval_verdicts.pop(key)
            assert proof["origins"] == item["origins"]
            assert proof["symbolic"] == "counterexample_to_identity" and proof.get("witness")
            status = proof["symbolic"]
        for origin in item["origins"]:
            assert origin[1] == item["task"] and tuple(origin) not in verdicts
            verdicts[tuple(origin)] = item["expression"], status
    assert not interval_verdicts

    count = 0
    for method in METHODS:
        with gzip.open(ROOT / f"results/{method}-frontiers.json.gz", "rt") as file:
            rows = json.load(file)["rows"]
        for row in rows:
            frontier = row["frontier"]
            for index, candidate in enumerate(frontier):
                key = method, row["task_id"], row["seed"], index
                passes = all(float(candidate[field]) <= limit
                             for field, limit in zip(ERROR_KEYS, ERROR_LIMITS, strict=True))
                status = candidate["symbolic"]
                assert status != "unresolved_timeout", key
                assert candidate["engineering_equivalent"] == passes, key
                assert candidate["recovered"] == (passes and status in SYMBOLIC_MATCHES), key
                if key in verdicts:
                    assert verdicts.pop(key) == (candidate["expression"], status) and passes, key
                count += 1
            selected = default_selected(frontier)
            for field in ("recovered", "engineering_equivalent"):
                assert row[field] == any(candidate[field] for candidate in frontier)
                assert row["selected_" + field] == selected[field]
            for split in ("test", "probe"):
                key = f"{split}_nrmse"
                assert row["selected_" + key] == normalized_error(selected, key)
    assert not verdicts
    print(f"Verified all {count:,} frontier entries and {len(extended)} audit verdicts.")


if __name__ == "__main__":
    main()
