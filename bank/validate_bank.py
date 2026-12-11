#!/usr/bin/env python3
"""Check a frozen generated bank without launching symbolic-regression searches."""
import argparse
import collections
import json
from pathlib import Path
import tempfile

import numpy as np

from generate_bank import COUNTS, generate, save_json, sha256


def validate(root, split, spec_path):
    spec = json.loads(spec_path.read_text())
    lock = json.loads((root / "DESIGN_LOCK.json").read_text())
    manifest = json.loads((root / split / "manifest.json").read_text())
    scoring = json.loads((root / split / "scoring.json").read_text())
    assert lock["spec_sha256"] == sha256(spec_path) == manifest["spec_sha256"]
    assert len(manifest["tasks"]) == len(scoring["tasks"]) == 4 * len(spec["families"])
    assert manifest["group_counts"] == lock["group_counts"]
    public = split == "train"
    group_strata = {}
    for group in manifest["group_counts"]:
        counts = dict(collections.Counter(f["difficulty"] for f in spec["families"] if f["group"] == group))
        expected = {"basic": 2 if public else 4} if group == "control" else {"medium": 1 if public else 2, "hard": 1 if public else 2}
        assert counts == expected
        group_strata[group] = counts
    for fi, family in enumerate(spec["families"]):
        paired_inputs = {}
        for ci in range(4):
            task, truth = manifest["tasks"][4 * fi + ci], scoring["tasks"][4 * fi + ci]
            assert task["task_id"] == truth["task_id"]
            assert truth["reference_tree_nodes"] <= 30
            path = root / task["data_path"]
            assert sha256(path) == task["data_sha256"]
            active = len(family["bounds"])
            perm = truth["feature_source_indices"]
            with np.load(path) as arrays:
                for section, n_rows in COUNTS.items():
                    x, y = arrays["X_" + section], arrays["y_" + section]
                    assert x.shape == (n_rows, task["n_features"]) and y.shape == (n_rows,)
                    assert x.dtype == np.float64 and y.dtype == np.float64
                    assert np.isfinite(x).all() and np.isfinite(y).all() and np.std(y) > 1e-8
                    assert len(np.unique(x, axis=0)) == n_rows
                    original = x[:, np.argsort(perm)][:, :active]
                    if ci == 0:
                        paired_inputs[section] = original.copy()
                    else:
                        assert np.array_equal(original, paired_inputs[section])
                    variables = {f"x{i + 1}": original[:, i] for i in range(active)}
                    scope = {name: getattr(np, name) for name in ("sin", "cos", "exp", "log", "sqrt")}
                    scope.update(family[truth["constant_type"]])
                    scope.update(variables)
                    replay = eval(family["template"], {"__builtins__": {}}, scope)
                    np.testing.assert_allclose(replay, y, rtol=1e-13, atol=1e-13)
                    limits = np.asarray(family["bounds"])
                    outside = ((original < limits[:, 0]) | (original > limits[:, 1])).any(axis=1)
                    assert outside.all() if section == "probe" else not outside.any()
    with tempfile.TemporaryDirectory(prefix="gpsr-round10-rebuild-") as tmp:
        rebuilt = Path(tmp)
        generate(spec_path, rebuilt, split)
        originals = [root / split / name for name in ("manifest.json", "scoring.json", "validation.json")]
        originals += [root / task["data_path"] for task in manifest["tasks"]]
        if public:
            originals.append(root / split / "pilot_manifest.json")
        for original in originals:
            assert original.read_bytes() == (rebuilt / original.relative_to(root)).read_bytes()
    result = {
        "schema_version": "gpsr-bank-v1", "scope": "round10_generation_only_no_searches", "split": split,
        "n_tasks": manifest["n_tasks"], "n_families": manifest["n_families"],
        "group_counts": manifest["group_counts"], "family_difficulty_counts": group_strata,
        "design_lock_unchanged": True, "finite_nonconstant": "passed",
        "direct_template_replay": "passed_rtol_1e-13_atol_1e-13",
        "paired_active_inputs": "bitwise_equal_all_four_conditions",
        "probe_outside_training_box": "all_rows", "unique_rows_within_each_dataset": "passed",
        "representable_within_maxsize_30": True, "manifest_scoring_npz_byte_rebuild": "passed",
        "old_exclusions_used": "opaque fingerprints only",
        "prior_holdout_truth_or_outcomes_read": False, "candidate_code_read": False,
        "difficulty_claim": "preregistered medium/hard strata; no recovery-based case selection"
    }
    save_json(root / "GENERATION_VALIDATION.json", result)
    return {"n_tasks": result["n_tasks"], "n_families": result["n_families"], "validation": "passed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "blind"], required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.bank_root.resolve(), args.split, args.spec.resolve())))
