#!/usr/bin/env python3
"""Generate frozen synthetic GPSR inputs from separately stored family specifications.

The search runner consumes manifest.json and the named NPZ files only. Reference
expressions, coefficients and active-feature counts belong to scoring.json.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import sympy as sp


OPERATORS = {"binary": ["+", "-", "*", "/"], "unary": ["sin", "cos", "exp", "log", "sqrt"]}
COUNTS = {"train": 384, "test": 512, "probe": 2048}
CONDITIONS = [("simple", 0), ("real", 0), ("simple", 2), ("real", 2)]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def stable_npz(path, arrays):
    # Explicit timestamps make byte hashes independent of the generation date.
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in sorted(arrays.items()):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(array, dtype="<f8"), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


def lhs(rng, n, bounds):
    unit = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in bounds])
    limits = np.asarray(bounds)
    return limits[:, 0] + unit * (limits[:, 1] - limits[:, 0])


def sample_family(seed, bounds):
    rng = np.random.default_rng(seed)
    train_bounds = bounds + [[-2.0, 2.0], [-2.0, 2.0]]
    active = len(bounds)
    limits = np.asarray(bounds)
    midpoint = limits.mean(axis=1)
    half = (limits[:, 1] - limits[:, 0]) * 0.625
    expanded = np.column_stack([midpoint - half, midpoint + half])
    probe_bounds = expanded.tolist() + [[-2.5, 2.5], [-2.5, 2.5]]
    result = {key: lhs(rng, COUNTS[key], train_bounds) for key in ("train", "test")}
    # Every probe row is outside the training box in at least one active input.
    batches, total = [], 0
    while total < COUNTS["probe"]:
        values = lhs(rng, 2 * COUNTS["probe"], probe_bounds)
        outside = ((values[:, :active] < limits[:, 0]) | (values[:, :active] > limits[:, 1])).any(axis=1)
        values = values[outside]
        batches.append(values)
        total += len(values)
    result["probe"] = np.concatenate(batches)[:COUNTS["probe"]]
    return result, train_bounds, probe_bounds


def expression(template, coefficients):
    value = sp.sympify(template)
    return value.subs({sp.Symbol(k): sp.Rational(str(v)) for k, v in coefficients.items()})


def tree_nodes(value):
    """Count arithmetic tree nodes, expanding positive integer powers as products."""
    if value.is_Atom:
        return 1
    if value.is_Pow and value.exp.is_Integer and value.exp > 0:
        count = int(value.exp)
        return count * tree_nodes(value.base) + count - 1
    if value.is_Pow and value.exp == -1:
        return 2 + tree_nodes(value.base)
    if value.is_Pow and value.exp == sp.Rational(1, 2):
        return 1 + tree_nodes(value.base)
    return max(1, len(value.args) - 1) + sum(tree_nodes(arg) for arg in value.args)


def generate(spec_path, bank_root, split):
    spec = json.loads(spec_path.read_text())
    output = bank_root / split
    (output / "data").mkdir(parents=True, exist_ok=True)
    tasks, scoring, checks = [], [], []
    pilot_ids = []
    for family_index, family in enumerate(spec["families"]):
        active = len(family["bounds"])
        family_seed = int(spec["seed"]) + 1009 * (family_index + 1)
        sample, bounds, probe_bounds = sample_family(family_seed, family["bounds"])
        for condition_index, (constant_type, extras) in enumerate(CONDITIONS):
            task_id = f"{spec['prefix']}{4 * family_index + condition_index + 1:03d}"
            n_features = active + extras
            names = [f"x{j+1}" for j in range(n_features)]
            permutation = np.random.default_rng(family_seed + 53 * n_features).permutation(n_features)
            rename = {sp.Symbol(f"x{int(old)+1}"): sp.Symbol(f"x{new+1}")
                      for new, old in enumerate(permutation)}
            reference = expression(family["template"], family[constant_type]).xreplace(rename)
            evaluate = sp.lambdify(sp.symbols(names), reference, "numpy", cse=False)
            arrays = {}
            for section, values in sample.items():
                x = values[:, :n_features][:, permutation].copy()
                y = np.asarray(evaluate(*x.T), dtype=float)
                assert y.shape == (COUNTS[section],), (task_id, section, y.shape)
                assert np.isfinite(y).all() and np.std(y) > 1e-8, (task_id, section)
                arrays[f"X_{section}"] = x
                arrays[f"y_{section}"] = y
            relative = Path(split) / "data" / f"{task_id}.npz"
            stable_npz(bank_root / relative, arrays)
            task = {
                "task_id": task_id, "group": family["group"], "data_path": str(relative),
                "data_sha256": sha256(bank_root / relative), "n_features": n_features,
                "variable_names": names, "data_seed": family_seed,
                "n_train": COUNTS["train"], "n_test": COUNTS["test"], "n_probe": COUNTS["probe"],
            }
            tasks.append(task)
            scoring.append({
                "task_id": task_id, "reference": str(reference), "family_id": family["family_id"],
                "group": family["group"], "condition": f"{constant_type}_{'clean' if extras == 0 else 'distractors'}",
                "constant_type": constant_type, "n_distractors": extras, "n_active_features": active,
                "template": family["template"], "coefficients": family[constant_type],
                "substructures": [str(expression(s, family[constant_type]).xreplace(rename)) for s in family["substructures"]],
                "reference_tree_nodes": tree_nodes(reference),
                "feature_source_indices": permutation.tolist(),
                "active_feature_names": [names[j] for j, old in enumerate(permutation) if old < active],
                "domains": {"train_test": [bounds[j] for j in permutation], "probe_box": [probe_bounds[j] for j in permutation],
                            "probe_rule": "at_least_one_active_coordinate_outside_training_box"},
            })
            checks.append({"task_id": task_id, "finite": True,
                           "std_y_train": float(np.std(arrays["y_train"])),
                           "max_abs_y_probe": float(np.max(np.abs(arrays["y_probe"]))),
                           "reference_tree_nodes": tree_nodes(reference)})
            if condition_index == family_index % 4:
                pilot_ids.append(task_id)
    group_counts = {group: sum(t["group"] == group for t in tasks) for group in sorted({t["group"] for t in tasks})}
    common = {"schema_version": "gpsr-bank-v1", "split": split, "operator_profile": OPERATORS,
              "n_tasks": len(tasks), "n_families": len(spec["families"]), "group_counts": group_counts,
              "data_path_base": "bank_root", "independent_unit": "formula_family",
              "generator_sha256": sha256(Path(__file__)), "spec_sha256": sha256(spec_path)}
    save_json(output / "manifest.json", {**common, "tasks": tasks})
    save_json(output / "scoring.json", {**common, "tasks": scoring})
    save_json(output / "validation.json", {"n_tasks": len(tasks), "checks": checks})
    if split == "train":
        pilot = {**common, "split": "public_pilot", "n_tasks": len(pilot_ids),
                 "group_counts": {group: sum(task["group"] == group and task["task_id"] in pilot_ids for task in tasks) for group in group_counts},
                 "selection_rule": "family_index_modulo_four_condition_frozen_before_any_baseline",
                 "tasks": [task for task in tasks if task["task_id"] in pilot_ids]}
        save_json(output / "pilot_manifest.json", pilot)
    return {"split": split, "n_tasks": len(tasks), "n_families": len(spec["families"]),
            "group_counts": group_counts, "manifest_sha256": sha256(output / "manifest.json"),
            "scoring_sha256": sha256(output / "scoring.json"), "spec_sha256": sha256(spec_path),
            "data_bytes": sum((bank_root / t["data_path"]).stat().st_size for t in tasks)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--split", choices=["train", "blind"], required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.spec, args.bank_root, args.split), sort_keys=True))
