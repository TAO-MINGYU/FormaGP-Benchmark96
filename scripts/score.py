"""Score native Pareto expressions on frozen symbolic and numerical criteria."""

import argparse
import csv
import io
import json
import math
import signal
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sympy as sp


OPERATORS = {
    "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log,
    "sqrt": sp.sqrt, "safe_log": sp.log, "safe_sqrt": sp.sqrt, "safe_pow": sp.Pow,
}
ERROR_KEYS = ("test_nrmse", "test_max", "probe_nrmse", "probe_max")
ERROR_LIMITS = (1e-3, 5e-3, 1e-3, 5e-3)
SYMBOLIC_TIMEOUT_SECONDS = 60.0
SYMBOLIC_MATCHES = {
    "identity", "algebraic_identity", "fitted_constants", "fitted_normal_form",
    "fitted_cleared_denominator", "fitted_exponential_normal_form",
}


def timeout(_signum, _frame):
    raise TimeoutError


def fitted_structure(actual, expected):
    if actual == expected:
        return True
    if actual.is_Number and expected.is_Number:
        return math.isclose(float(actual), float(expected), rel_tol=0.01, abs_tol=0)
    if actual.func != expected.func or len(actual.args) != len(expected.args) or not actual.args:
        return False
    if actual.is_Add or actual.is_Mul:
        unused = list(actual.args)
        for term in expected.args:
            index = next((i for i, other in enumerate(unused) if fitted_structure(other, term)), None)
            if index is None:
                return False
            unused.pop(index)
        return True
    if actual.is_Pow and (actual.exp - expected.exp).is_zero is not True:
        return False
    return all(fitted_structure(x, y) for x, y in zip(actual.args, expected.args, strict=True))


def matching_rational_form(actual, reference):
    """Clear both denominators before comparing fitted coefficients."""
    actual_num, actual_den = sp.fraction(actual)
    reference_num, reference_den = sp.fraction(reference)
    return fitted_structure(
        sp.expand(actual_num * reference_den),
        sp.expand(reference_num * actual_den),
    )


def matching_exponential_form(actual, reference):
    """Compare rational expressions of the same normalized exponential atoms."""
    atoms = {}

    def lift(node):
        argument = sp.expand(node.args[0])
        constant, varying = argument.as_independent(*argument.free_symbols, as_Add=True)
        if not varying:
            return sp.exp(constant)
        sign = -1 if varying.could_extract_minus_sign() else 1
        key = sp.N(sign * varying, 12)
        atom = atoms.setdefault(key, sp.Dummy("exponential"))
        return sp.exp(constant) * atom**sign

    def rational_form(expr):
        lifted = expr.replace(lambda node: node.func is sp.exp, lift)
        return sp.cancel(sp.N(lifted, 12))

    return matching_rational_form(rational_form(actual), rational_form(reference))


def structural_status(actual, reference):
    if actual.free_symbols - reference.free_symbols:
        return "unresolved_extra_symbols"
    if actual == reference:
        return "identity"
    if fitted_structure(actual, reference):
        return "fitted_constants"
    actual_normal, reference_normal = sp.cancel(actual), sp.cancel(reference)
    if actual_normal == reference_normal:
        return "algebraic_identity"
    if fitted_structure(actual_normal, reference_normal):
        return "fitted_normal_form"
    if any(sp.denom(form) != 1 for form in (actual_normal, reference_normal)) and matching_rational_form(actual_normal, reference_normal):
        return "fitted_cleared_denominator"
    if actual.has(sp.exp) and reference.has(sp.exp) and matching_exponential_form(actual, reference):
        return "fitted_exponential_normal_form"
    return None


def symbolic_status(expression, reference, names, seconds=SYMBOLIC_TIMEOUT_SECONDS):
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        actual = sp.sympify(expression.replace("^", "**"), locals=names)
        status = structural_status(actual, reference)
        if status is not None:
            return status
        if sp.simplify(actual - reference) == 0:
            return "algebraic_identity"
        return "unresolved_symbolic_alignment"
    except (ValueError, TypeError, ArithmeticError, sp.SympifyError, RecursionError):
        return "unresolved_expression"
    except TimeoutError:
        return "unresolved_timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def default_selected(frontier):
    threshold = 1.5 * min(float(row["train_loss"]) for row in frontier)
    top = None
    best = -math.inf
    previous = None
    for row in frontier:
        loss, size = float(row["train_loss"]), int(row["complexity"])
        if previous is None:
            score = 0.0
        elif loss <= 0.0:
            score = math.inf
        else:
            score = -math.log(loss / previous[0]) / (size - previous[1])
        if loss <= threshold and score > best:
            top, best = row, score
        previous = loss, size
    return top


def read_fit_tables(archive_path):
    receipts = {}
    frontiers = {}
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not name.endswith(".tsv"):
                continue
            with archive.extractfile(member) as stream:
                table = io.StringIO(stream.read().decode("utf-8"))
            rows = csv.DictReader(table, delimiter="\t")
            if name.endswith(".run.tsv"):
                receipts[name.removesuffix(".run.tsv")] = next(rows)
            else:
                frontiers[name.removesuffix(".tsv")] = [
                    row for row in rows if row["origin"] == "frontier"
                ]
    return receipts, frontiers


def score_one(frontier, reference, names):
    selected = default_selected(frontier)
    for row in frontier:
        passes = all(float(row[key]) <= limit for key, limit in zip(ERROR_KEYS, ERROR_LIMITS, strict=True))
        row["engineering_equivalent"] = passes
        row["symbolic"] = symbolic_status(row["expression"], reference, names) if passes else "outside_tolerance"
        row["recovered"] = passes and row["symbolic"] in SYMBOLIC_MATCHES
    return {
        "recovered": any(row["recovered"] for row in frontier),
        "engineering_equivalent": any(row["engineering_equivalent"] for row in frontier),
        "selected_recovered": selected["recovered"],
        "selected_engineering_equivalent": selected["engineering_equivalent"],
        "selected_test_nrmse": finite_or_none(float(selected["test_nrmse"])),
        "selected_probe_nrmse": finite_or_none(float(selected["probe_nrmse"])),
        "frontier": frontier,
    }


def finite_or_none(number):
    return number if math.isfinite(number) else None


def totals(rows):
    return {"slots": len(rows), **{name: sum(bool(row.get(name)) for row in rows) for name in (
        "completed", "recovered", "engineering_equivalent", "selected_recovered",
        "selected_engineering_equivalent",
    )}}


def score(archive_path, manifest, truth_map, seeds):
    results = []
    receipts, frontiers = read_fit_tables(archive_path)
    for task in manifest["tasks"]:
        task_id = task["task_id"]
        truth = truth_map[task_id]
        names = OPERATORS | {name: sp.Symbol(name, real=True) for name in task["variable_names"]}
        reference = sp.sympify(truth["reference"].replace("^", "**"), locals=names)
        for seed in seeds:
            stem = f"{task_id}.{seed}"
            complete = stem in receipts
            row = {"task_id": task_id, "seed": seed, "group": task["group"],
                   "family_id": truth["family_id"], "condition": truth.get("condition"),
                   "completed": complete}
            if complete:
                row["native"] = receipts[stem]
                if frontier := frontiers[stem]:
                    row.update(score_one(frontier, reference, names))
            results.append(row)
    groups = defaultdict(list)
    cases = defaultdict(list)
    for row in results:
        groups[row["group"]].append(row)
        cases[row["task_id"]].append(row)
    return {
        "totals": totals(results),
        "cases_with_a_recovery": sum(any(row.get("recovered") for row in rows) for rows in cases.values()),
        "cases": len(cases),
        "groups": {key: totals(rows) for key, rows in sorted(groups.items())},
        "rows": results,
    }


def compare(left, right):
    baseline = {(row["task_id"], row["seed"]): row for row in left["rows"]}
    candidate = {(row["task_id"], row["seed"]): row for row in right["rows"]}
    assert baseline.keys() == candidate.keys()
    families = defaultdict(list)
    changes = Counter()
    for key, old in baseline.items():
        new = candidate[key]
        gain = int(new.get("recovered", False)) - int(old.get("recovered", False))
        families[old["family_id"]].append((int(old.get("recovered", False)), gain))
        changes[gain] += 1
    old = left["totals"]["recovered"]
    new = right["totals"]["recovered"]
    needed = (3 * old + 1) // 2 if old else None
    family_totals = np.array([np.sum(rows, axis=0) for rows in families.values()])
    bootstrap_idx = np.random.default_rng(4421).integers(0, len(family_totals), (10000, len(family_totals)))
    bootstrap = family_totals[bootstrap_idx].sum(axis=1)
    defined = bootstrap[:, 0] > 0
    return {
        "denominator": len(baseline),
        "baseline_recovered": old,
        "candidate_recovered": new,
        "relative_improvement": (new - old) / old if old else None,
        "needed_for_50_percent": needed,
        "meets_target": new >= needed if needed is not None else False,
        "win_tie_loss": [changes[1], changes[0], changes[-1]],
        "independent_families": len(families),
        "family_bootstrap_95_percent_for_relative_gain": np.quantile(
            bootstrap[defined, 1] / bootstrap[defined, 0], [0.025, 0.975]
        ).tolist() if any(defined) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("scoring", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, timeout)
    manifest = json.loads(args.manifest.read_text())
    truth_map = {task["task_id"]: task for task in json.loads(args.scoring.read_text())["tasks"]}
    report = score(args.archive, manifest, truth_map, args.seeds)
    if args.baseline is not None:
        report["comparison"] = compare(json.loads(args.baseline.read_text()), report)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
