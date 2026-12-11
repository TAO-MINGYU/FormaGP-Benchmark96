"""Verify the remaining symbolic cases with outward interval bounds."""

import argparse
import gzip
import json
import math
from pathlib import Path
import signal

from mpmath import iv
import numpy as np
import sympy as sp

from score import OPERATORS, structural_status, timeout


ROOT = Path(__file__).resolve().parents[1]
iv.dps = 60
UNARY = {sp.sin: iv.sin, sp.cos: iv.cos, sp.exp: iv.exp, sp.log: iv.log, sp.Abs: abs}


def evaluate(expr, values):
    if expr.is_Symbol:
        return values[expr]
    if expr.is_Rational or expr.is_Float:
        fraction = sp.Rational(expr)
        return iv.mpf(int(fraction.p)) / int(fraction.q)
    if expr.is_Add:
        return sum(evaluate(term, values) for term in expr.args)
    if expr.is_Mul:
        product = iv.mpf(1)
        for term in expr.args:
            product *= evaluate(term, values)
        return product
    if expr.is_Pow:
        base, exponent = expr.args
        return evaluate(base, values) ** (int(exponent) if exponent.is_Integer else evaluate(exponent, values))
    return UNARY[expr.func](evaluate(expr.args[0], values))


def find_disagreement(actual, reference, variables, points):
    for split, x in points:
        for index in range(min(len(x), 32)):
            values = {symbol: evaluate(sp.Rational(float(number)), {})
                      for symbol, number in zip(variables, x[index], strict=True)}
            try:
                candidate = evaluate(actual, values)
                target = evaluate(reference, values)
                difference = candidate - target
                if type(difference) != type(iv.mpf(0)) or not all(math.isfinite(float(endpoint)) for endpoint in (difference.a, difference.b)):
                    continue
                margin = iv.mpf("1e-25") * (1 + abs(candidate) + abs(target))
                if difference.a > margin.b or difference.b < -margin.b:
                    return {"split": split, "row": index, "delta_interval": str(difference)}
            except (ValueError, TypeError, ArithmeticError, KeyError):
                continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeouts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, timeout)
    bank = ROOT / "bank"
    manifest = {t["task_id"]: t for t in json.loads((bank/"blind/manifest.json").read_text())["tasks"]}
    refs = {t["task_id"]: t for t in json.loads((bank/"blind/scoring.json").read_text())["tasks"]}
    results = []
    for row in json.loads(args.timeouts.read_text())["candidates"]:
        if row["symbolic"] != "unresolved_timeout":
            continue
        task = row["task"]
        spec = manifest[task]
        symbols = [sp.Symbol(name,real=True) for name in spec["variable_names"]]
        names = OPERATORS | dict(zip(spec["variable_names"], symbols, strict=True))
        reference = sp.sympify(refs[task]["reference"].replace("^","**"),locals=names)
        actual = sp.sympify(row["expression"].replace("^","**"),locals=names)
        updated = {key: row[key] for key in ("task","expression","origins")}
        signal.setitimer(signal.ITIMER_REAL, 60)
        try:
            structural = structural_status(actual, reference)
            if structural is not None:
                updated["symbolic"] = structural
            else:
                with np.load(bank/spec["data_path"]) as sample:
                    witness = find_disagreement(actual, reference, symbols,
                                                [(key,sample[key]) for key in ("X_test","X_probe")])
                updated["symbolic"] = "counterexample_to_identity" if witness else "unresolved_timeout"
                if witness:
                    updated["witness"] = witness
        except TimeoutError:
            updated["symbolic"] = "unresolved_timeout"
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
        results.append(updated)
    args.output.write_text(json.dumps({"interval_decimal_precision":iv.dps, "candidates":results},indent=2)+"\n")


if __name__=="__main__":
    main()
