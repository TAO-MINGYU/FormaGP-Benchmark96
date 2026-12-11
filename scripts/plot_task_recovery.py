"""Plot strict frontier recovery and the best selected-model error for unrecovered tasks."""

import csv
from collections import defaultdict
from pathlib import Path
import math

from draw_task_recovery import plot

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("FormaGP", "PySR", "Operon")
SEEDS = {17, 43, 59, 73, 101}


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def task_points():
    catalog = table(ROOT / "catalog/tasks.csv")
    fits = defaultdict(list)
    for row in table(ROOT / "results/by-run.csv"):
        fits[(row["method"], row["task_id"])].append(row)

    points = []
    for task in catalog:
        task_id = task["task_id"]
        for method in METHODS:
            rows = fits[method, task_id]
            assert len(rows) == len(SEEDS) and {int(row["seed"]) for row in rows} == SEEDS
            recovered = sum(int(row["recovered"]) for row in rows)
            best = None
            if recovered == 0:
                scores = (float(row["selected_test_nrmse"]) for row in rows if row["selected_test_nrmse"])
                best = min((val for val in scores if math.isfinite(val)), default=None)
            points.append({
                "task_id": task_id, "group": task["group"], "method": method,
                "strictly_recovering_seeds": recovered, "best_selected_test_nrmse_if_unrecovered": best,
            })
    return points


def write_points(points):
    name = ROOT / "results/task-recovery-and-test-error.csv"
    with name.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)



def main():
    path = ROOT / "figures/96-task-recovery-and-test-error.pdf"
    path.parent.mkdir(exist_ok=True)
    points = task_points()
    write_points(points)
    plot(ROOT / "results/task-recovery-and-test-error.csv", path)


if __name__ == "__main__":
    main()
