"""Run the archived native search protocol with one pinned Julia worker per core."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("formagp", "pysr"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()

    method = args.method
    package, version = {
        "formagp": ("FormaGPCore", "0.1.0"),
        "pysr": ("SymbolicRegression", "2.0.0-beta.8"),
    }[method]
    julia = shutil.which(args.julia)
    if julia is None:
        parser.error("Julia 1.10.3 is required")
    project = (args.project or ROOT / "environments" / method).resolve()
    bank = ROOT / "bank"
    bank_manifest = json.loads((bank / "blind/manifest.json").read_text())
    if args.task:
        bank_manifest["tasks"] = [task for task in bank_manifest["tasks"] if task["task_id"] == args.task]
        if not bank_manifest["tasks"]:
            parser.error("Unknown task")
    seeds = [17, 43, 59, 73, 101] if args.seed is None else [args.seed]
    if args.workers < 1 or args.seconds <= 0:
        parser.error("Workers and search seconds must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True)
    env = os.environ | {name: "1" for name in (
        "JULIA_NUM_THREADS", "JULIA_NUM_PRECOMPILE_TASKS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    )}
    env["JULIA_LOAD_PATH"] = "@:@stdlib"
    program = (
        f'using {package}; @assert VERSION == v"1.10.3"; '
        f'@assert Base.pkgversion({package}) == v"{version}"; '
        f'@assert {package}.PRECOMPILE_FLOAT64; '
        f'print(dirname(dirname(pathof({package}))))'
    )
    package_directory = subprocess.check_output(
        [julia, "--startup-file=no", f"--project={project}", "-e", program], env=env, text=True,
    ).strip()
    src = ROOT / "scripts/native-julia"
    with tempfile.TemporaryDirectory(prefix="formagp-benchmark96-") as temp:
        stage = Path(temp)
        (stage / "core").symlink_to(package_directory)
        (stage / "project").symlink_to(project)
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(bank_manifest))
        shutil.copyfile(src / "fit_worker.jl", stage / "fit_worker.jl")
        subprocess.run(
            [sys.executable, str(src / "persistent_dispatch.py"), str(manifest), str(bank), str(stage),
             str(output), julia, str(src / f"{method}.jl"), str(args.seconds), *map(str, seeds),
             "--workers", str(args.workers)], env=env, check=True,
        )


if __name__ == "__main__":
    main()
