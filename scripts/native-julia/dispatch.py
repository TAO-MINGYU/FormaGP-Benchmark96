"""Stage a frozen bank and run matched one-core native GPSR fits."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

import numpy as np


def physical_cpus():
    seen = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (topology / "thread_siblings_list").read_text().strip()
        if siblings not in seen:
            seen.add(siblings)
            yield cpu


def stage_input(task, bank, stage):
    target = stage / "inputs" / task["task_id"]
    target.mkdir(parents=True)
    (target / "variables.txt").write_text("\t".join(task["variable_names"]) + "\n")
    with np.load(bank / task["data_path"], allow_pickle=False) as data:
        for split in ("train", "test", "probe"):
            xy = np.column_stack((data[f"X_{split}"], data[f"y_{split}"]))
            np.savetxt(target / f"{split}.tsv", xy, delimiter="\t", fmt="%.17g")
    return target


def run_fit(args, path, seed, available):
    cpu = available.get()
    stem = args.results / f"{path.name}.{seed}"
    command = ["taskset", "-c", str(cpu), args.julia, "--startup-file=no",
               f"--project={args.stage / 'project'}", args.runner,
               str(args.stage / "core"), str(path), str(stem), str(seed), str(args.seconds)]
    try:
        with (args.results / f"{stem.name}.log").open("w") as log:
            log.write(f"cpu={cpu} seed={seed}\n")
            log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        return {"task_id": path.name, "seed": seed, "cpu": cpu, "exit": result.returncode}
    finally:
        available.put(cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("julia")
    parser.add_argument("runner")
    parser.add_argument("seconds", type=float)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    paths = [stage_input(task, args.bank, args.stage) for task in manifest["tasks"]]
    pairs = [(path, seed) for seed in args.seeds for path in paths]
    cpus = list(physical_cpus())
    workers = min(len(cpus), len(pairs))
    available = SimpleQueue()
    for cpu in cpus[:workers]:
        available.put(cpu)
    print(f"FITS_START node={os.uname().nodename} cores={workers} slots={len(pairs)}",
          flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, (args.results / "slots.jsonl").open("w") as out:
        pending = [pool.submit(run_fit, args, path, seed, available) for path, seed in pairs]
        failures = 0
        for future in pending:
            receipt = future.result()
            failures += receipt["exit"] != 0
            out.write(json.dumps(receipt) + "\n")
            out.flush()
    print(f"FITS_FINISH slots={len(pairs)} failures={failures}", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
