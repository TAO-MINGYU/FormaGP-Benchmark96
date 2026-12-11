"""Reuse one Julia process for each independent physical-core worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

from dispatch import physical_cpus, stage_input


def run_shard(args, cpu, fits):
    shard = args.stage / f"worker-{cpu}.tsv"
    with shard.open("w") as stream:
        for path, seed in fits:
            stem = args.results / f"{path.name}.{seed}"
            command = (args.stage / "core", path, stem, seed, args.seconds)
            stream.write("\t".join(map(str,command)) + "\n")
    program = ["taskset", "-c", str(cpu), args.julia, "--startup-file=no",
               f"--project={args.stage / 'project'}", str(args.stage / "fit_worker.jl"),
               args.runner, str(shard)]
    with (args.results / f"worker-{cpu}.log").open("w") as log:
        subprocess.run(program, stdout=log, stderr=subprocess.STDOUT, check=False)
    return [
        {"task_id": path.name, "seed": seed, "cpu": cpu,
         "exit": int(not (args.results / f"{path.name}.{seed}.run.tsv").is_file())}
        for path, seed in fits
    ]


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
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    paths = [stage_input(task, args.bank, args.stage) for task in manifest["tasks"]]
    pairs = [(path, seed) for seed in args.seeds for path in paths]
    cpus = list(physical_cpus())[:min(len(pairs), args.workers)]
    print(f"FITS_START cores={len(cpus)} slots={len(pairs)} persistent=true",flush=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool, (args.results / "slots.jsonl").open("w") as out:
        pending = [pool.submit(run_shard,args,cpu,pairs[i::len(cpus)]) for i,cpu in enumerate(cpus)]
        for future in as_completed(pending):
            for receipt in future.result():
                failures += receipt["exit"] != 0
                out.write(json.dumps(receipt) + "\n")
            out.flush()
    print(f"FITS_FINISH slots={len(pairs)} failures={failures}",flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
