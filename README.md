# FormaGP 96-task symbolic regression benchmark

This release contains the frozen synthetic benchmark, its reference equations,
and the archived three-method comparison reported in the FormaGP manuscript.
Each of 24 formula families contributes four variants, crossing two coefficient
settings with the presence or absence of two irrelevant inputs. Each task has
384 training, 512 in-domain test, and 2,048 extrapolation observations.
Search uses training targets alone. The two held-out sets are evaluated after
the native search returns.

| Method | Strict frontier | Equivalent frontier | Strict selected | Equivalent selected |
| --- | ---: | ---: | ---: | ---: |
| FormaGP | 311/480 | 417/480 | 292/480 | 416/480 |
| PySR | 98/480 | 186/480 | 90/480 | 180/480 |
| Operon | 26/480 | 123/480 | 25/480 | 113/480 |

## Benchmark reproduction downloads

This repository was recreated from the frozen bank and preserved search outputs.
The release address continues to identify the same benchmark.

The [96-task benchmark reproduction release](https://github.com/TAO-MINGYU/FormaGP-Benchmark96/releases/tag/designed-96-reproduction) has two downloads.

| Download | Contents |
| --- | --- |
| `formagp-96-benchmark-reproduction.tar.gz` | The whole benchmark, including frozen splits, reference equations, run scripts, parameter settings, software versions, dependency locks, scoring tools, archived results, and the figure. |
| `formagp-96-archived-results.tar.gz` | The stored candidate frontiers for all 1,440 fits, compact per-fit and per-group scores, and the data underlying the plotted comparison. |

| Material | Where to find it |
| --- | --- |
| Task bank and exact equations | [Frozen bank](bank/blind) and [task catalog](catalog/tasks.csv) |
| Run scripts and parameters for each solver | [Software versions and run parameters](RUN_PARAMETERS.md) |
| Versions, source identifiers, and environment locks | [Protocol record](protocol.json) and [environments](environments) |
| Archived results and figure | [Results](results) and [task-level figure](figures/96-task-recovery-and-test-error.pdf) |

## Why these tasks were designed

The benchmark uses known target formulas so recovery can be checked directly.
The basic controls show whether a solver can recover straightforward
structures within the same budget. The other groups target named structural
demands, including nesting, variable interactions, constant estimation,
sums of distinct terms, and numerator–denominator structure. This organization
locates recovery differences in particular task groups. Within a family, all
four variants reuse the same active-variable sample points. Varying the
coefficients and adding two independent irrelevant inputs gives paired tests
of sensitivity to these two changes. The extrapolation set probes whether an
expression remains accurate beyond the training box.

## Check the recorded results

```sh
sha256sum -c SHA256SUMS
python scripts/check_results.py
```

The checker validates all frozen inputs against their manifest, joins the
catalog with the reference formulas, verifies all 1,440 paired result records
and prints the four main metrics. See [the catalog](catalog/tasks.csv),
[by-group counts](results/by-group.csv), and [individual fits](results/by-run.csv).
The three `*-frontiers.json.gz` files retain the stored native candidates
and their training loss, complexity, two-domain errors, and symbolic audit
outcomes. Machine-specific paths and CPU identifiers were omitted from
the public export.

The archived scores include the completed post-search symbolic audit.
See [the audit procedure and candidate-level records](SYMBOLIC_AUDIT.md).

## Reproduce the figure

Panel (a) counts the seeds in which a method's archived frontier contains
a strict match, from one to five, with zero-recovery points omitted. Panel (b) is conditional on zero strict
recoveries for that method and task. It shows the minimum in-domain test
NRMSE across the five benchmark-selected expressions, with lower values
indicating better prediction. The plotted set in panel (b) is specific to
each method. Markers are offset slightly to keep coincident points visible.

```sh
python -m pip install matplotlib==3.10.0
python scripts/plot_task_recovery.py
```

This regenerates the vector figure and the [288-row plot data CSV](results/task-recovery-and-test-error.csv)
from the recorded fit scores.

## Run the comparison

The original workload requested 20 seconds of warmed native search per fit.
Each solver ran on one physical core and one computation thread per fit.
All methods used double precision, the five seeds `17 43 59 73 101`, and
the same frozen data and operator vocabulary. The original Operon batch
used a different node placement and batch concurrency. Full version,
source and build provenance is in [protocol.json](protocol.json).

Use Linux, Python 3.11 and Julia 1.10.3. The Julia runners call the native
engines directly, matching how the experiment was run. The public FormaGP
runner pins the official FormaGPCore 0.1.0 tree through its Manifest, and
the PySR runner pins SymbolicRegression.jl 2.0.0-beta.8, the core of PySR
2.0.0b3. The table contains archived fits from the pre-rename native FormaGP
source. Its production Julia source matches the public release after
normalizing the package rename and comment-only lines. Keep the archived
results and a fresh replay distinct because time-limited search depends on
the runtime environment and hardware.

```sh
for method in formagp pysr; do
  JULIA_CONDAPKG_BACKEND=Null julia --project="environments/$method" -e 'using Pkg; Pkg.instantiate()'
  JULIA_CONDAPKG_BACKEND=Null python scripts/run_julia.py "$method" "output/$method" --workers 1
  tar -czf "output/$method.tar.gz" -C "output/$method" .
  python scripts/score.py bank/blind/manifest.json bank/blind/scoring.json \
    "output/$method.tar.gz" "output/$method-scores.json" --seeds 17 43 59 73 101
done
```

For Operon, the [build recipe](environments/operon/build.sh) lists the original
upstream source revisions and CMake options. The archived build used GCC
16.2.0, targeted x86-64-v3, and used PyOperon 0.6.1. Point `CC` and `CXX`
at that compiler and ensure its shared runtime libraries are available.
Build and install the wheel in an isolated Python environment.

```sh
python -m pip install -r environments/operon/build-requirements.txt
bash environments/operon/build.sh output/wheels
python -m pip install output/wheels/pyoperon-*.whl
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python scripts/run_operon.py bank output/operon --workers 1
tar -czf output/operon.tar.gz -C output/operon .
python scripts/score.py bank/blind/manifest.json bank/blind/scoring.json \
  output/operon.tar.gz output/operon-scores.json --seeds 17 43 59 73 101
```

Each runner has `--task` and `--seed` options for a small smoke check and
`--workers` to set independent physical-core concurrency. The published
[FormaGP](https://github.com/TAO-MINGYU/FormaGP/releases/tag/0.1.0) and
[FormaGPCore.jl](https://github.com/TAO-MINGYU/FormaGPCore.jl/releases/tag/0.1.0)
packages remain in their official repositories.
