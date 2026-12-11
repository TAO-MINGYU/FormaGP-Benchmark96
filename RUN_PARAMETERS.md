# Software versions and run parameters

The [protocol record](protocol.json) gives the frozen data hashes, exact source
identifiers, and archived score hashes. The tables below describe the search
and evaluation settings used for the recorded comparison. The scripts are
the executable definitions, including options inherited from the pinned
engine when an argument is omitted.

## Shared fit settings

| Setting | Value |
| --- | --- |
| Workload | 96 tasks, 480 fits per method |
| Seeds | `17 43 59 73 101` |
| Native search budget | 20 seconds after warmup per fit |
| CPU resources | One physical CPU core and one computation thread per fit |
| Numeric arithmetic | Double precision |
| Operator vocabulary | Binary `+ - * /`; unary `sin cos exp log sqrt` |
| Data | 384 training, 512 in-domain test, and 2,048 extrapolation observations per task |
| Symbolic audit | Up to 60 seconds per previously timed-out candidate after search, followed by structural checks and held-out interval counterexamples for the remaining cases. |
| Scoring | [Frozen scorer](scripts/score.py), using both held-out sets and the same training-based model selection rule |

## Software-specific setup

| Method | Version and source | Runner and settings |
| --- | --- | --- |
| FormaGP | Public reproduction uses [FormaGPCore.jl 0.1.0](https://github.com/TAO-MINGYU/FormaGPCore.jl/releases/tag/0.1.0) with Julia 1.10.3. The archived native Core source and its relationship to the public build are recorded in [protocol.json](protocol.json). | [Native options](scripts/native-julia/formagp.jl) and [launch script](scripts/run_julia.py). Empirical formula mode, least squares/BFGS, serial deterministic search, and the native deadline callback. AFE, RNN-GPSR and the approximate search surrogate are disabled. The pinned native defaults supply 31 populations, 27 members per population, a complexity limit of 30, and a deadline-adjusted iteration length of 77 cycles for the 20-second setting. |
| PySR | PySR 2.0.0b3 with SymbolicRegression.jl 2.0.0-beta.8 and Julia 1.10.3. The script calls its Julia engine directly. | [Native options](scripts/native-julia/pysr.jl) and [launch script](scripts/run_julia.py). Serial deterministic search with the native deadline callback. The script sets 31 populations, 27 members per population, a complexity limit of 30, 77 cycles per iteration, constant optimization probability 0.14, and two optimizer restarts. |
| Operon | PyOperon 0.6.1, with the binding and native revisions pinned in [protocol.json](protocol.json). The [build recipe](environments/operon/build.sh) records its compiler settings. | [Run script and options](scripts/run_operon.py). Objectives are mean squared error and expression length, with 1,000 individuals and Levenberg–Marquardt constant optimization capped at 10 iterations. Tree length and depth are capped at 30 before the native affine wrapper. For scoring, the exported frontier also applies a 30-node limit after wrapping. |

The Julia environments are locked in [environments/formagp](environments/formagp)
and [environments/pysr](environments/pysr). Operon's source dependencies and wheel
build tools are listed in [environments/operon](environments/operon). See the
[README](README.md#run-the-comparison) for commands and output layout.
