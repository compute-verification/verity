# Benchmarks

What Verity costs, measured. A benchmark is one question answered with one or two numbers against a stated baseline,
and only where its guard holds: the verifier accepted the honest run measured, or a stated equality held. There are
seven, each a directory with one `benchmark.py`. One that cannot run on the machine refuses, naming what it needs, and
writes nothing.

| benchmark | measures | relative to | needs |
| --- | --- | --- | --- |
| `serving` | an arm's throughput and p90 latency; arms `stock`, `recording`, `commitments`, `pouw`, `memory`, `attester`, `all` | stock vLLM on the same requests, interleaved, with a stock-against-stock control | the configuration's cards and the pinned vLLM |
| `pouw` | the share of GPU effort that stays useful work, and a served linear's slowdown | vLLM's FP8 GEMM on the same operands and card, pass by pass in turn | the card of the scheme's build and its cubin (`--cubin`) |
| `proving` | proof blocks and AND gates proved a second; configurations `gpu`, `cpu` | none: a rate of one prover process | Flock's prover: its CUDA binary (`--flock`) for `gpu`, its checkout and toolchain for `cpu` |
| `verifier` | seconds per description byte, and growth with the unrolled circuit | the check at the sweep's smallest point | Lean's built policy verifier |
| `quality` | perplexity with Verity's matmul path | the same checkpoint with its linears as shipped | an H100 or H200 and Pearl-C's cubin |
| `memory` | throughput while PoUB's prover passes over the store | the same engines before the audit | an NVIDIA GPU, nvcc, Lean, vLLM |
| `profile` | the worst block's unregistered input bits, description bytes per token | none: read off an honest epoch's Program | a CPU |

## Run one

~~~sh
verity bench                                            # every benchmark: its question, numbers, baseline and guard
verity bench NAME --configuration C [--PARAMETER V ...] [--out DIR]
~~~

The record is `DIR/result.json`, one `Result` (`tools/measure`, the format calibration's probes write too): each
number's mean and 95% interval over its repetitions, the guard, the commit, the machine, the GPU binaries' digests and
the input dataset's identity. Exit 0: the guard held; 1: it failed and no number is written; 2: refused. On a node,
serving's phases run as `serving/session.sh` (its README).

## Add one

A directory `NAME/` whose `benchmark.py` binds `BENCHMARK` (`bench.py`'s `Benchmark`): a question, one or two
`Number`s, the baseline, the guard, default parameters and `measure(configuration, parameters, out) -> Measured`, which
raises `Refused` naming what is missing. Requests come through `workload.py`: an input dataset of `library/datasets`
under a timing rule. The seam that needs hardware is one function its tests fake. Tests are `tests/benchmarks/NAME/`, a
suite of its own at the smallest size that runs the code; `bench.py`'s and `workload.py`'s are `tests/benchmarks/bench/`.

A measurement that chooses a parameter is a probe and goes in `calibration/`; a number about the team's process, in
`infra/metrics/`.

Four files here are no benchmark's: `one_stage/composite.py`, `verifier_cost/tmpl_layouts.py`, `pouw/pearlc_census.py`
and `numerical/python/verity_numerical/bench/unit_costs_menu.py`. A Lean file names each one's path, and each moves
when that comment does (`unplaced/README.md`).
