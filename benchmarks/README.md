# Benchmarks

A benchmark is one question about Verity, answered with one or two numbers against a stated baseline, measured only
where its guard holds (the verifier accepted the honest run measured, or a stated equality held). Each is a directory
here with a `benchmark.py` binding `BENCHMARK` (`bench.py`'s `Benchmark`); serving reads its requests through
`workload.py`, an input dataset of `library/datasets` under a timing rule. One that cannot run on the machine refuses
by name with what it needs, and writes no record.

| benchmark | measures | relative to | needs |
| --- | --- | --- | --- |
| `serving` | an arm's throughput and p90 latency; arms `stock`, `recording`, `commitments`, `pouw`, `memory`, `attester`, `all` | stock vLLM on the same requests, interleaved, with a stock-against-stock control | the configuration's cards and the pinned vLLM |
| `pouw` | the share of GPU time that stays useful work | the fastest stock kernel, paired, with a stock-against-twin control | an sm_90 card, Nsight Systems, the scheme's cubin |
| `proving` | prover GPU-seconds per served GPU-second | serving's recording arm on the same epoch | GPUs and Flock's CUDA prover |
| `verifier` | seconds per description byte, and growth with the unrolled circuit | the check at the sweep's smallest point | Lean's built policy verifier |
| `quality` | perplexity with Verity's matmul path | the same checkpoint with its linears as shipped | an H100 or H200 and Pearl-C's cubin |
| `memory` | throughput while PoUB's prover passes over the store | the same engines before the audit | an NVIDIA GPU, nvcc, Lean, vLLM |
| `profile` | the worst block's unregistered input bits, description bytes per token | none: read off an honest epoch's Program | a CPU |

## Run one

~~~sh
verity bench                                            # every benchmark: its question, numbers, baseline and guard
verity bench NAME --configuration C [--PARAMETER V ...] [--out DIR]
~~~

The record is `DIR/result.json` (`Result`): each number's mean and 95% interval over its repetitions, the guard, the
commit, the machine, the GPU binaries' digests and the input dataset's identity. Exit 0: the guard held; 1: it failed
and no number is written; 2: refused. On a node, serving's phases run as `serving/session.sh` (its README).

## Add one

A directory `NAME/` with `benchmark.py` binding `BENCHMARK`: a question, one or two `Number`s, the baseline, the guard,
default parameters and `measure(configuration, parameters, out) -> Measured`, which raises `Refused` naming what is
missing. The seam that needs hardware is one function its tests fake; tests are `tests/benchmarks/NAME/`, a suite of
its own, at the smallest size; `bench.py`'s and `workload.py`'s are `tests/benchmarks/bench/`.

## The rest of this directory

Code another part of the tree runs or reads, which writes through `harness/`'s kit or is named by a Lean file:
`harness/` (`verity_bench`: the kit and result writer, `env.sh`, the serving profiles of `production.toml`),
`numerical/` (`verity_numerical`: Flock's bench contract, generator and instances; `VStar/Menu/Pinned.lean` names
its menu), `pouw/` (beside the benchmark, PoUW's older harness and the controls Flock's agreement runs),
`kernels/` (`machine.py`, the kit's machine record for a shell, and the ship frame the PoUW and PoUS builds source),
`one_stage/` (`composite.py`, which `RemoteV1Main.lean` names, the case files and the proof server's rate),
`served_units/` (the stager the proof server's rate and `verifier_cost/` run), `proof_throughput/` (the GEMM
hillclimb Flock's pods run, on `verity_numerical`'s contract), `verifier_cost/` (the Lean timing mains Flock and SPOT
name), `landing/` and `communication/` (ci's metrics, written through the kit), and `recording_overhead/session.sh`
(the old path of serving's session, which execs it).
