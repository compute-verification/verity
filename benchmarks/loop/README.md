# Loop

What one request to the Lean process that hosts a party costs as its run grows, and the memory specs' runs on real
clocks with the prover and the verifier each in a process of its own over TCP. It measures the runtime's loop
(`verity/runtime/loop.py`, over `Core.Hosted`); it is no served run and reports no overhead.

The guarantee: none of its own; each run's is its spec's (`PousVerifier.RunSpec`, `MemoryAttester.WipeSpec`,
`Poub.P2RunSpec`).

Not yet: PoUS runs at the small point's 128-byte blocks, since the registered point's setup takes over a minute on a CPU.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the benchmark | `move`, the three runs, the guard, one JSON object | `run.py` |
| the runs | each memory spec's run: its sizes, configuration, signers, store and each party's machine | `tests/benchmarks/loop/loop_runs.py` |
| the long toy | an order of `n` rounds, the prover and the verifier in turn | `tests/verity/runtime/lean/Examples/Spec.lean`'s `long` |
| its runs | runs of the long toy one after another, then the last round | `forEach(example/long)`, `hostedForEach hostedLong` there |
| the model | the honest run the guard holds each party's messages to | `verity/runtime/lean/Runtime/Host.lean`'s `Hosted.honest` |

## What varies

| measure | what it asks | size |
| --- | --- | --- |
| `move` | the median of 50 `next` requests, and of 50 `hold`, with `n` entries passed | n = 100, 1,000, 10,000 |
| `inside` | the same, the `n` entries in one run inside (`one`), or in ten runs inside one after another (`ten`) | n = 100, 1,000, 10,000 |
| `pous` | ten runs: accepted, and the median, slowest tenth and slowest of each answer's `receipt_ns - send_ns` | onsite_full's 320 challenges, 8 warm-ups, `period.LIMIT_NS` |
| `wipe` | accepted or the refusal's name, the wall time, the fill's bytes a second | 2,152 reads of 20 ms, 2^20 labels |
| `wipe-devices` | the same, the prover's device `wipe_device` over host memory (`wipe_store.HostMemory`) | 2,152 reads of 20 ms, 2^24 labels (1 GiB) in messages of the spec's largest chunk |
| `p2` | accepted or the refusal's name, the wall time | `p2_parties.SESSION` |
| `p2-devices` | the same, P2's run on the devices a deployment binds (`p2_device` over the adapter's store, `loop_device`'s pinned key) | `p2_parties.SESSION`, a store of 4 blocks |

The targets: `move` at 10,000 no more than twice `move` at 100, and `inside` the same; `pous` 10 of 10 accepted with
the slowest answer under half the limit. Fixed for every measure: the memory attester in this process, the prover and
the verifier each in its own, the test signer (but `p2-devices`'s, at S1's deployed parameters).

## Interfaces

- From the workload: nothing; each run's store and statement are the memory tests'.
- From the configuration: nothing, none is read; each run's parameters and capabilities are `run.py`'s, on the live or
  simulated transport.
- It gives: one JSON object, `move`, `inside`, `pous`, `wipe`, `wipe-devices`, `p2` and `p2-devices`; under `--guard`, exit 0 where each run is
  accepted and each party sent the model's messages.

## Try it

~~~sh
verity bench loop --only move,inside
verity bench loop --guard
~~~

One JSON object, a key for each measure asked.
