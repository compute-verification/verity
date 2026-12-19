# recording_overhead

The vLLM adapter on a supported configuration, by three figures:

~~~sh
verity bench recording_overhead --configuration glm53-fp8-b300-tp8-mtp5 --checkpoint DIR --out OUT
~~~

It prints the three and writes them, each with its parts, to `OUT/result.json`; each is 1 at its best.

| figure | is | its parts in `OUT/result.json` |
| --- | --- | --- |
| `recording_throughput_ratio` | tokens a second recording, over tokens a second plain, on the same requests and seed | `plain`, `recording`, `cost` |
| `aligned_launches_ratio` | launches the second engine made as planned, before each step and rank's first divergence, over launches planned | `aligned`: each (replay block, step, rank) with its first divergence and whether its tokens are the served ones |
| `prechecked_calls_ratio` | calls whose template the proof backend's precheck accepts, over calls | `prechecked`: the calls refused by each condition, and each refused template's message |

The replay and the precheck are measured from the plans alone (`verity_vllm.adapter.aligned`, `prechecked`), so they
run where the circuit is refused (`circuit_refused`); the blocks asked for (`--blocks`) are materialized only where it
is not. It needs vLLM on the
configuration's cards with this tree's `verity-vllm` installed.

## Try it

~~~sh
uv run pytest tests/benchmarks/recording_overhead tests/adapters/vllm/test_e2e.py
~~~

The figures' arithmetic, and the same measurement on the simulated vLLM, with no GPU.

## Status

- Not yet: the launch path has never run.
