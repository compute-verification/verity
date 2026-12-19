# recording_overhead

The vLLM adapter on a supported configuration, by three figures:

~~~sh
verity bench recording_overhead --configuration glm53-fp8-b300-tp8-mtp5 --checkpoint DIR --out OUT
~~~

It prints the three and writes them, each with its parts, to `OUT/result.json`; each is 1 at its best.

The plain arm is stock vLLM: the configuration's build and checkpoint with the model's own arguments (tensor
parallel size, KV dtype, drafting) and vLLM's defaults for the rest, with none of the adapter's environment, engine
settings, pins or plugin. With `--stock-topk DIR` (`session.sh` gives it) its `cooperative_topk` is vLLM's own,
unmodified, compiled for the card (`build_ext.py --stock`, `dsa_topk`'s `stock-rebuilt`), because the pinned wheel
holds no image of it for a B300 (compute capability 10.3), on which stock vLLM's engine dies in its warm-up.

| figure | is | its parts in `OUT/result.json` |
| --- | --- | --- |
| `recording_throughput_ratio` | tokens a second recording, over tokens a second plain, on the same requests and seed | `plain`, `recording`, `cost` |
| `aligned_launches_ratio` | launches the second engine made as planned, before each step and rank's first divergence, over launches planned | `aligned`: each (replay block, step, rank) with its first divergence and whether its tokens are the served ones |
| `prechecked_calls_ratio` | calls whose template the proof backend's precheck accepts, over calls | `prechecked`: the calls refused by each condition, and each refused template's message |

The replay and the precheck are measured from the plans alone (`verity_vllm.adapter.aligned`, `prechecked`), so they
run where the circuit is refused (`circuit_refused`); the blocks asked for (`--blocks`) are materialized only where it
is not. Both engines serve the `--checkpoint` directory. It needs vLLM on the configuration's cards and the tree on
`PYTHONPATH` (`benchmarks/harness/env.sh`), not `verity-vllm` installed: `OUT/site` declares the adapter's plugin to
vLLM, and a recording arm whose engine core ran no recorder is refused.

On the configuration's node, `session.sh` runs every step of a session and stops at the first that fails: the
adapter's CPU suite, the canonical selectors and the plain arm's cooperative top-k built (from the installed vLLM's
sources where it has them), the selectors tie-checked, the checkpoint staged and checked (or `CHECKPOINT`'s), then
`run.py`. A generated checkpoint is written
there by `checkpoint.py`, of its base fetching only config.json and the tokenizer files. Its header lists its inputs;
`OUT/summary.json` holds each step's pass or refusal.

## Try it

~~~sh
uv run pytest tests/benchmarks/recording_overhead tests/adapters/vllm/test_e2e.py
~~~

The figures' arithmetic, and the same measurement on the simulated vLLM, with no GPU.

## Status

- Not yet: the launch path and `session.sh` have never run.
