# recording_overhead

What recording costs: one supported configuration served twice on the same requests and seed, once plain and once with
the vLLM adapter's recorder on.

~~~sh
verity bench recording_overhead --configuration glm53-fp8-b300-tp8-mtp5 --checkpoint DIR --out OUT
~~~

It writes `OUT/result.json`: each arm's throughput and latencies, their ratio, and how long the recorded epoch took to
close and to materialize the blocks asked for (`--blocks`). It needs vLLM on the configuration's cards with this
tree's `verity-vllm` installed.

## Try it

~~~sh
uv run pytest tests/benchmarks/recording_overhead
~~~

The arithmetic and the arguments, with no GPU.

## Status

- Not yet: the launch path has never run.
