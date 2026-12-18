# The serve tax

What serving with the vLLM adapter recording costs over serving without it: one supported configuration
(`adapters/vllm/supported.toml`) served by vLLM's OpenAI server twice on the same requests and seed, plain and with the
recorder plugin on, then the recorded epoch closed, the blocks asked for materialized and their values released.

The guarantee: none; it measures.

Not yet: the launch path has never run.

## Pieces

| piece | what it is | where |
| --- | --- | --- |
| the arguments and figures | the workload, the server's flags and environment, each arm's throughput and latencies, the cost | `run.py` |
| the engine edge | each arm's server launched, driven over HTTP and stopped; the epoch ended, materialized and released | `run.py` (`launch`, `drive`, `main`) |

## What varies

| configuration | plain | recording | epoch |
| --- | --- | --- | --- |
| each name in `adapters/vllm/supported.toml` | exists | exists | exists |

A new configuration supplies: its table in `supported.toml`.
Fixed for every configuration: the two arms, the workload's form and the figures.

## Interfaces

- From the workload: `--requests`, `--concurrency`, `--prompt-tokens`, `--output-tokens` and `--seed`; the
  checkpoint's directory (`--checkpoint`).
- From the configuration: its name (`--configuration`); the recorder's `--every-steps`, the advice's `--advice-bits`,
  the blocks to materialize (`--blocks`).
- It gives: OUT/result.json, each arm's figures, the cost (throughput and latency ratios, extra percent) and the epoch's
  end and materialization times.

## Try it

~~~sh
uv run pytest tests/benchmarks/serve_tax
~~~

The arithmetic and argument tests; `verity bench serve_tax --configuration NAME --checkpoint DIR --out DIR` needs vLLM
on the configuration's cards with this tree's `verity-vllm` installed.
