# The vLLM integration's manifests

Run definitions the integration reads by path. No code lives here.

## Interface

- **Provides:** the checkpoint pins (`checkpoints.json`, `checkpoints-int8.json`, `checkpoints-local.json`), the index of the workloads' records
  (`records.json`), the models each Definition module exists for (`definitions.json`), the int8 scales
  (`int8-k-scales.json`) and the capture maps (`capture-maps/`).
- **Loaded by:** the integration, through `verity_vllm.engine.profiles.engine_pin`, which names the directory
  (`MANIFESTS`) and the checkpoint pins, and `verity_vllm.config`, which names the records' index. By path, the benchmarks and setup scripts that read the checkpoint pins or a capture map:
  `verity/protocols/run/verifier/live_challenger`, `benchmarks/pous`, `benchmarks/replay_ladder`,
  `benchmarks/route_capture`, `benchmarks/one_stage` and `benchmarks/harness`.
- **Loads:** nothing.
