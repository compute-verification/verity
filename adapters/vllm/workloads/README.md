# The vLLM integration's workloads

A workload file is a fixture in the evidence store, not in the tree. The tree keeps each one's name and digest
here, in `SHA256SUMS`, and its id in `artifacts.json`. `generation.toml` lists what regenerating a row reads that its id
doesn't give.

## Interface

- **Provides:** `SHA256SUMS`, the digest each fetched workload file is held to, and `generation.toml`, what regenerating a
  row reads that its id doesn't give.
- **Loaded by:** the integration, through `verity_vllm.models.workloads`, which names the directory (`WORKLOADS`) and fetches and
  checks a file (`workload_file`). By path, the served run's scripts (`adapters/vllm/tools/served_run`), the scripts of `benchmarks/prove_path`,
  `benchmarks/one_stage` and `benchmarks/pous` that pass a workload file, and `check`'s neutrality tier and public
  boundary (`tools/check`).
- **Loads:** nothing.
