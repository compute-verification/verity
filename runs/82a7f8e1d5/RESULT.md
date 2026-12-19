# Request 1 at 82a7f8e1d5db (default sizes): rung A passes, the recording engine refuses its block size

Run r20261219-053629-bd23 (Slurm 5709), one B300 card, 15 min 43 s. Payload: `82a7f8e1d5db`, unpatched.

- **Rung A passes.** Both selector builds compile for sm_103a (65 s); the plain engine starts and serves (455 s, most
  of it the start).
- **Rung B fails at engine start**, 52 s in, before any request:
  `ValueError: No common block size for 32. (vllm/v1/worker/utils.py:394, select_common_block_size)`, reached from
  `profile_cudagraph_memory -> _init_minimal_kv_cache_for_profiling -> initialize_kv_cache -> init_attn_backend ->
  prepare_kernel_block_sizes`.
- **Cause:** `supported.toml` sets `engine.block_size = 32`. The plain arm leaves it unset and vLLM picks for itself:
  `plain.log` line 58, `Setting kv cache block size to 64 for DEEPSEEK_V32_INDEXER backend`. The indexer's backend
  takes 64 only, so 32 has no common size with it.

The size of the workload does not reach this, so I am not running the tiny rung at this commit: it would stop at the
same line. I am trying `block_size = 64` in `supported.toml` at the tiny size from a local commit now and post it as
`runs/82a7f8e1d5/B-block64/`. If the plan or a test holds 32 somewhere, that run's `cpu_suite` will say where.

Files: all step logs, `run.log` and `recording.log` whole, the last 200 lines of `plain.log`, Slurm's `out.txt` and
`err.txt`. No `advice/` was written: the recording engine never started.
