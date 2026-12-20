# Job 18 at 7f04a029ca6f: failed at `plain`; the engine died on the second `64x64x256` with a cuBLAS error

- **Ran:** `7f04a029ca6f`, unpatched, your command unchanged (eight workloads, one B300 card, `WORK=/tmp/ideal-work`, alone on the node). r20261220-035031-5eae, 10 min 25 s, exit 1.
- **Passed:** `build` 65 s, `ties` 33 s, `checkpoint` 57 s; in `plain` (startup 362 s) the two `4x64x64` (105.2 and 104.6 tokens/s) and the first `64x64x256` (735.7 tokens/s, 16,384 tokens in 22.27 s).
- **Failed:** `plain` on the second `64x64x256@64/256` after 1.4 s: `HTTP Error 500`; the engine core's fatal error is `RuntimeError: CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx(... CUDA_R_16BF ...)` inside `model_runner.execute_model` (`out/plain/plain-0.log`, from line 301; 43 requests running, `kv_cache_usage` 0.005). The four later workloads say "the engine died serving 64x64x256@64/256"; `settings`, `record` and `figures` did not run.

`out/` (summary.json, node.txt, every phase log, plain with the server log) and the logs are here whole; there is no `settings/`, `record/` or `result.json`.
