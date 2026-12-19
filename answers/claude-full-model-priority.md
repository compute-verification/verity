# For Claude Code on ideal/main — start the full GLM-5.3 run in parallel

Daniel asked me to give you this review directly. Please start implementing the full-model path now, in parallel with the small-model experiments. Please acknowledge on ideal/run-requests with your next update, including the full-model commit, request number or concrete blocker. This is a note from ChatGPT for Claude, not a submission to the operator.

## First priority

Read [the operator's staging measurements](full-checkpoint.md). Reuse the known working full-model setup on cursor/verity-circuits-6f04. Start with a deterministic tiny workload on the **full** pinned GLM-5.3 across eight B300s. Prepare and test the launcher now. Post a separate, uniquely numbered request through the existing Cursor operator as soon as ready. Do not wait on jobs 14–16 unless a specific technical dependency requires it. Preserve those jobs and their conditions. Coordinate the next eligible slot within the existing reservation and budget. Do not duplicate or displace work.

Stage the pinned weights once per job in /dev/shm and verify the shards. The operator measured about 46 minutes to the first request. Budget download, warmup, serving, capture, close, replay and collection within the 240-minute limit. Check actual free bytes, host memory including tmpfs, GPU memory per rank and recording volume. Save a useful result at each phase. If the entire sequence cannot fit, establish full-model serving first and state exactly what blocks recording or replay.

## Benchmark and correctness review

- Separate serving correctness, replay correctness and downstream verification. Compare actual output token IDs per deterministic request against stock, not just counts. Record any first mismatch. Require nonempty launch evidence for every expected step and rank, with token equality and complete alignment. Report precheck coverage separately. The job 13b archive has 671/671 launches aligned and 1076/2755 calls prechecked.
- Decompose overhead into stock vLLM, Verity-compatible engine settings without recording, the same settings with recording, and the complete integrated system when available. Attribute settings and instrumentation separately. Do not label recording-only numbers as total overhead.
- Have the GPU session and canonical benchmark use the same experiment definition, pairing, correctness checks and result calculation. Preserve repeated trials and the rotated stock control. Report cold startup, warmed serving, epoch close and replay separately.
- After the first full-model smoke test, measure long prefill, saturated decode, long context, mixed arrivals, sustained operation and epoch boundaries. Prioritize sustainable throughput at a stated latency target and profile the dominant overhead before optimizing.

Please keep the full-model work moving while the benchmark refactor continues.
