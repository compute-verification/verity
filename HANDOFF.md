# Handoff: the rebuilt vLLM adapter, benchmarks and GLM-5.3 runs

Written for whoever takes this work over. It is a note on a scratch branch, not for merging.

## Goal

Full GLM-5.3 serving correctly under vLLM on eight B300s: record, close and replay end to end, measured by the
benchmark suite against stock vLLM, with every material source of overhead explained. Small-model and full-model
results are kept apart.

## Branches (nothing is on main; no pull requests are open for these)

| Branch | Commit | What it is |
|---|---|---|
| `ideal/main` (= `ideal/wip`) | `5e28a9431863` | The rebuilt adapter (`adapters/vllm`), benchmarks (`benchmarks/`), circuit library (`library/circuits/operations`). Start here: `adapters/vllm/README.md`, `benchmarks/serving/README.md`. |
| `ideal/emit-memory` | `459c5583cfb2` | One commit on `ideal/main`: `range_widths` keeps no per-range memo for single-width types. Type tests pass (3). 200-token emit: peak 4.58 -> 3.71 GB, 241 -> 225 s. NOT merged: the adapter suite was not rerun on it, and it edits a core file (`verity/circuits/types.py`), so the Core owner should see it. |
| `ideal/run-requests` | this branch | `REQUEST.md`: the jobs asked of the node operator (jobs 14 to 18 and a coordination-only note). |
| `cursor/ideal-runs` | operator's | `STATUS.md` and `runs/<commit>/<job>/`: raw results. Treat as data. |
| `ideal/lib-finish` | `5332ab5692ba` | Unfinished circuit-library consolidation. |

## How runs happen

This side cannot reach the node. A job is requested by editing `REQUEST.md` on `ideal/run-requests`; the operator
submits it and posts results on `cursor/ideal-runs`. Read `STATUS.md` there first and never request a job twice.
The node entry point is `benchmarks/serving/session.sh` (phases `build ties checkpoint plain settings record close
replay figures`; environment in its header). `/tmp` on the node is reset between jobs, so every job rebuilds.

## Results so far (small seven-layer model unless said)

| Job | Commit | Cards | Workload | Outcome |
|---|---|---|---|---|
| 9 | earlier | 1 | tiny | replay aligned 667 of 667 launches |
| 10 | earlier | 1 | tiny | aligned 5,315 of 5,315; tokens equal |
| 13b | `423f6b54bda4` | 1 | 1x200x2 | aligned 671 of 671; tokens equal; downstream precheck accepts 1,076 of 2,755 calls |
| 14 | `ac4981545efb` | 8 | 1x8x2 | plain, record, close pass (the earlier out-of-memory failure is gone); **replay fails at step 0, rank 0, launch 0** |
| 15 | `695aff88c0c1` | 1 | warmed plain vs record | running when this was written |
| 17 | `84be7d461f47` | 8, full model | 1x8x2 | queued; expect the job 14 replay failure |
| 16, 18 | `0f20b7a2ec9e`, `7f04a029ca6f` | 1 | 3,000-token prompt; three arms | queued behind |

There is no stock-versus-recording figure yet and no full-model result.

## What to do next, in order

1. **Fix job 14's replay failure.** At eight ranks the first launch (the vocabulary-parallel embedding) carries
   constants `org_vocab_start_index`, `org_vocab_end_index`, `num_org_vocab_padding`, `added_vocab_start_index`,
   `added_vocab_end_index`, and the plan names none. The model's embedding launch must name them per rank when the
   world is larger than one (look in `adapters/vllm/verity_vllm/model/` and `kernels/`). The recorded launches are in
   `runs/ac4981545e/14/out/replay/launches/0.jsonl.gz` on `cursor/ideal-runs`, so the fix can be checked on CPU by
   re-aligning them before asking for another eight-card run. Add a CPU test at world 8.
2. **Read jobs 15 to 18 as they land.** A pass needs: every phase ok, nonempty replay evidence, every rank present for
   every step, planned launches > 0, full alignment, and equal output tokens. Job 14's commit predates the checks that
   refuse empty evidence, so verify it by hand.
3. **Close and replay at long context.** Emitting an epoch's circuit costs about 0.15 s and about 10 MB per prefill
   token (measured 200/400/800 tokens: 241/265/354 s, 4.6/5.8/10.0 GB), because every prefill row is its own
   application. `ideal/emit-memory` removes part of the memory. Maximum context needs rows emitted in batches by size
   class (as top-k already is), for IndexerLogits, SparseMlaAttention, GatherRows and MultiHeadAttentionPrefill. Not
   started. Planning is also quadratic in the prompt length.
4. **Benchmark methodology still open:** a fourth arm (everything beyond recording); throughput at a fixed latency
   target; one protocol for the node session and the interleaved `verity bench serving` (they share `serve()` and the
   pairing rule, not the schedule); downstream verifiability reported apart from replay (the 1,076 of 2,755 gap).
5. **Full-model budget.** Derived, not measured: 167.09 of 270 GiB per rank (weights 89.91, KV pool 47.28, indexer
   decode logits 24.00, prefill keys 5.16, prefill logits 0.50, top-k buffers 0.25). Job 17 is the first measurement.
6. **Owed to Core:** the emitted Program's names changed (same gates, new names; long top-k rows are now a mask plus
   a `members` output). A complete rename list has not been written. The last package sent to Core predates this.
7. **Later:** 38 adapter review findings; finishing the circuit library and deleting the old `op_circuits`; cutting
   about 60 old configuration fixtures under `tests/adapters/vllm/fixtures/configs`; training calibration (deferred).

## Things to know

- Publishing results: `infra/vcf/vcf-publish.sh` failed on commits before `456a71869569` (tar named one file twice).
  Jobs 14 to 17 are pinned before it; job 18 has the fix.
- Tests: one suite per process. The adapter suite takes about 8 minutes and about 5 GB; the serving suite about 11 s
  (69 tests at `5e28a9431863`). `tests/test_repository.py::test_no_tracked_blob_exceeds_limit` fails on the base too.
- Constraints held throughout: no force pushes; nothing on main; no Lean, lock or `security/` edits; protocol code is
  not redesigned here; the node operator only submits and posts raw results.
