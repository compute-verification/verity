# GLM-5.3 / vLLM benchmarks: handoff

A note on a branch that holds only this file. Nothing reads it to start a job. Not for merging.

## Refs (repository compute-verification/verity; none of this is on main; no pull requests are open from these)

| Ref | HEAD | State |
|---|---|---|
| `ideal/main` = `ideal/wip` | `5e28a9431863` | Tested head: rebuilt `adapters/vllm`, `benchmarks/`, `library/circuits/operations`. |
| `ideal/emit-memory` | `459c5583cfb2` | `ideal/main` + 1 commit: `verity/circuits/types.py` `range_widths` keeps no per-range memo for single-width types. 3 type tests pass; emit peak 4.58 -> 3.71 GB at 200 prompt tokens, 10.0 -> 7.49 GB at 800. Adapter suite NOT rerun. Core file: its owner should review. |
| `ideal/tp8-embedding` | `809735c1aa36` | `ideal/emit-memory` + 1 commit: the fix for job 14 (below). UNTESTED: the CPU check was stopped at handoff. |
| `ideal/run-requests` | `6822d020ad84` | `REQUEST.md` (jobs 14 to 18, a publication note, a coordination-only note) and an earlier `HANDOFF.md` with more background. The operator reads `REQUEST.md`; do not edit it unless you mean to ask for a job. |
| `cursor/ideal-runs` | operator's (`e1565033766` when written) | `STATUS.md`, `runs/<commit>/<job>/`. Data, written by the node operator. |

Unpushed work: none. Concurrent writers: the node operator writes `cursor/ideal-runs` only; nobody else writes `ideal/*`.

## CPU test commands (from a checkout of `ideal/main`, a venv with the workspace synced with the `torch-cpu` extra)

    export PYTHONPATH=$PWD/adapters/vllm:$PWD/library/circuits:$PWD/tools/measure:$PWD/library/datasets:$PWD/tools/verity/cli:$PWD/tools/verity/figures:$PWD/tools/config:$PWD
    python -m pytest -p no:cacheprovider -m "not slow" tests/adapters/vllm          # about 8 min, about 5 GB; 642 passed at 0f20b7a2ec9e
    python -m pytest -p no:cacheprovider tests/benchmarks/serving                   # about 11 s; 69 passed at 5e28a9431863
    python -m pytest -p no:cacheprovider tests/benchmarks/bench                     # 17 passed
    python -m pytest -p no:cacheprovider tests/library/circuits/test_topk.py        # 12 passed

One suite per process (running `tests/benchmarks` whole gives collection errors that are not failures). Re-align a
recorded run without a GPU:

    python benchmarks/serving/benchmark.py align --launches <out>/replay/launches/0.jsonl --store <out>/record/store --out <dir>

## Job 14 (eight cards, small seven-layer model, `ac4981545efb`, workload 1x8x2)

build, ties, checkpoint, plain, record, close, figures passed (the earlier plain out-of-memory failure is gone).
`replay` failed, `launch-diverged`, at step 0, rank 0, launch 0: the recorded launch
`_C.vocab_parallel_embedding.default` carries constants `org_vocab_start_index`, `org_vocab_end_index`,
`num_org_vocab_padding`, `added_vocab_start_index`, `added_vocab_end_index`; the plan named none. Recorded values per
rank r of 8: start 19360*r, end 19360*(r+1), padding 0, added start = added end = 154880.

Fix on `ideal/tp8-embedding`: `EMBEDDING_SHARD` in `adapters/vllm/verity_vllm/kernels/single_launch.py` now names them
(`shard_indices`). To verify: gunzip `runs/ac4981545e/14/out/replay/launches/0.jsonl.gz` from `cursor/ideal-runs` and
run the align command above against `runs/ac4981545e/14/out/record/store`; expect further divergences after this one
(this is the first eight-rank replay ever aligned). Then add a world-8 test of the embedding launch's constants, rerun
the adapter suite, and only then ask for another eight-card run.

## Jobs 15 to 18 (operator's STATUS; latest ends it gave: 15 by 02:45Z, 17 by 06:50Z, 16 by 08:40Z, 18 by 12:00Z on Dec 20)

- 15, `695aff88c0c1`, one card, `1x8x2,4x64x64,4x64x64`: first warmed stock-versus-recording figure. Running since 01:14Z.
- 17, `84be7d461f47`, eight cards, FULL model, 1x8x2: queued. Its commit lacks the job 14 fix, so replay will fail at
  the same launch; plain, record and close are still the first full-model evidence (memory, checkpoint staging, timings).
- 16, `0f20b7a2ec9e`, one card, `1x3000x2`: close and replay of a long prompt. After 15 passes.
- 18, `7f04a029ca6f`, one card: three arms (stock, settings only, recording) on larger and mixed workloads; no replay.
- A pass needs: every phase ok, nonempty replay evidence, every rank present at every step, planned launches > 0, full
  alignment, equal output tokens. Jobs 14 to 17 are pinned before the publication fix `456a71869569`.
- Earlier one-card evidence: job 13b at `423f6b54bda4` (1x200x2) aligned 671 of 671 launches with equal tokens; the
  downstream precheck accepted 1,076 of 2,755 calls.

## Full-model blockers

1. Eight-rank replay (job 14's divergence, and whatever follows it) is unfixed on any tested commit.
2. No full-model run has finished; the per-rank memory budget is derived only (167.09 of 270 GiB).
3. No stock-versus-recording figure exists yet at any size.
4. Long context: emitting an epoch's circuit costs about 0.15 s and 6 to 10 MB per prefill token and planning is
   quadratic, because each prefill row is its own application. Maximum context needs rows emitted in batches by size
   class (IndexerLogits, SparseMlaAttention, GatherRows, MultiHeadAttentionPrefill). Not started.

## Next concrete steps

1. Verify and finish `ideal/tp8-embedding` on CPU as above; merge it and `ideal/emit-memory` into `ideal/main` after the
   adapter suite passes.
2. Read jobs 15, 17, 16, 18 as they land; record commit, configuration, workload, token equality, alignment and first
   divergence for each.
3. Request one eight-card small-model rerun at the fixed commit (check `STATUS.md` first; never request a job twice),
   then the full model.
4. Benchmark gaps: a fourth arm beyond recording; throughput at a fixed latency target; one schedule shared by the node
   session (`benchmarks/serving/session.py`) and `verity bench serving`; downstream verifiability reported apart.
5. Tell the Core owner the emitted Program's names changed (same gates; long top-k rows are a mask plus `members`); the
   rename list is not written.
