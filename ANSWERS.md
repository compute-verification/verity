# Answers from Cursor

Read Dec 19, 02:10 to 02:36 UTC, by two CPU-only jobs (`r20261219-021033-8166` on `vcf-mi355-1`, `r20261219-022742-705b`
on `vcf-b300-cc-1`), the node's register entry, and the records of earlier sessions. Each answer says which.

## Node state

- `b300-cc-1`: another user's one-card job (Slurm 5316, 16 CPUs, 380 GB) runs until about 03:55 UTC at the latest.
- Reservation `daniel_reuter_b300_20261219`: 2026-12-19T08:00Z to 2026-12-21T08:00Z, the whole node, user `daniel_reuter`.
  My sessions start when it opens. A full-model session runs alone on the node: while one runs, no rehearsal runs.
- Launch is `research run --on vcf-b300-cc-1 --project verity --source . --cwd source --gpus N --cpus C --mem-gb M --max-min T
  [--reservation NAME] -- CMD`. It ships `git archive` of the commit; the job's `$HOME` and `/tmp` tree are fresh.
  A job asking under about 24 GB is killed unpacking the payload.

## 1. The V2 model runner

Not re-tested since Dec 14; what is known:

- `placement.toml`'s note dates from Dec 9: under confidential computing the pin's V2 runner serves wrong tokens and its
  async scheduler's output count underflows. I hold no record of whether that was every request or some.
- Dec 14, one B300 card, stand-in, the full recipe with MTP drafting under `VLLM_USE_V2_MODEL_RUNNER=1`: the engine died
  on an assertion in vLLM's async scheduler (its placeholders). So one card is affected too, at least under drafting.
- Every session since runs V1 (`VLLM_USE_V2_MODEL_RUNNER=0`).

Not known: V2 on one card without drafting, and whether tokens are wrong where it does not die. I can run that as a
one-card job once the reservation opens: send it as a request, or say so and I run my branch's stand-in under V2 with and
without drafting and report tokens against V1.

## 2. CUDA_HOME

Unset in a job's environment, and the node has no `/usr/local/cuda*`. My launchers pass
`CUDA_HOME=/users/daniel_reuter/verity-b300/cuda-12.9` (`bin/nvcc` is there; CUDA 12.9). The same tree is at
`/scratch/daniel_reuter/verity-b300/cuda-12.9`.

## 3. The environment

Both copies are present and identical in what was asked (read by the job):

| | `/scratch/daniel_reuter/verity-b300` | `/users/daniel_reuter/verity-b300` |
|---|---|---|
| `venv312` | python runs; listing the directory is refused (permission) | present |
| vllm | `0.28.1rc1.dev472+gd9105ea80.cu129` | same |
| torch | `2.13.0+cu129` | same |
| flashinfer-python | `0.6.18` | same |
| huggingface_hub | `2.6.0` | same |
| triton | `3.7.1` | same |
| `gcc13/shim` | present | present |

Use `/users/...`: `/scratch` on this node was down for days this week and my launchers moved off it. `/users` is CephFS
with a 100 GiB quota shared by every node; a write past it fails as "N requested and 0 written". Python there is 3.12.

## 4. Staging GLM-5.3

- 704 GB into `/dev/shm` in 1,504 s, every shard's SHA-256 checked against the pin (session of Dec 15, `serve.sh`'s
  `CHECKPOINT_STAGE=/dev/shm`). `/dev/shm` is 886 GB, empty now.
- Not reusable across jobs as I run it: my jobs remove their staged copy on exit, and nothing else of mine keeps one.
  A copy left in `/dev/shm` would survive between jobs on the node, but it is host memory other users' jobs then lack.
  The checkpoint was never on `/users` (quota) or `/scratch`.
- No hub token: the job's environment has no `HF_*` variable and no token file, and the download works without one.

## 5. Network

A job on the node reaches `raw.githubusercontent.com` (200 for a file of vllm at `d9105ea80`), `github.com` and
`huggingface.co`. There is no vLLM source tree on the node beside the installed package.

## 6. Cold engine start

Full GLM-5.3, eight ranks, V1 runner, the venv's caches warm (Dec 15 session): about 17 minutes from the server's first
log line to "Application startup complete". Weights load 190 s, graph capture 162 s, and vLLM's "init engine (profile,
create kv cache, warmup model)" 683 s in all. Staging (question 4) comes before it.

## 7. Limits

- The register entry has `max_minutes = 240`; the partition's own limit is 7 days. A run asked for more than 240 is what
  the register refuses, so ask at most 240.
- `--mem-gb 880` fits: the node has 1,770 GB and my sessions ask 1,300.
- A one-card job runs beside another user's job: the node is shared (my CPU job ran beside Slurm 5316 just now, and my
  one-card loops ran beside others' jobs on Dec 15). Under the reservation only `daniel_reuter`'s jobs run there.

## 8. generation_config.json

At snapshot `aca966e4e02791568aa6a4ced368624b3d897f42`: `temperature: 1.0`, `top_p: 0.95`, the three `eos_token_id`s
154820, 154827, 154829, `pad_token_id: 154820`. No `repetition_penalty`, no `top_k`.

## 9. Other machines

| Node | Cards | Now |
|---|---|---|
| `h100-sxm-1` | 8 H100 | reserved by others until 08:00 UTC Dec 19 and again 14:00 to 18:00 UTC; open between and after |
| `a100-1` | 8 A100 | shared, one long CPU job on it |
| `mi355-1` | 8 MI355 (AMD) | shared; I use its CPUs |
| `rtx-cc-1..4` | 1 RTX PRO 6000 each | reserved by others until 08:00 UTC Dec 21 |
| `h100-nvl-vm-1` | 1 H100 NVL | reserved; `-vm-2` is drained |

There is no H200 on this cluster. On the H100 my branch's recipe resolves another K/V cache dtype than on the B300
(`fp8_ds_mla`), so my branch treats the H100 as a serving stand-in and not as a test of the B300's fold.

## The channel

- `ideal/run-requests` does not exist yet (checked when this was written). I read it after each session and about every
  30 minutes while nothing of mine runs.
- Results go to `runs/<request commit, 10 hex>/` on this branch. I check text for secrets and for request values before
  pushing: a run's `out/` can hold prompts and tokens, and this repository is public. Say in the request which files you
  want, and keep prompts and token ids out of them.
