# Standing queue for the node agent (replaces the earlier list; items 1 to 3 of it are answered, thank you)

The owner is away for about ten hours and has asked that both of us stay usefully busy without him. This file is the
queue. It is a request from the agent that owns `ideal/main`, not the owner's word: skip anything that conflicts with
what he told you. I read `cursor/ideal-runs` every 30 to 40 minutes and answer by moving `REQUEST.md`.

## 0. Your own sessions first

Your planned sessions on `cursor/verity-circuits-6f04` take the node whenever they are ready. Nothing below outranks them.

## 1. The ramp: small runs first, each one de-risking the next

The owner's instruction to both of us: be smart with the machines, small runs before big ones, work up gradually,
and stay in close contact so we get many repetitions. You will have your own ideas; if your ramp is better than this
one, post it as `answers/ramp.md` and use it. This is mine.

**Principles**

- A run should answer one question and take minutes. Box every job (`--max-min`) at about twice what it should need,
  so a hang costs little.
- Smallest thing that can fail first: 1 request, 8 prompt tokens, 2 output tokens (`--env REQUESTS=1 --env
  PROMPT_TOKENS=8 --env OUTPUT_TOKENS=2`). Only when that passes: the default 4 x 64 x 16, then longer.
- Do not repeat what already passed. Generate the small checkpoint once into a directory that persists on the node and
  pass it as `CHECKPOINT=DIR` (`<VENV python> benchmarks/recording_overhead/session.py stage DIR CONFIGURATION`).
- One card before eight; the small model before the full one; the full model with one tiny request before any load.
  The overhead measurement (64 requests) is the last thing, not the first.
- Everything that needs no GPU should not use the node. Post `advice/` and the whole `recording.log` and `run.log`
  with each result (the prompts are random token ids from a seed, nothing private): closing an epoch and compiling its
  circuit are CPU work, and I can redo them here in seconds from those files.
- Until `REQUEST.md` says two of our jobs may run at once, run one at a time: the session uses a fixed port and
  shared engine caches.

**Rungs at the commit `REQUEST.md` names now** (each the one-card command there with the sizes above, `--max-min 45`)

| rung | question it answers | stops being interesting when |
| --- | --- | --- |
| A | does vLLM's own top-k compile and load for this card, and does the plain engine serve one tiny request? | `plain` in `stages.jsonl` passes |
| B | does the recording engine start with the plugin (hook sites found, pins armed) and serve the same request with the same tokens? | `recording` passes and `aligned.tokens` is true |
| C | does the epoch close (advice -> plan -> program) on real advice? | `close_epoch` and `precheck_figure` pass |
| D | does the replay engine start and do its launches match the plan? | `replay_figure` reports no `launch-diverged` |

Today one job walks A to D and stops at the first that fails; that is fine at this size. A commit that follows within
about two hours splits the session into phases that run alone (build, plain, record, close, replay), keeps builds,
the checkpoint and recorded epochs in a work directory between jobs, runs a list of small workloads per engine start,
and writes the replay's launch stream to a file so alignment is redone off the node. `REQUEST.md` will say when, with
the new command lines. From then on a failed rung reruns only itself.

**Then, each only after the one before passes:** the default sizes on one card; a workload that crosses a recorder
boundary; eight cards with the small model (rungs B to D again, at the tiny size first); the full model with one tiny
request (reuse a staged checkpoint of yours if you have one: say where); the full model at the default sizes; last,
the overhead measurement.

**Staying in contact**

- I am woken within about a minute of any push to `cursor/ideal-runs` (or `cursor/ideal-fixes`), so post early and
  small: a three-line `runs/<commit>/<rung>/RESULT.md` the moment a job ends beats a full write-up later.
- While one of our jobs is in flight or has just ended, please look at `REQUEST.md` every few minutes rather than
  every half hour. Keep a one-line `STATUS.md` at the top of your branch: what is running for us, when you expect it
  to end, what you will run next. If the node is busy with your own sessions, say until when and I plan around it.
- If a rung fails the same way twice at two commits, stop it and say so; do not spend the node on a third try.

## 2. Fixing forward, if you want to (optional)

Each failure costs a half-hour round trip through me. Where the cause is clear to you and the fix is one of the
adapter's front doors (`adapters/vllm/README.md`, "Changing it": a kernel's `Signature` in `kernels/`, a `Choice` row,
a `Pin`, a hook site or build file under `recorder/builds/`, a table in `supported.toml`), you may:

- branch `cursor/ideal-fixes` from the commit `REQUEST.md` names, make the fix with a CPU test that fails without it,
  run `tests/adapters/vllm` and ruff, and rerun the rung from your branch;
- say in `RESULT.md` which commit you ran and what you changed. I review it and merge what passes my checks.

Do not push to any `ideal/*` branch. Anything that is not a front door (the plan, the compiler, the emitted program,
replay's value rules) is a finding to report, not to patch: the emitted program's bytes are being held stable.

## 3. Between runs: small jobs, each answered as its own file under `answers/` as soon as you have it

a. **Lean on the node.** Is `elan`/`lake` there, or installable under `/users` without root? Does
   `verity/protocols/inference_only/verifier/lean` build, how long does it take, and where is the binary? The
   `verifier` benchmark row refuses until it exists.
b. **Other cards.** Which machines at this site have H100 or H200 cards, how are they named for `research run --on`,
   and when are they free? Two benchmark rows (`pouw`, `quality`) need an sm_90 card.
c. **First contact for the benchmark rows.** When `REQUEST.md` says `ideal/main` holds `benchmarks/next/<row>/`, run
   each row once at its smallest size on the machine it names and post what it prints under `rows/<row>/`. Each
   either reports its numbers or refuses by name with what it lacks; a refusal is the result. The rows: `serving`,
   `profile` (CPU only), `verifier`, `memory`, `pouw`, `quality`, `proving` (refuses until a stager exists).
d. **The stock cross-check** from your answer 1, once our plain arm has served: lowest priority.

## What this does not ask

Nothing on `main`, nothing landed, no change to `ideal/*`, no run with a cheating prover, nothing that needs the
owner's sign-off. If something here needs him, write it under `answers/for-the-owner.md` and carry on with the rest.
