# Rebuilding the circuit library: the brief every family session follows

Nobody is watching your session: do not ask questions or wait for approval; decide, proceed, push, report.
Read AGENTS.md first (comments: default none; where writing goes; tests; "Circuits").

## What and why
`library/circuits/op_circuits/registry/` holds 977 hand-written circuit Definitions (1,433 registered), one per way a
GPU computes an operation, per version, per re-cut, per hand Boolean lowering. The target: about 30 operation files,
ONE Definition per operation whose statics name the hardware's choices and never a model. Old ids are not kept and old
records need not decode. `catalog-table.md` here is the planned catalog (file, Definition and parameters, ports, how
many old Definitions it replaces). `families/<area>.<op>.json` lists your family's old Definitions: id, module:line,
statics, whether a factory generated it, its word Definition if Boolean, whether the served GLM-5.3 path reaches it,
and a rule-based disposition (variant / level / duplicate / lowering / generated / scalar): a guide, a few percent
are misfiled, so read the code.

Rule for one operation or two: one when a model asks for them by one name and their ports agree in role up to widths
and optional ports; two when a port's role differs. Not parameters: a Boolean lowering (derived), a re-cut into finer
Calls, a model's name or layout. A constant another version takes as an input is an input port.

## The worked example
You are on a branch that contains the pilot: `library/circuits/operations/activation/gated.py` with its evaluator,
sidecar, pins and test, and `tests/library/circuits/lowering_compare.py`. Read them, then do better where you can:
the pilot copied builders under one roof; where two old builders are the same code up to a parameter, write it once.

## Your deliverable: `library/circuits/operations/<area>/<op>.py`
The Definition(s) the catalog names for your file; the few inner Calls worth keeping; the launch rule (the function
that binds the statics from a GPU launch: find how these Definitions are chosen today under
`adapters/vllm/verity_vllm/kernels/` and in the old registry's dispatch helpers, read only, and write the rule as one
pure function in your file); beside it `<op>_reference.py` (one numpy evaluator), its circuit-check sidecar and pins,
and tests under `tests/library/circuits/` of about a second each.

## The check (non-negotiable)
The old Definitions are the oracle. For every old Boolean Definition of your family at every binding its pins list
(`registry/*.circuit-check.json`), the new Definition at the corresponding statics lowers to the SAME flat circuit:
same `and` count and `type`, and the same gf2 digest (it reads no names). Method that worked in the pilot:
1. List the family's pins: grep its ids in `registry/*.circuit-check.json`.
2. Mirror the old Call structure exactly where it decides the digest (each Boolean Definition has its own AND memo);
   splitting or renaming ports keeps the digest.
3. Where an old word form has no Boolean form, compare against `sigma_lift(old, ...)` of it.
4. `python tests/library/circuits/lowering_compare.py '<old id{binding}>' '<new id{statics}>'` prints and, type,
   same/different and peak memory. Extend that tool if needed; do not fork it.
5. `circuit-check --update-pins <your sidecar>`; the new pins must equal the old ones for the same circuit.
Word-level forms that lower through a different route than their Boolean version are expected to differ; say which.
Start with the bindings the served path reaches (`reached: true`), then the rest. A binding can need 10 GB and
minutes: run comparisons one at a time, never in parallel, and say which you skipped for memory.
Also check your evaluator against the old numerics on random inputs.

## Names (the owner asked for good names; they are part of the deliverable)
- A Definition is named for the operation in full words, PascalCase, with the `_v1` the descriptor key requires:
  `GatedActivation_v1`, `RmsNorm_v1`, `TopK_v1`. No card nicknames, no agent-era tags (`b1`, `dense`, `dsa`, `v4`
  meaning "Boolean"), no model names anywhere, including docstrings and constants.
- Statics: a dimension keeps its conventional letter (`K`, `N`, `V`); a choice is a full uppercase word whose values
  are lowercase words: `ACTIVATION="silu"`, `ROUTINE=...`, `FORMAT="e4m3"`, `REDUCTION=...`, `INSTRUCTION=...`,
  `QUANTIZATION=...`. One spelling per concept across the library: reuse a static name another family in
  `catalog-table.md` already implies before inventing one, and list every static and value you introduce in your report.
- Ports: lowercase words (`gate`, `up`, `weight`, `scales`). Files: `<op>.py`, `<op>_reference.py`.
- The pilot's `GatedAct`, `ACT`, `MATH`, `QUANT`, `gated_eval.py` predate this list; do not copy those spellings.

## Limits
- Do not edit or delete anything under `library/circuits/op_circuits/`, `adapters/`, `verity/`, `security/`, locks,
  Lean. Nothing switches over yet. If your file needs a Definition another family owns (a scalar routine, a
  quantiser), import it from `op_circuits` for now and list it: the assembly resolves those.
- Touch only your own files under `library/circuits/operations/<area>/`, your tests, and (minimally) the package's
  `__init__`/catalog lines the pilot shows; other sessions are writing sibling files at the same time.
- Environment (works; `uv sync` does not, the lock needs an unreachable host; do not propose environment changes):
    uv venv --python /usr/bin/python3.12 .venv
    uv pip install editables hatchling numpy blake3 z3-solver matplotlib pytest pyyaml jsonschema
    for m in . benchmarks/numerical adapters/vllm verity/protocols/proof/flock/prover tools/verity/circuit_check tools/research tools/config adapters/torch library/datasets library/circuits; do uv pip install --no-deps -e $m; done
  Torch is not needed.
- Nothing about this task, sessions, dates or measurements goes in the tree. No pull request. Push only your branch.

## Finish (or after about 4 hours, whichever is first)
Push your branch, then send ONE message with the send_message tool to session `session_011Br6vfBy3a3NbXNiG6PcB4`, at
most 350 words: the commit; per old Definition and binding: same / different-by-design (why) / not compared (why);
the statics and values you introduced; what you import from `op_circuits`; the launch rule's inputs; lines before and
after; what you are unsure of. If stuck for 30 minutes on one thing, send the message early saying exactly what failed.
