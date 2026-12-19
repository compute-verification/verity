# Rebuilding the circuit library: the brief every family session follows

Nobody is watching your session: do not ask questions or wait for approval; decide, proceed, push, report.
Read AGENTS.md first (comments: default none; where writing goes; tests; "Circuits").

## What and why
`library/circuits/op_circuits/registry/` holds 977 hand-written circuit Definitions (1,433 registered), one per way a
GPU computes an operation, per version, per re-cut, per hand Boolean lowering. The target: about 30 operation files,
ONE Definition per operation whose statics name the hardware's choices and never a model. Old ids are not kept and old
records need not decode. `families/<area>.<op>.json` lists your family's old Definitions: id, module:line,
statics, whether a factory generated it, its word Definition if Boolean, whether the served GLM-5.3 path reaches it,
and a rule-based disposition (variant / level / duplicate / lowering / generated / scalar): a guide, a few percent
are misfiled, so read the code.

Rule for one operation or two: one when a model asks for them by one name and their ports agree in role up to widths
and optional ports; two when a port's role differs. Not parameters: a Boolean lowering (derived), a re-cut into finer
Calls, a model's name or layout. A constant another version takes as an input is an input port.

## The worked examples
You are on a branch that holds the rebuilt serving families: `library/circuits/operations/` (19 families: read
`activation/gated.py`, `linear/matmul.py`, `norm/rmsnorm.py` and `reference.py` with their references, sidecars, pins
and tests) and `tests/library/circuits/lowering_compare.py` (`sigma:X` / `sigma(X)` compare against the lift of a word
Definition). Where a new Definition of `operations/` already computes a piece you need (a matmul, a norm, a scalar
routine in `operations/math`), call it; do not copy it and do not import the old one.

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
`briefs/vocabulary.md` is the library's settled vocabulary: read it whole and reuse its spellings before inventing one.
1. Definition: the operation in plain words, PascalCase, `_v1`: `GatedActivation_v1`, `RmsNorm_v1`, `Matmul_v1`. No
   vendor, kernel, model, card or agent-era tag in a name, including docstrings and constants.
2. An inner Call: the operation's name plus its role: Element, Group, Row, Tile. A format suffix is spelled E4m3, F32, Bf16.
3. Statics are lowercase full words (`width`, `depth`, `group_size`, `activation`, `routine`, `format`, `reduction`). No
   single letters except where the math is the name (`k` in top-k).
4. Static values are lowercase snake_case nouns; None for absent.
5. `routine` names the code that computes the operation (a library or kernel family, plus the math choice when one
   library has two); never a model, a GPU or a card.
6. Ports are role words: `x`, `weight`, `scale`, `bias`, `out`; a port a static adds is `<port>_<role>`.
7. Files: `operations/<area>/<operation>.py`, `<operation>_reference.py`, tests `test_<operation>.py`.
List every static and value you introduce in your report.

## Limits
- Do not edit or delete anything under `library/circuits/op_circuits/`, `adapters/`, `verity/`, `security/`, locks,
  Lean. Nothing switches over yet. If your file needs a Definition another family owns (a scalar routine, a
  quantiser), import it from `op_circuits` for now and list it: the assembly resolves those.
- Touch only your own file under `library/circuits/operations/training/`, your tests, and (minimally) the package's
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
