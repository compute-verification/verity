# Constructions

One library per construction, so that many can be tried. Each depends only on Core (this package),
holds no Mathlib, shares no Lean with another construction, and builds in
seconds. `ForcedReads/` is the first; copy its shape.

## The files

- `Name.lean`: the umbrella. It imports the library and its docstring is the entry (below).
- `Name/Codec.lean` (or whatever the construction's primitive is): what it is, its law, a toy instance.
- `Name/Protocol.lean`: the messages and the verifier's check as pure functions, and the protocol as a
  graph of Core's (`verity/protocols/Dataflow.lean`). Say exactly which primitive Core lacks, if one.
- `Name/Honest.lean`: the honest prover as a `Strategy` (import `evidence.Proofs.Reference.Play`, the
  library `ExperimentalStrategy`); an accepted and a rejected run by `#guard`.
- `Name/Sound.lean`: what acceptance establishes for any strategy on Core's execution, and which
  values are fixed before which coins, derived from the run (`FixedBy`).
- Further files for the construction's own questions, and `Name/Numbers.lean` for its parameter point.
Ordinary functions over messages. No new execution model, protocol language or shared vocabulary.
## The entry

At most about 70 lines, in three parts: (i) what is fixed before what, and what the prover can still
choose after each challenge; (ii) what acceptance establishes, each line marked as about one execution
or a probability over executions, with its error and its hypotheses; (iii) how Verity would use it, or
the first missing hypothesis.

A hypothesis is one of: no assumption; an explicit break the theorem returns; an idealized primitive,
named, with its error term; trust in a named device; a restriction on the kind of computation the
adversary may perform (never in a headline); a `Prop` still to be proved.

## Building and auditing

Add one `[[lean_lib]]` named `Name` to `lakefile.toml` (globs `constructions.Name`,
`constructions.Name.+`). Then, from `experimental/`:

~~~text
lake build Name
LEAN_PATH=.lake/build/lib/lean ./audit.sh constructions.Name.Codec constructions.Name.Sound ...
~~~

The audit accepts only Lean's three axioms. No `sorry`, no axiom.
