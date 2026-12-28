# Constructions

One library per construction, so that many can be tried. Each depends only on Core (this package),
holds no Mathlib, shares no Lean with another construction, and builds in
seconds. `ForcedReads/` is the first; copy its shape.

## The files

In reading order, each with one job and a header of two to five lines saying what it is for:

- `Name.lean`: the umbrella. It imports the library and its docstring is the entry (below).
- `Name/Codec.lean` (or whatever the construction's primitive is): what it is, its law, a toy instance.
- `Name/Protocol.lean`: the messages and the verifier's check as pure functions, and the protocol as a
  graph of Core's (`verity/protocols/Dataflow.lean`). Say exactly which primitive Core lacks, if one.
- `Name/Honest.lean`: the honest prover as a `Strategy` (import `security.Proofs.Protocols.Strategy`); an
  accepted and a rejected run by `#guard`.
- `Name/Sound.lean`: what acceptance establishes for any strategy on Core's execution, and which
  values are fixed before which coins, derived from the run (`FixedBy`). ONE execution; no assumption.
- `Name/Count.lean`: the counting over executions with the primitives idealized, about a device that is
  any functions. It imports the primitive and Core's counting, not the protocol.
- `Name/Device.lean`: the device, and `Name/Join.lean`: the devices of a run as one `Strategy` on Core's
  graph, and the join of its run to the count (`ForcedReads/Scripted.lean` holds the scripted prover
  and its messages, which the devices' run is).
- `Name/Headline.lean`: the one headline, a COUNT over runs of Core's graph, stated once for the
  general declaration (special cases are its values, not theorems of their own), and its parameter point.
- `Name/Numbers.lean`: the cost model as a bound and its values. `Name/Instance.lean`: runs by
  evaluation, honest and cheating. `Name/Open.lean`: each open item as a `Prop`, with what is proved
  toward it. A further file only for a question of the construction's own (`ForcedReads/Expiry.lean`
  and `Rules.lean`, the resealing rules; `Staged.lean`, the device whose steps fall between the run's
  messages, and `Encoding.lean`, its count; `Seeds.lean`, the reads' seeds counted; `Passes.lean`, the
  count over a run of passes; `Runs.lean`, the headline's hypotheses read off the run; `Earlier.lean`, H at an earlier
  pass's seed charged as a load; `Writers.lean`, the writer of a pass in a run;
  `Valley.lean`, the parameter point).

Ordinary functions over messages. No new execution model, protocol language or shared vocabulary. One
namespace, `Constructions.Name` (module `constructions.Name`). A definition or theorem stays only while a final statement, the entry or an instance reads
it. A docstring says what the statement means in one or two lines, in the present tense.
## The entry

At most about 70 lines, in three parts: (i) what is fixed before what, and what the prover can still
choose after each challenge; (ii) what acceptance establishes, each line marked as about one execution
or a COUNT over executions, with its error and its hypotheses; (iii) how Verity would use it, or
the first missing hypothesis.

A hypothesis is one of: no assumption; an explicit break the theorem returns; an idealized primitive,
named, with its error term; trust in a named device; a restriction on the kind of computation the
adversary may perform (never in a headline); a `Prop` still to be proved.

## Building and auditing

Add one `[[lean_lib]]` named `Name` to `lakefile.toml` (globs `constructions.Name`,
`constructions.Name.+`). Then, from `experimental/`:

~~~text
constructions/check.sh Name
~~~

It builds the library and audits every theorem in it: only Lean's three axioms, no `sorry`. With no
name it checks every construction.
