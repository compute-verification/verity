# Constructions

One library per construction, so that many can be tried. Each depends only on Core (this package),
holds no Mathlib, shares no Lean with another construction, and builds in
seconds. `ForcedReads/` was the first; copy its shape.

## The constructions

Each row: the library, what it implements, its headline, the hypotheses of that headline by kind, and
the theorem tying it to the deployed check (`security/Proofs/Constructions/…/Refines.lean`, in the
Mathlib package). The entry at the top of each `Name.lean` is the place to read; this table only
points. "ONE" is a statement about one execution, "COUNT" a count over executions.

| Library | Implements | Headline | Hypotheses of the headline | Deployed check |
|---|---|---|---|---|
| `Spot` | SPOT, any number of stages, over any base argument | `sound_circuit` (COUNT); `stage_calls` (ONE) | none beyond the leaf interface `Extracted` and the design's `Coverage` | joined to Flock in `security/Proofs/Flock/Argument/Spot/` |
| `PearlPlus` | proof of useful work | `sound` (COUNT over salt and sample; `sound_tenth` at 44 draws) | sampler idealized with error η (`Within`); collisions returned | `Pouw/Refines.lean` `refines_declared`, `Pouw/RefinesSound.lean` `deployed_sound` (one pass; no theorem yet makes a deployed prover a prover of the library's graph) |
| `PoUB` | proof of useful bandwidth, sketch receipts | `headline` (COUNT over the attester's coins); `point` with no hypothesis | sampler `Fair` (proved for the digit sampler and, in the refinement, for the deployed one) | `Poub/RefinesDecoded.lean` `refines_decoded`, `Poub/RefinesSampler.lean` `samplerFair`, `deployed_headline` (same caveat as Pearl+) |
| `ForcedReads` | forced memory reads with resealing | `headline` (COUNT over memory and each pass's coins; young decoded pairs counted); `valley`, `valley_bits` | codec a uniform permutation and H idealized, each named with its error; hardware bound on the device; resealing rules; `YoungWriter` (a condition on who wrote a young pair's data: see the entry) | none: a new construction |
| `PoUS` | proof of useful space | `headline` (COUNT over memory and addresses); `valley` | family of memories with the codec idealized; hardware bound (bits retained, bits obtained before the deadline). Applies to no deployed point: see the entry | `Pous/Refines.lean` `refines` (breaks returned) |
| `Wipe` | the memory attester's wipe | `erasure` (COUNT over runs of the graph) | labels and the reads' derivation idealized; hardware bound on the device; trust in the attester; forgery returned | `Wipe/Refines.lean` `refines` (the uncounted check; converse false) |
| `Network` | network accounting, the period check | `payload` (a pair of executions, error 0); `leak` (COUNT) | trust in the device (`Honest`), hardware (`Observes`, `Fits`, `Mediated`); forgery returned | `Network/Refines.lean` `refines` (rows form; converse false) |
| `Registration` | the registration log | `head_binds` (ONE; or a collision) | none | `Registration/Refines.lean` `refines_iff` |
| `Policy` | the policy check | `check_iff`, `core` (ONE) | none | `Policy/Refines.lean` `refines_iff` |

Flock and masked Flock are the base arguments; their proofs are in `security/Proofs/Flock/Argument/`
and their verifier as one dataflow for both is `evidence/Constructions/Flock/Verifier/`.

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
  messages, and `Encoding.lean` and `Digests.lean`, its count; `Seeds.lean`, the reads' seeds counted; `Sample.lean`, the sample's count and what a run of passes fixes; `Declared.lean`, the keys the declared events put each read under and a scripted prover's messages; `Script.lean`, its script over passes; `Passes.lean`, the
  count over a run of passes; `Pass.lean`, one pass counted; `Runs.lean`, the headline's hypotheses read off the run; `Resealed.lean`, the headline under the resealing rules; `Earlier.lean`, H at an earlier
  pass's seed charged as a load; `Charged.lean`, the headline for a device answered there by the run's H; `Writers.lean`, the writer of a pass in a run;
  `Valley.lean`, the parameter point; `Figures.lean`, its figures in a reader's units).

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
