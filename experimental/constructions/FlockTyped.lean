import constructions.FlockTyped.Session
import constructions.FlockTyped.Masked
import constructions.FlockTyped.OpeningProver
import constructions.FlockTyped.Hidden
import constructions.FlockTyped.OpeningHidden
import constructions.FlockTyped.OpeningHiddenProver
import constructions.FlockTyped.Pads
import constructions.FlockTyped.Inner
import constructions.FlockTyped.MaskedFront
import constructions.FlockTyped.MaskedRepetition
import constructions.FlockTyped.MaskedSession
import constructions.FlockTyped.OpeningTables
import constructions.FlockTyped.SessionTables
import constructions.FlockTyped.MaskedTables
import constructions.FlockTyped.Statement

/-! # Flock, its top layer

For a circuit and commitments to chosen tuples of its wires (Core's `CircuitStatement`), the prover knows one
assignment of the wires that satisfies every claimed gate, and an opening of every commitment to that assignment's
values (`Relation`). Flock proves it through constraints the verifier computes from the statement (`constraints`,
`Satisfies`), which a table satisfies exactly where it encodes such an opening (`EncodeCorrect`, `DecodeCorrect`).

The prover commits a table of bits; the verifier draws two link points; then two repetitions, each four phases on
the one root, and after the last coin the openings of both. Each phase is an argument (`Session.lean`): one computation
from the table, the claim in and the coins to (what the next phase needs, the response) (`zerocheck`, …), and one
pure check of a response to (the claim out, the equations that must hold) (`checkZerocheck`, …), at any sent
numbers A over the coins E. `session` and `equations` compose them; `flock` decides every equation. Masked Flock's
`maskedSession` and `maskedFlock` (`MaskedSession.lean`) run the same first three phases behind pads, a masked opening,
and an inner argument for the equations the pads hide.

| phase | the prover sends | the verifier's coins | the equations | the claim after | error term |
|---|---|---|---|---|---|
| link | the root | two link points | none | two claims per region | `link` |
| zerocheck | rows ab and c; m−6 quadratics; a, b | outer point (m−13), z, one per round | the product claim = a·b | `Evaluations` a, b, c | `zerocheck` |
| lincheck | kLog−6 quadratics; a row of 64 | α, β, one per round, a last | the folded circuit's | one `Claim` | `lincheck` |
| ring switch | 128 slices a claim | seven a claim; one a claim to batch | one a claim | `Batched` Σ f·b = T | `ringSwitch` |
| opening | per level: quadratics, a root, samples; the word | per level: folding, samples, queries | on the openings, and the paths | none | `opening` |

The phases' two sumchecks run on tables (`Lincheck.lean`, `Zerocheck.lean`): `lincheckTables` and `zerocheckTables`
are the honest computations, `check`, `update` and `zerocheckRound` the verifier's. Both are one list of rounds on two
tables (`TableRounds.lean`), each with its own halving, message and move of the claim. `Sumcheck.lean`
is their loop as one graph of Core's (`round`, `sumcheck`), `Masked.lean` the same loop behind pads, `Loop.lean`
its run against any prover, and `LoopBehaviour.lean` what follows for the graph; their laws are under
`security/Proofs/Constructions/FlockTyped/`. The lincheck phase is defined from them (`lincheck`, `checkLincheck`), and its law `LincheckCorrect` is proved (`lincheck_phase_correct`); so is the zerocheck phase (`zerocheck`, `checkZerocheck`, on the
skip domain's data `SkipDomain` and the seven fixed coordinates), whose law `ZerocheckCorrect` is proved
(`zerocheck_phase_correct`). Its one equation is a `Product` of two sent numbers, which masked Flock hands to the inner
proof. The ring switch (`ringSwitch`, `checkRingSwitch`, on E as 128 bits, `Packing`) and the link (`link`,
on the regions' free and fixed bits) are `RingSwitch.lean`'s and `Link.lean`'s; the ring switch's law
`RingSwitchCorrect` is proved (`ringSwitch_correct`), and so is the link's, `LinkCorrect` (`link_correct`). The opening
(`opening`, `checkOpening`, its cap `commitment`) is `Opening.lean`'s and `OpeningProver.lean`'s, on the levels of
`OpeningSchedule.lean` and the paths of `OpeningPaths.lean`, its domain,
hashes, salts and position reading as data, and its packing the ring switch's; its law `OpeningHolds` is proved
(`opening_holds`). Composed, the honest repetition passes `checkRepetition` and Flock accepts the honest session
(`RepetitionCorrect`, `SessionCorrect`, proved as `repetition_correct`, `session_correct`) on coins whose drawn outer
coordinates are not 1 and whose opening's have the schedule's lengths. The ring switch's slices are numbers of E in Flock and in
masked Flock alike, sent in the clear, so its check reads their bits from E; masked, only the claims' values are forms.

Masked, each repetition has `padCount` pads, one a `Slot` in the deployed order (`Pads.lean`): the prover adds them to
its response (`cover`), the verifier holds the covered numbers as forms in them (`read`), and the zerocheck's product
becomes a row (`Product.row`) and the repeated c a number the c rows run through (`through`). The inner argument
(`Inner.lean`: `innerProof`, `checkInner`, over the pads' root `padsRoot`, at any digest) proves the rows and
the triple's (`tripleRows`) at once. `maskedFront` runs a repetition's first three checks on the read response and
returns the plain front's results with the five rows it owes, by position. `maskedRepetition` and
`checkMaskedRepetition` (`MaskedRepetition.lean`) join the front, the masked opening (`hiddenOpening`, `checkHidden`) and
the inner argument, whose rows are the front's five, the hand-over's two and the triple's three;
`checkMaskedRepetitionTables` (`MaskedTables.lean`) and `equationsTables` (`SessionTables.lean`) compute the same checks
from tables. The masked session is
two such repetitions on one hidden commitment of the table, its mask slot filled, each with its own pads, pads' root and
inner proof; `maskedFlock` accepts every session the honest prover sends (`MaskedSessionCorrect`, proved as
`masked_session_correct`).

zerocheck's c (`Evaluations.cClaim`) skips lincheck for the ring switch (`gather`). The openings come after every
coin, so the opening's check is owed until then (`checkRepetition`).

## (i) What the prover has to solve

Fixed before each coin: before the link points the root, of the table and tape alone; before each coin, every
message before it, which the protocol's graph, built elsewhere from these rounds, says. The statement is a Lean
parameter no message carries and fixes every size.

## (ii) What acceptance establishes

Statements only. `Completeness` and, for masked Flock, `Simulation` on the ordinary functions; `KnowledgeSoundness`, any
prover, on the protocol taken as an argument, within `Errors.bound`: link + repetition × repetition + the
commitment's break + the extractor's failures; each phase's law `…Correct`. Per-phase soundness lives with each phase.

## (iii) How Verity uses it

SPOT reads `KnowledgeSoundness`, whose extractor returns an opening of the circuit statement. Open with Core:
the forms take one Coins and Transcript type for every statement, where Flock's are sized by `constraints s`, so
each headline is per statement at Core's `Statement := Unit`. -/
