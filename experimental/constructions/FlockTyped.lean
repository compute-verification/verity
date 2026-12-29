import constructions.FlockTyped.Protocol

/-! # Flock, its top layer

The prover commits a table of bits; the verifier draws two link points; then two repetitions, each four phases on
the one root, and after the last coin the openings of both. Each phase is an argument (`Session.lean`): the prover's
messages from the table, the claim in and the coins (`proveZerocheck`, …), and the verifier's pure check of them,
to the claim out and the equations that must hold (`checkZerocheck`, …), at any sent numbers A over the coins E.
`proveSession` and `equations` compose them; `flock` decides every equation, and `maskedFlock` runs the same checks
at the pads' forms and gives the equations to the inner proof. `Protocol.lean` puts them on Core's wires (`graph`).

| phase | the prover sends | the verifier's coins | the equations | the claim after | error term |
|---|---|---|---|---|---|
| link | the root | two link points | none | two claims per region | `link` |
| zerocheck | rows ab and c; m−6 quadratics; a, b | outer point (m−13), z, one per round | claim = a·b | `Evaluations` a, b, c | `zerocheck` |
| lincheck | kLog−6 quadratics; a row of 64 | α, β, one per round, a last | the folded circuit's | one `Claim` | `lincheck` |
| ring switch | 128 slices a claim | seven a claim; one a claim to batch | one a claim | `Batched` Σ f·b = T | `ringSwitch` |
| opening | per level: quadratics, a root, samples; the word | per level: folding, samples, queries | on the openings, and the paths | none | `opening` |

zerocheck's c (`Evaluations.cClaim`) skips lincheck for the ring switch (`gather`). The openings come after every
coin, so the opening's check is owed until then (`checkRepetition`).

## (i) What the prover has to solve

Fixed before each coin (`order`): before the link points the root, of the table and tape alone; before each coin,
every message before it. The statement is a Lean parameter no message carries and fixes every size.

## (ii) What acceptance establishes

Statements only. `Completeness` and `Simulation` (masked) on the ordinary functions; `KnowledgeSoundness`, any
prover, on `graph`, with error link + repetition² + the commitment's break + the extractor's failures; each
phase's law `…Correct`. Per-phase soundness lives with each phase.

## (iii) How Verity uses it

SPOT reads `KnowledgeSoundness`. Open with Core: the forms take Statement, Witness and Coins as plain types, so
each headline is per S at `Statement := Unit`; the relation is on the table alone, where SPOT will need the table
tied to the root with its opening evidence. Do not conclude that `graph` replies with `proveSession`'s messages:
that holds where `Reads` and `Causal` do. -/
