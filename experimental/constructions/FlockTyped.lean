import constructions.FlockTyped.Session

/-! # Flock, its top layer

The prover commits a table of bits; the verifier draws two link points; then two repetitions, each four phases
on the one root, and after the last coin the openings of both and, masked, the inner proof. Each phase is an
argument (`Session.lean`, its `variable`s), twice: `proveZerocheck` and `checkZerocheck`, and so on.
`proveSession` is the honest prover, `accepts` the verifier's test, `order` who sends what, and `graph` the
protocol, `Interaction.live` of the moves of `order` and the test.

In Core's design. Computation: none: a base argument that a committed table satisfies an R1CS (`Satisfies`).
Construction: none, and no y. Response: the root, each phase's messages, and the openings of the root at the
queries. Handoff: not applicable: knowledge soundness is what SPOT reads of a base argument. Program form: plain
Lean functions of typed values (`Values.lean`), met with Core's wires through `encode`, `encodeCoins` and
`decode`, whose law is `Reads`.

| phase | the prover sends | the verifier's coins | the check | the claim after |
|---|---|---|---|---|
| link | the root | two link points | none | two claims per region (`link`) |
| zerocheck | rows ab and c; m−6 quadratics; a, b | outer point (m−13), skip point, one per round | claim = a·b | `Images` (a, b) and the `Claim` on c |
| lincheck | kLog−6 quadratics; a row of 64 | α, β, one per round, a last | against the folded circuit | one `Claim` |
| ring switch | 128 slices a claim | seven a claim; one a claim to batch | one a claim | `Batched`: Σ f(y)·b(y) = T |
| opening | per level: quadratics, a root, samples; the last word | per level: folding, samples, queries | the last equation, when the openings come | a check on the openings |

zerocheck's c claim skips lincheck and is consumed by the ring switch (`gather`). The openings of both
repetitions come after every coin, so the opening leaves a check (`Openings F → Bool`) that the session applies.
Masked Flock is the same text at masked values: an equality a phase cannot decide it records (`Check`), and
`settle` decides them, by their equality in Flock (`settlePlain`) and by the inner proof when masked.

## (i) What the prover has to solve

Fixed before each coin (`order`): before the link points, the root, of the table and its tape alone (`commit`
reads no coin); before each coin, every message before it in `order`. The statement is a Lean parameter no
message carries, and fixes every size. Still the prover's choice: each later message, and after the last coin the
openings and the inner proof.

## (ii) What acceptance establishes

Statements only, none proved; each is a `def … : Prop` on `graph`, per statement S.
* `Completeness`: Core's `Complete`; the honest run on a satisfying table is accepted but on ε of the draws.
* `KnowledgeSoundness`: Core's `KnowledgeSound`, any prover (`Strategy`): accepted while the extractor finds no
  satisfying table on at most `Errors` (link, zerocheck, lincheck, ring switch, opening) plus `broken σ`, the
  commitment's break, of the draws.
* `Simulation`: Core's `SHVZK`, for masked Flock.
* Per phase, `…Honest` (honest messages pass and carry a true claim to a true one) and `…Sound` (for any
  messages, a false claim stays false but on ε of the phase's coins).

Not established: anything; and the phases' statements fix the messages before the phase's coins, where a round's
message follows the coin before it. Assembling `KnowledgeSoundness` from them needs them round by round.

## (iii) How Verity uses it

Flock is the base argument of SPOT, which reads `KnowledgeSoundness`. Do not conclude that the graph's replies
are the phases' messages: that holds where `Reads` does and each phase's message reads only earlier coins. -/
