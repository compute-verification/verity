import constructions.FlockTyped.Session

/-! # Flock, its top layer

The prover commits a table of bits; the verifier draws two link points; then two repetitions, each four phases
on the one root, and after the last coin the openings of both. Each phase is one computation, (what the next
phase needs, the response), and one check of a response, (the claim after, the equations that must hold), taken
as arguments (`Session.lean`, its `variable`s): `zerocheck` and `checkZerocheck`, and so on. `session` is the
computation, `flock` decides every equation, `maskedFlock` hands the same equations to the inner proof, `order`
says who sends what, and `graph` is the protocol, `Interaction.live` of the moves of `order` and `flock`.

In Core's design. Computation: none: a base argument that a committed table satisfies an R1CS (`Satisfies`).
Construction: each phase returns its next claim and its response; `commitment` sends the table as its root by
`mapResponse`. Response: the root, each phase's numbers, and the openings of the root at the queries. Handoff:
not applicable: knowledge soundness is what SPOT reads of a base argument. Program form: plain Lean functions of
typed values (`Values.lean`), over the coins E and the sent numbers A (`Sent`); Core's wires meet them through
`encode`, `encodeCoins` and `decode`, whose law is `Reads`.

| phase | the prover sends | the verifier's coins | the equations | the claim after |
|---|---|---|---|---|
| link | the root | two link points | none | two claims per region (`link`) |
| zerocheck | rows ab and c; m−6 quadratics; a, b | outer point (m−13), z, one per round | claim = a·b | `Evaluations`: a, b, c |
| lincheck | kLog−6 quadratics; a row of 64 | α, β, one per round, a last | against the folded circuit | one `Claim` |
| ring switch | 128 slices a claim | seven a claim; one a claim to batch | one a claim | `Batched`: Σ f(y)·b(y) = T |
| opening | per level: quadratics, a root, samples; the last word | per level: folding, samples, queries | on the openings: the last equation; the paths, a `Bool` | none |

zerocheck's c (`Evaluations.cClaim`) skips lincheck and is consumed by the ring switch (`gather`). The openings of
both repetitions come after every coin, so the opening's check is a function of them, which `equations` applies.

## (i) What the prover has to solve

Fixed before each coin (`order`): before the link points, the root, of the table and its tape alone; before each
coin, every message before it in `order`. The statement is a Lean parameter no message carries, and fixes every
size. Still the prover's choice: each later message, and after the last coin the openings and the inner proof.

## (ii) What acceptance establishes

Statements only, none proved; each a `def … : Prop`, per statement S.
* `Completeness` (Core's `Complete`) and `KnowledgeSoundness` (Core's `KnowledgeSound`, any prover, error
  `Errors` plus `broken σ`, the commitment's break) on `graph`; `Simulation` (Core's `SHVZK`) on `maskedSession`.
* Per phase, `…Correct`, in the form of `noisyMatmul_correct`, and `…Sound`.

Not established: anything; and `…Sound` fixes a phase's responses before its coins, where a round's numbers
follow the coin before it. Assembling `KnowledgeSoundness` needs them round by round.

## (iii) How Verity uses it

Flock is the base argument of SPOT, which reads `KnowledgeSoundness`. Do not conclude that the graph's replies
are the session's responses: that holds where `Reads` does and each response reads only earlier coins. -/
