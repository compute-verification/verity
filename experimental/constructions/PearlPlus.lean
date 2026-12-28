import constructions.PearlPlus.Protocol
import constructions.PearlPlus.Honest
import constructions.PearlPlus.Count
import constructions.PearlPlus.Sound
import constructions.PearlPlus.Complete
import constructions.PearlPlus.Headline
import constructions.PearlPlus.Accounting
import constructions.PearlPlus.Numbers
import constructions.PearlPlus.Instance
import constructions.PearlPlus.Open

/-! # Pearl+, which implements proof of useful work

A prover commits salted matrix products in tiles; the verifier draws tiles by their tickets and
recomputes them. The graph is Core's `Rounds.pouw` (`Protocol.lean`: `graph`). The primitives are the
fields of `Scheme`: the salt's derivation, the Merkle commitment with its domains, a tile's leaf and
words (the salted, noised product over the scheme's ring), a call's layout, the per-row rules, the
inert-work bound, the sample's derivation. No law is assumed of any. Core lacks no primitive for this.

## (i) What is fixed before what

* Before the first challenge: the scheme, the prover (any `Strategy` of Core's), and the declaration,
  the fixed operands' roots. A finding for Core: `Rounds.pouw` delivers it to the verifier's turns only.
* The first challenge fixes the salt (`S.salt` of it and the declared roots, computed by the check)
  and the ticket (`ticket_fixed`, read off the run's log): the calls, tiles, tickets and wrong tiles.
* The prover still chooses, with the ticket: every call's shape, operand and rows, and the
  transcript's root; after the sample: the rows it sends for the drawn tiles, formed then or before.

## (ii) What acceptance establishes

* `verdict_eq`, `accepted`. ONE execution, no assumption: the run against any prover is its reply to
  the first challenge, its reply to both, and the check; every drawn tile satisfies `Equation` on an
  opening the prover sent (rows open under the call's and the declared operand's roots, the words are
  `S.product` of them at the salt, their digest opens under the transcript's root, the per-row rules
  hold). Nothing about a tile not drawn.
* `checks_of_equations`. ONE execution, no assumption: the check passes when the equations hold.
* `Opened`, `wrong`. A set defined over the FAMILY of executions that share the first coin, fixed
  before the sample: a tile is opened when, at some sample, the prover's accepted reply holds a
  correct opening of it within the bound. It says the prover would produce such an opening at some
  sample; it does not say the prover computed that tile in the execution that happened, where only
  the drawn tiles are shown to satisfy their equations.
* `equation_binds`. ONE pair of openings of a tile: the same rows and bound, or a `Break` of the
  commitment, returned. Without it, opened and correct at the values behind the ticket differ.
* `sound`, the headline. COUNT over both challenges, any ONE prover: the runs accepted while the
  wrong tiles hold at least num x / den of the tickets, x the run's draws over the bound, are at
  most `cap`/den^t of the runs and η sources for each first challenge; `cap` bounds `miss`, the
  binomial count. Idealized primitive: `S.sample`, the tickets derived from the source, within η of
  uniform (`Within`). No break, no other hypothesis. `sound_tenth`: 44 draws, one tenth: 1/100 + η.
* The sample has one form in the deployed check, derived from a source. Tickets supplied by the
  verifier would have η = 0: `Direct`, stated and not proved, so no witness of `Within` at 0 is given.
* `Open.lean`: `SampleUniform`, `Direct`, `HonestRunAccepted` (runs by `#guard` only), a `Break` and
  a shared salt as collisions of the hash (proved of the toy scheme).

## (iii) How Verity uses it

The problem acceptance imposes on any prover: at a salt that is `S.salt` of a uniform first challenge
and the declared roots, commit a ticket; then, for t tickets drawn within η of uniformly after it,
send for each drawn tile rows that open under the committed roots and whose salted product is the
committed leaf. Except on `cap`/den^t + η of the runs, all but num x / den of the tickets are on
tiles the prover opens so at some sample. `accounting_spot` is the hypothesis `spot` of
`Verity.Compute.accounting` at each first challenge (tickets as positions, tiles as blocks, wrong
tiles excluded, sources as seeds). First missing: `accounting` takes one batch and one excluded set
for all seeds, and Pearl+'s are fixed only by the first challenge; then `full` and `pouw`, the
tiles' equations read as gates of a circuit whose trace holds the opened rows. Not stated here.

## Changes to the mathematical protocol, by name

* **Good tiles need no rewinding**: `Opened` replaces good at the values the openings show, or a
  collision of two openings.
* **The check computes the salt.** The deployed check reads the ticket's and ties it through a
  coin's opening: the refinement's (`security/Proofs/Constructions/Pouw/Refines.lean`,
  `refines_tile`, `refines_declared`: one retained pass, on words, three collisions returned).
* **One bit.** The published share is the schedule `num`. Passes, excluded rows and y are not here.

## Not established

That the opened values were computed, or held, before the sample. A bound on η. That an honest run
is accepted, beyond evaluation. Lower bounds on computation, which are Core's. -/
