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
import constructions.PearlPlus.Accepted

/-! # Pearl+, which implements proof of useful work

A prover commits salted matrix products in tiles; the verifier draws tiles by their tickets and
recomputes them. The graph is Core's `Rounds.pouw` (`Protocol.lean`: `graph`): declaration, salt's
challenge, ticket, sample's challenge, openings, check. The primitives are the fields of `Scheme`:
the salt's derivation, the Merkle commitment with its domains, a tile's leaf, a call's layout, the tile's words (the
salted and noised product over the scheme's ring), the per-row rules, the inert-work bound, and the
sample's derivation. No law is assumed of any. Core's language lacks no primitive for this.

## (i) What is fixed before what

* Before the first challenge: the scheme, the prover (any `Strategy` of Core's), and the declaration:
  the roots of the fixed operands. `Rounds.pouw` delivers the declaration to the verifier's turns only.
* The first challenge fixes the salt, `S.salt` of it and the declared roots, computed by the check:
  the prover has no say in it. It fixes the ticket (`ticket_fixed`, read off the run's log): so the
  calls, their roots, the tiles, their tickets, and the set of wrong tiles (`Opened`, `wrong`).
* The prover still chooses, with the ticket: every call's shape, operand and activation rows, and the
  transcript's root. With the openings, after the sample: the rows and blinds it sends for the drawn
  tiles, formed then or before.

## (ii) What acceptance establishes

* `verdict_eq`. ONE execution, no assumption: the run against any prover is its reply to the first
  challenge, its reply to both, and the check of the five messages.
* `accepted`. ONE execution, no assumption: every drawn tile satisfies `Equation` on an opening the
  prover sent: its rows open under the call's root and the declared operand's root, the words are
  `S.product` of them at the salt, their digest opens at the tile's place under the transcript's
  root, and the per-row rules hold. Nothing about a tile not drawn.
* `checks_of_equations` (`Complete.lean`). ONE execution, no assumption: the check of a ticket's
  and openings' words passes whenever each drawn tile's equation holds. A refinement of a deployed
  check, and an honest run, owe the equations alone.
* `equation_binds`. ONE pair of openings: the same rows and the same bound, or a `Break` of the
  commitment, returned.
* `Opened.equation`. A tile the prover opens at some sample has values behind the ticket's roots
  that satisfy its equation within the bound. Wrong tiles are the others.
* `sound`, the headline. COUNT over both challenges, any ONE prover: the runs accepted while the
  wrong tiles hold at least num x / den of the tickets, x the run's draws over the bound, are at
  most `cap`/den^t of the runs and η sources for each first challenge; `cap` bounds `miss`, the
  binomial count. Idealized primitive: `S.sample`, the tickets derived from the source, within η of
  uniform (`Within`). No break and no other hypothesis. `sound_tenth`: at 44 draws and one tenth,
  1/100 and η. `shares`: the least shares at 3, 44 and 90 draws. `Instance.lean`: the count evaluated
  on a forged ticket, where the toy sample's η shows.
* A sample the verifier supplies as tickets would have η = 0 (`Direct`, open); Pearl+ has no such run.
* `Open.lean`: `SampleUniform`, `HonestRunAccepted` (runs by `#guard` only), and the reductions of a
  `Break` and of a shared salt to a collision of the hash (proved of the toy scheme).

## (iii) How Verity uses it

The problem acceptance imposes on any prover: at a salt that is `S.salt` of a uniform first challenge
and the declared roots, commit a ticket; then, for t tickets drawn within η of uniformly after the
ticket, send for each drawn tile rows that open under the committed roots and whose salted product
is the committed leaf. Except on a share `cap`/den^t + η of the runs, all but num x / den of the
tickets are on tiles for which the prover itself sends such rows within the bound at some sample.

`accounting_spot` (`Accounting.lean`) is the hypothesis `spot` of `Verity.Compute.accounting`, at
each first challenge: tickets as positions, tiles as blocks, wrong tiles excluded, the sources as
seeds. First missing after it: `accounting` takes one batch and one excluded set for all seeds, and
Pearl+'s are fixed only by the first challenge, so the application is per first challenge; and its
hypotheses `full` and `pouw` need the tiles' equations read as gates of a circuit whose trace holds
the opened rows (`declared` = the committed words, `z` = the product). Neither is stated here.

## Changes to the mathematical protocol, by name

* **Good tiles need no rewinding.** The earlier statement called a tile good at the values the
  prover's openings show over all samples, or returned two colliding openings. Here a tile is opened
  when the prover opens it correctly at some sample; uniqueness is `equation_binds`, apart.
* **The check computes the salt** from the declaration and the first challenge. The deployed check
  reads a salt the ticket states and ties it through a coin's opening; that tie is the refinement's
  (`security/Proofs/Constructions/Pouw/Refines.lean`: `refines_tile`, the deployed tile check gives
  `Equation` under the scheme of the deployed primitives; `refines_declared`, a deployed accept of
  one retained pass gives `checks` on the words read from it, or a returned collision).
* **One bit.** The check accepts whatever the draws over the bound; the published share is the
  schedule `num` of the headline. Retained passes, excluded rows and committed outputs y are not
  in this form.

## Not established

That the opened values were computed, or held, before the sample. A bound on η. That an honest run
is accepted, beyond evaluation. Lower bounds on computation, which are Core's. -/
