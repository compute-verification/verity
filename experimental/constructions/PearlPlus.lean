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
import constructions.PearlPlus.Breaks
import constructions.PearlPlus.Accepted

/-! # Pearl+, which implements proof of useful work

A prover commits salted matrix products in tiles; the verifier draws tiles by their tickets and
recomputes them. The graph is Core's `Rounds.pouw` (`Protocol.lean`: `graph`): declaration, salt's
challenge, ticket, sample's challenge, openings, check. The primitives are the fields of `Scheme`:
the salt's derivation, the Merkle commitment with its domains, a tile's leaf, a call's layout, the
tile's words, the per-row rules, the inert-work bound, and the sample's derivation. No law is
assumed of any. Core's language lacks no primitive for this.

## (i) What is fixed before what

* Before the first challenge: the scheme, the prover (any `Strategy` of Core's), the declaration.
* The first challenge fixes the salt, `S.salt` of it and the declared roots, computed by the check,
  and with the ticket the calls, their roots, the tiles, their tickets and the wrong tiles
  (`Opened`, `wrong`). With the openings, after the sample: the rows and blinds for the drawn tiles.

## (ii) What is established

* `verdict_eq`, `accepted`. ONE execution, no assumption: an accepted run's drawn tiles each satisfy
  `Equation` on an opening the prover sent. Nothing about a tile not drawn.
* `checks_of_equations`. ONE execution: the check passes whenever each drawn tile's equation holds.
* `honestRunAccepted` (`Accepted.lean`). ONE execution of the honest prover: accepted for every
  servable work (`Servable`, with its rows in range) at every scheme whose sample draws below the
  total (`SampleBelow`); the toy scheme's is `Toy.honestRunAccepted`.
* `equation_binds`: two openings of a tile agree, or `bindPair` of the two, the first row they
  open differently, is a collision of the commitment (`Pair.Collides`), returned. `Breaks.lean`, by
  evaluation at a 2-bit leaf hash: one opening twice returns none; 1 against 5 returns a collision.
* `sound`, the headline. COUNT over both challenges, any ONE prover: the runs accepted while the
  wrong tiles hold at least num x / den of the tickets, x the run's draws over the bound, are at
  most `cap`/den^t of the runs and η sources for each first challenge. Idealized primitive:
  `S.sample` within η of uniform (`Within`). No break and no other hypothesis. `sound_tenth`: at 44
  draws and one tenth, 1/100 and η.
* `Open.lean`: the reductions of a collision of the commitment and of a shared salt to a collision
  of the hash, each by an explicit extractor (proved of the toy scheme), and `within_all`: the only η
  true of every sample is `sources.length`. η = 0 at every total is false of every scheme
  (`sample_not_uniform`); `Direct`, tickets that are the source's digits, holds (`direct`).

## (iii) The deployed check (`security/Proofs/Constructions/Pouw/Refines*.lean`)

* `deployed width t`: every field the deployed function, the sample included (`drawSample`: the
  deployed `drawKey` on the run's commitment, then its streams; a tile's tickets the deployed
  `tickets` of a lone pass). The deployed sample is keyed on `runCommitment`, which the ticket's
  words lack, so there the ticket's root word carries it beside the transcript root (`rootPair`).
* `refines_tile`: the deployed tile check's meaning gives `Equation`. `drawn_of_run`: the library
  draws the tiles the deployed plan opened. `refines_declared`: an accepted deployed run of one
  retained pass on a version-2 record is accepted by `checks` on the words read from it, or one of
  three collisions (coin, salt, fold) is returned; no hypothesis on the deployed code.
* `deployed_sound` (`RefinesSound.lean`): `sound` at `deployed`, beside `refines_declared`.
* `accounting_spot` (`Accounting.lean`) is the hypothesis `spot` of `Verity.Compute.accounting` at
  each first challenge; its `full` and `pouw` need the equations read as gates of a circuit.

## Changes to the mathematical protocol, by name

* **Good tiles need no rewinding**: a tile is opened when the prover opens it correctly at some
  sample; uniqueness is `equation_binds`, apart.
* **The check computes the salt** from the declaration and the first challenge; the deployed check
  reads the salt the ticket states, tied by `salted` and `AcceptedRun.salt_declared`.
* **One bit**: the check accepts whatever the draws over the bound; the published share is `num`.

## What a reader must not conclude

* One retained pass only: several passes, exclusion tiles, committed outputs y and the converse
  (a library accept giving the deployed tile verdict) are outside `refines_declared`.
* The sample is idealized: η bounds nothing for SHA-512; `η = sources` always holds and says nothing.
* `deployed_sound` counts library strategies on the library's wire; that the deployed prover's runs
  are such runs is not stated, and the refinement is on words, not on the wire's bits.
* That the salted products are jointly hard, and that the opened values were computed before the
  sample, are not claimed: they are Core's questions. `HonestRunAccepted` at `deployed` is not
  claimed: its `commit` and `path` are not the deployed prover's; the deployed honest run is the
  executable `pearl-prove`'s. -/
