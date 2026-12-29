import constructions.PearlPlus.Protocol
import constructions.PearlPlus.Honest
import constructions.PearlPlus.Count
import constructions.PearlPlus.Sound
import constructions.PearlPlus.Converse
import constructions.PearlPlus.Headline
import constructions.PearlPlus.Accounting
import constructions.PearlPlus.Numbers
import constructions.PearlPlus.Instance
import constructions.PearlPlus.Open
import constructions.PearlPlus.Breaks
import constructions.PearlPlus.Complete
import constructions.PearlPlus.Satisfiable
import constructions.PearlPlus.Matches
import constructions.PearlPlus.Correct

/-! # Proof of useful work, by Pearl+

The prover commits salted matrix products in tiles. The verifier draws tiles by their tickets and
recomputes them. The graph is Core's `Rounds.pouw` (`Protocol.lean`: `graph`): the declaration, the
salt's challenge, the ticket, the sample's challenge, the openings, the check. The primitives are the
fields of `Scheme`, and no law is assumed of any.

In Core's design. Computation: `Useful.f`, the plain product of a tile's rows. Construction: `Useful.g`, whose
additional values T are the tile's words, the salted product; `y = f x` is `Useful.correct`, ONE evaluation, under
the law `Useful.Denoises` at equality: exact for the toy and uniform schemes
(`Toy.correct`, `Uniform.correct`); the deployed scheme's arithmetic
rounds, so there the law holds only within a loose bound, on its range, with nothing claimed of the served y
(`deployed_within`, `security/Proofs/Constructions/PearlPlus/Correct.lean`). Response: a digest of T, a leaf under the
ticket's root, with openings of the sampled tiles' INPUT rows; the verifier does not hold the operands, which are
under roots and opened at sampled tiles alone. Handoff: `matches_operands`, for the bits of those opened rows, whose
consumer `saving_operands` applies Core's `Complexity.subtract`; its `novel` fails where the rows are the prover's
input, so it gives no saving there. Missing: a `Matches` for T's own words, which no message carries; it needs an
argument through the hash queries, and the ticket is a Merkle root, so there are many. Program form: plain Lean
functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the declaration (the roots of the fixed operands), the graph's input; the primitives
  (`Scheme`), a Lean parameter no message carries; the prover.
* Before the second: the salt, which the check computes from the first challenge and the declaration,
  and the ticket: the calls, their roots, the tiles, their tickets (`ticket_fixed`: any prover, no
  assumption). So the wrong tiles are fixed too (`OpenedTile`, `wrong`).

Still the prover's choice: after the first challenge, the ticket (the number and sizes of the calls);
after the second, the openings of the drawn tiles, rows and blinds.

## (ii) What acceptance establishes

* `verdict_eq`, `accepted`. ONE execution, any prover, no assumption: each drawn tile satisfies its
  `Tile.Holds` on an opening the prover sent. Nothing is said of a tile not drawn.
* `holds_binds`. ONE pair of openings of one tile under one ticket. Break returned: they show the same rows, or
  the finder `findBreak` returns a collision of the commitment, of these openings (`findBreak_mem`; `Breaks.lean`, by evaluation:
  `Collide.same_none`, `Collide.differ_collides`).
* `headline`. COUNT, any ONE prover, over every listed first challenge and sample source. A
  tile is wrong when at no listed source does an accepted run open it with its equation holding and its inert
  work within the bound (`OpenedTile.holds`: what such an opening gives); x is the run's draws over the
  inert-work bound. The runs accepted while the wrong tiles hold at least `num x / den` of the tickets
  are at most `cap`/den^t of the runs, and η sources for each first challenge. Primitive idealized:
  the sample, within η of uniform over t tickets (`Within`), at every ticket this prover sends. `small`, a bound on
  numbers: at each x, at most `cap` of the den^t sequences land at most x times on `num x` of den tickets (`miss`).
  No break: the commitment need not bind.
* `satisfiable`: every hypothesis of `point` holds at once, 44 draws, η = 0, with one accepted run of the honest
  prover, at a scheme whose sample is the source's digits and whose hash is a toy
  (`digits_within`, `direct`, `within_digits`: the digits are uniform).
* `complete`. ONE execution of the honest prover: accepted for every servable work
  (`Servable`) at every scheme whose sample draws below the total (`SampleBelow`), as the toy one's does
  (`Toy.complete`).

Not established: a bound on η for SHA-512 (η = 0 against every prover is false of every scheme,
`sample_not_uniform`; η = the number of sources says nothing, `within_all`); that a break is a
collision of the hash (`BreakCollides`, `SaltCollides`: reductions, proved of the toy scheme; under the
first, `holds_binds_hash` returns the hash's); that the salted products are jointly hard, or that the
opened values were computed before the sample (Core's).

## (iii) How Verity uses it

`accounting_spot` is the hypothesis `spot` of Core's `Verity.Compute.accounting` at each first
challenge; first missing: its `full` and `pouw`, the equations read as gates of a circuit.

`matches_operands`, over a FAMILY of runs E of one prover, the salt varying. `passes`: E holds accepted runs only
(no assumption; no probability claim). `wire`: each slot used is read from one fixed gate throughout E (restriction
on what the prover computes; nothing here shows it of any prover whose wiring may vary with the salt). `Selected`:
the bits of a tile first drawn at one same draw in every run of E; so not a tile whose first draw moves, nor one not drawn.
`saving_operands` is for one family: savings for different families are not added. `Toy.instance_matches`: two
accepted honest runs, the trace taken to be the bits read, so `wire` holds by definition there. `refines_reference`
(`PearlPlus/Reference.lean`): in an accepted deployed run whose tickets hold weight, every tile the library draws at
`deployed` is one the deployed plan requests.

The deployed check (`security/Proofs/Constructions/PearlPlus/Refines*.lean`), at `deployed`, every
primitive the deployed function:
* `refines_declared`. ONE execution, any prover, no assumption: an accepted run of any number of
  retained passes on a version-2 record, whose tickets hold weight, is accepted by `checks` on its words, or a break
  of this run is returned: its salt coin's opening (`CoinBreak`), or a salt or a fold of two of its passes.
* `refines_excluded`: each exclusion tile satisfies `Tile.Holds`, given the salts, operands, folds and counts that
  `premises_declared` proves on a version-2 record where no break is returned; `checks` has no room for it, and
  `Tile.Holds` none for committed outputs y. `converse_tile`: one tile without y, within its bound, given the same.
* `deployed_sound`: `headline` at `deployed`, beside `refines_declared`. `deployed_count`: the same count
  over the runs of any ONE prover of the deployed graph, wrong being said of the tiles of the library prover it
  induces (`lift`). It counts only runs in scope (a version-2 record, tickets with weight), whose words fit the
  library's width (`Fits`, a size bound) and which return no break; the same primitive idealized, η (`WithinAt`).
* `deployed_complete` holds and is empty (`deployed_unservable`): `Scheme.commit` takes no
  domain, and a deployed root is bound to its salt, call and size.
* The check computes the salt where the deployed check reads the ticket's (`salt_declared`), and
  accepts whatever the draws over the bound; `num` sets the share published.

Parameter point (`point`): 44 tickets drawn. Accepted with no draw over the bound while the wrong tiles hold
at least a tenth of the tickets: at most 1/100 of the runs, and η sources for each first challenge. The lists draw 3,
at which the published share is about 78.5%, not a tenth (`epsilon_three`).

Do not conclude: that 1/100 is the error at SHA-512, where η is not bounded, or that tickets are
operations: a ticket is the weight a tile is drawn with. -/
