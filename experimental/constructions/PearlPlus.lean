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

As a function (`Correct.lean`), a tile's operands x and the salt c go to g(x, c) = (f(x), T): `Useful.f` is
the useful output, the plain product, and T the salted product, whose digest the ticket commits. `Useful.correct`:
the first component of `Useful.g` is f(x) at every salt, ONE evaluation, under the one law `Useful.Denoises` at
equality. The law is exact for the toy and uniform schemes (`Toy.correct`, `Uniform.correct`); for the deployed scheme
it holds within the bound that `deployed_within` states (`security/Proofs/Constructions/Pouw/Correct.lean`), on its
range, because the served arithmetic rounds and the noise, so the rounding, moves with the salt.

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
  `Equation` on an opening the prover sent. Nothing is said of a tile not drawn.
* `equation_binds`. ONE pair of openings. Break returned: they show the same rows, or the finder
  `bindPair` returns the first row they open differently, a collision of the commitment
  (`Common.Opened`; `bindPair_mem`: of these openings). `Breaks.lean`, by evaluation: one opening twice
  returns none; 1 against 5 returns a collision.
* `headline`. COUNT, any ONE prover, over every listed first challenge and sample source. A
  tile is wrong when the prover opens it correctly at no source; x is the run's draws over the
  inert-work bound. The runs accepted while the wrong tiles hold at least `num x / den` of the tickets
  are at most `cap`/den^t of the runs, and η sources for each first challenge. Primitive idealized:
  the sample, within η of uniform over t tickets (`Within`). No break: the commitment need not bind.
* `satisfiable`: every hypothesis of `headline` holds at once, η = 0, with an accepted honest run
  (`digits_within`, `direct`, `within_digits`: the source's digits are uniform).
* `honestRunAccepted`. ONE execution of the honest prover: accepted for every servable work
  (`Servable`) at every scheme whose sample draws below the total (`SampleBelow`).

Not established: a bound on η for SHA-512 (η = 0 against every prover is false of every scheme,
`sample_not_uniform`; η = the number of sources says nothing, `within_all`); that a break is a
collision of the hash (`BreakCollides`, `SaltCollides`: reductions, proved of the toy scheme; under the
first, `equation_binds_hash` returns the hash's); that the salted
products are jointly hard, or that the opened values were computed before the sample (Core's).

## (iii) How Verity uses it

`accounting_spot` is the hypothesis `spot` of Core's `Verity.Compute.accounting` at each first
challenge; first missing: its `full` and `pouw`, the equations read as gates of a circuit.

First the input bits acceptance checks, in ONE execution: the opened rows of A and of B of each drawn tile, on
which its `Equation` holds (`tileCheck_opening`, `opened_equation`). `matches_operands` is the handoff in Core's
form, over a FAMILY of runs E of one prover: Core's `Matches` for `operands`, those bits. Across E the first
challenge and salt vary, and the sample may, subject to `selected` (`Selected`): each bit of a tile drawn in
every run of E and first drawn at one same draw, at a slot the wire covers. E holds accepted runs only
(`passes`, no assumption); refused and failed runs are outside it, and the theorem makes no probability claim.
The source is fixed by `wire`: each slot used read from one gate of the prover's trace throughout E, as Core's
`Materialized` (a restriction on what the prover computes); whether a prover's wiring varies with the execution
path is open. `selected` cannot include a tile whose first draw moves with the run (one slot then carries
different tiles), a tile not drawn (its rows are sent nowhere), nor the tile's own words: a recomputed product
or an authenticated digest alone gives no fixed product wire. That missing premise stays open.
`saving_operands` feeds the match to Core's `Complexity.subtract`, its `run`, `different` and `novel` taken
verbatim, for one family (savings for different families are not added); `novel` fails where the rows are the
prover's input X. `Toy.instance_matches`: two accepted honest runs, salts differing, tile 3 selected.
`refines_reference` (`security/Proofs/Constructions/Pouw/Reference.lean`): an accepted deployed run is Core's
reference `check` accepting with the run's plan, and every tile the library draws at `deployed` is one it requests.

The deployed check (`security/Proofs/Constructions/Pouw/Refines*.lean`), at `deployed`, every
primitive the deployed function:
* `refines_declared`. ONE execution, any prover, no assumption: an accepted run of any number of
  retained passes on a version-2 record is accepted by `checks` on its words, or a break of this run
  is returned: its salt coin's opening (`CoinBreak`), or a salt or a fold of two of its passes.
* `refines_excluded`: each exclusion tile satisfies `Equation`; `checks` has no room for it, and
  `Equation` none for committed outputs y. `converse_tile`: one tile without y, within its bound.
* `deployed_sound`: `headline` at `deployed`, beside `refines_declared`. `deployed_count`: the same count
  over the runs of any prover of the deployed graph, through the prover of the graph it induces (`lift`).
* `deployed_honestRunAccepted` holds and is empty (`deployed_unservable`): `Scheme.commit` takes no
  domain, and a deployed root is bound to its salt, call and size.
* The check computes the salt where the deployed check reads the ticket's (`salt_declared`), and
  accepts whatever the draws over the bound; `num` sets the share published.

Parameter point (`point`): 44 tickets drawn. Runs accepted with no draw over the bound while the
wrong tiles hold at least a tenth of the tickets: at most 1/100 of the runs, and η sources for each
first challenge.

Do not conclude: that 1/100 is the error at SHA-512, where η is not bounded, or that tickets are
operations: a ticket is the weight a tile is drawn with. -/
