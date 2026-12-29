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
import constructions.PearlPlus.MatrixWords

/-! # Proof of useful work, by Pearl+

Start with `Common/Matmul.lean`. The dot product sets the arithmetic for each cell.
In `PearlPlus/Matmul.lean`, for A of shape m × k and B of shape k × n, `Modular.noisyMatmul`
returns the ordinary product and the noisy product. `noisyMatmul_tile` lets us compute
any output tile directly. In `MatrixWords.lean`, `Toy.forcedMatmul_words` proves that
both outputs agree with the toy scheme's words modulo 2^16. The numerical instances
for D1, FP8 and NVFP4 live in the Pearl evidence library. See the construction guide
for the reference proofs and separate build.

The declaration fixes the operand roots. Core's `Rounds.pouw` gives the first challenge,
receives a ticket committing the product digests, then gives the sample challenge.
The prover opens the selected input rows. The verifier recomputes the products.

`Witness.inputs` selects the rows in commitment order. `Useful.g` returns the useful result
and product words T. `Useful.leaves` identifies the digests of those words with the honest
commitment's leaves, including the zero placeholder on failure. From an accepted run,
`opened_holds` gives an equation for each drawn tile. `Tile.Holds.result` relates that
opening to the useful result and preserves the verifier's separate work-bound flag.

The toy and uniform schemes share one exact arithmetic law (`Toy.denoises`).
Apply `Useful.correct` to it for the useful result. The toy sampler satisfies the
range hypothesis of `complete` by `Toy.sampleBelow`.

In the numerical instances, `INT.reference` compares the useful result and every block
end with D1. `INT.correct` gives exact multiplication on signed 7-bit inputs for
k ≤ 2¹⁹ − 1. `FP8.reference` and `FP4.reference` relate the returned words to the
device definitions. `FP4.response_eq` keeps the same response under every application
conversion. In the deployed arithmetic,
`deployed_within` in `security/Proofs/Constructions/PearlPlus/Correct.lean` bounds the denoised
value on its stated range. The final BF16 unscale rounds again.

`matches_operands` concerns opened input bits across runs with fixed selection and wiring.
`saving_operands` applies Core's `Complexity.subtract` when those bits are novel. A match
for T itself would need a separate argument about the prover's hash queries.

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
* `holds_binds` compares two valid openings of one tile under one ticket. Either they
  show the same rows or `findBreak` returns a collision between their commitments
  (`findBreak_mem` in `Breaks.lean`). The examples `Collide.same_none` and
  `Collide.differ_collides` exercise both cases.
* `headline` fixes one prover and counts runs over the listed first challenges and sample
  sources. Fix a first challenge. A tile is wrong if no listed sample gives an accepted run
  that opens it correctly within the inert-work bound (`OpenedTile.holds`). Different tiles
  can use different samples. In a particular run, x counts draws over that work bound.
  The theorem bounds accepted runs in which wrong tiles hold at least `num x / den` of the
  tickets. The bound is `cap`/den^t of all runs plus η sources per first challenge.
  It assumes the draws are within η of uniform (`Within`) and a counting bound (`small`)
  on the sequences with at most x hits (`miss`). It requires no binding assumption.
* `satisfiable`: every hypothesis of `point` holds at once, 44 draws, η = 0, with one accepted run of the honest
  prover, at a scheme whose sample is the source's digits and whose hash is a toy
  (`digits_within`, `direct`, `within_digits`: the digits are uniform).
* `complete`. ONE execution of the honest prover: accepted for every servable work
  (`Servable`) at every scheme whose sample draws below the total (`SampleBelow`).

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
