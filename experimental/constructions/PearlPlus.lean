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
import constructions.PearlPlus.Uniform

/-! # Proof of useful work, by Pearl+

The prover commits salted matrix products in tiles. The verifier draws tiles by their tickets and
recomputes them. The graph is Core's `Rounds.pouw` (`Protocol.lean`: `graph`): the declaration, the
salt's challenge, the ticket, the sample's challenge, the openings, the check. The primitives are the
fields of `Scheme`, and no law is assumed of any.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the declaration (the roots of the fixed operands), the primitives, the prover.
* Before the second: the salt, which the check computes from the first challenge and the declaration,
  and the ticket: the calls, their roots, the tiles, their tickets (`ticket_fixed`: any prover, no
  assumption). So the wrong tiles are fixed too (`Opened`, `wrong`).

Still the prover's choice:
* After the first challenge: the ticket, so the number and the sizes of the calls.
* After the second: the openings of the drawn tiles, rows and blinds.

## (ii) What acceptance establishes

* `verdict_eq`, `accepted`. ONE execution, any prover. No assumption. Each drawn tile satisfies its
  `Equation` on an opening the prover sent. Nothing is said of a tile not drawn.
* `equation_binds`. ONE pair of openings. Break returned: they show the same rows, or the commitment
  opens one position to two values (`Break`).
* `sound`, the headline. COUNT, any ONE prover. Counted over: every listed first challenge and every
  listed sample source. A tile is wrong when the prover opens it correctly at no source. Let x be the
  run's draws found over the inert-work bound. The runs accepted while the wrong tiles hold at least
  `num x / den` of the tickets are at most `cap`/den^t of the runs, and η sources for each first
  challenge.
  - Primitive idealized: the sample (`S.sample`), within η of uniform over t tickets (`Within`).
  - No break and no other hypothesis: the commitment need not bind for this count.
* `honestRunAccepted`. ONE execution of the honest prover: accepted, for every servable work
  (`Servable`) at every scheme whose sample draws below the total (`SampleBelow`).

Not established:
* A bound on η for SHA-512. `SampleUniform` (η = 0) is a `Prop` still to be proved, and exact of no
  hash; η = the number of sources always holds and says nothing (`within_all`).
* That a break is a collision of the hash (`BreakCollides`, `SaltCollides`: proved of the toy scheme).
* That the salted products are jointly hard, or that the opened values were computed before the
  sample: both are Core's questions.

## (iii) How Verity uses it

`accounting_spot` is the hypothesis `spot` of Core's `Verity.Compute.accounting`, at each first
challenge. First missing hypotheses: its `full` and `pouw`, which need the equations read as gates of
a circuit.

The deployed check (`security/Proofs/Constructions/Pouw`):
* `refines_declared`. ONE execution, no assumption: an accepted run of one retained pass on a
  version-2 record is accepted by `checks` on the words read from it, or one of three collisions
  (coin, salt, fold) is returned.
* `deployed_sound`: `sound` at the deployed primitives (`deployed`), beside `refines_declared`.
* Missing: a theorem that makes a deployed prover a prover of `graph`; several passes, exclusion
  tiles and committed outputs; the converse; the honest run at `deployed`.
* Two differences. The check computes the salt, where the deployed check reads the one the ticket
  states (`AcceptedRun.salt_declared` ties them). The check accepts whatever the number of draws over
  the bound, and `num` sets the share published.

Parameter point (`sound_tenth`): 44 tickets drawn. Runs accepted with no draw over the bound while the
wrong tiles hold at least a tenth of the tickets: at most 1/100 of the runs, and η sources for each
first challenge.

Do not conclude: that 1/100 is the error at SHA-512, where η is not bounded, or that tickets are
operations: a ticket is the weight a tile is drawn with. -/
