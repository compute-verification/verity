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
* `equation_binds`: two openings agree or a `Break` of the commitment is returned.
* `sound`, the headline. COUNT over both challenges, any ONE prover: the runs accepted while the
  wrong tiles hold at least num x / den of the tickets, x the run's draws over the bound, are at
  most `cap`/den^t of the runs and η sources for each first challenge. Idealized primitive:
  `S.sample` within η of uniform (`Within`). No break and no other hypothesis. `sound_tenth`: at 44
  draws and one tenth, 1/100 and η.
* `within_digits` (`Uniform.lean`): `Within` at η = 0 holds of the source's t digits in base W
  over the W^t sources below W^t, so `within` at η = 0 is not empty. `Direct`, the lowest digit
  first, is not proved.
* `Open.lean`: `SampleUniform` (η = 0), `Direct`, and the reductions of a `Break` and of a shared
  salt to a collision of the hash (proved of the toy scheme).

## (iii) The deployed check (`security/Proofs/Constructions/Pouw/Refines*.lean`)

* `deployed width t`: every field the deployed function, the sample included (`drawSample`: the
  deployed `drawKey` on the run's commitment, then its streams; a tile's tickets the deployed
  `tickets` of the run). The run's passes are one ticket, their calls in order; its root word
  carries the run's commitment, which the deployed sample is keyed on, and each pass's transcript
  root and count (`runRoot`); a tile's place names its pass and id (`slot`).
* `refines_tile`: the deployed tile check's meaning gives `Equation`. `drawn_of_run`: the library
  draws the tiles the deployed plan opened. `refines_declared`: an accepted deployed run of any
  number of retained passes on a version-2 record is accepted by `checks` on the words read from
  it, or one of three collisions (coin on a pass, salt or fold on a pair of passes) is returned;
  no hypothesis on the deployed code.
* `refines_excluded`, `refines_declared_excluded` (`RefinesForced.lean`): at every exclusion tile
  of every pass, which the deployed plan opens whatever the sample, `Equation` holds on the opening
  the run sent. `checks` opens only the sampled tiles, so it has no room for them.
* `converse_tile` (`RefinesConverse.lean`): where a call commits no y, `Equation` within its bound
  at `deployed` gives the deployed `TileEquation` on the opening read back. `converse_fails_y`: where
  a call commits y, openings with the same library words differ in the deployed verdict.
* `deployed_honestRunAccepted` (`RefinesHonest.lean`): `honestRunAccepted` at `deployed` with any
  `commit` and `path` (its sample draws below the total, `deployed_sampleBelow`). It says nothing
  yet: `deployed_unservable`, no work is `Servable` there, since `Servable.opens` asks for every
  domain and the deployed check opens under its three trees' only.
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

* Committed outputs y are outside `refines_declared`: `Opening` has no y rows and `Equation` reads
  no fourth tree. The exclusion tiles are in `Equation`, not in `checks`. The converse is of one
  tile only: `within` is false both over the bound and where the bound check errs, and a run's
  deployed check reads loading and records that `checks` does not.
* The sample is idealized: η bounds nothing for SHA-512; `η = sources` always holds and says nothing.
* `deployed_sound` counts library strategies on the library's wire; that the deployed prover's runs
  are such runs is not stated, and the refinement is on words, not on the wire's bits.
* That the salted products are jointly hard, and that the opened values were computed before the
  sample, are not claimed: they are Core's questions. `HonestRunAccepted` at `deployed` holds
  and is vacuous (`deployed_unservable`): `Scheme.commit` takes no domain, and the deployed `hm96`
  root of a call's rows is bound to its salt, index and size. The deployed honest run is the
  executable `pearl-prove`'s. -/
