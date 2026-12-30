module

public import Proofs.Constructions.PearlPlus.General
public import Proofs.Constructions.PearlPlus.Open

/-!
# PoUW: what ties the deployed Pearl+ check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PearlPlus.lean`. This folder
holds what reads the deployed check (`PouwVerifier.PearlPlus.check`):

* `Refines.lean`: the deployed check refines the library's (`refines_tile`, `refines`, `refines_declared`), and
  `RefinesProver.lean` counts a prover's runs through it.
* What `Refines.lean` reads: `Relation`, `Sound` and `Sound/`, `Extract` and `Declared` take an
  accept of the deployed bytes to tile equations, salts and declared operands; `Coins` and `Graph` are its run as Core's
  graph; `Published`, `TicketProver`, `Salt`, `Passes` and `General` carry that to a prover's runs over both challenges.
* `sampleWithin_one`: the premise on the sample, `SampleWithin`, holds at η = 1, where the bounds on it say nothing.
  No smaller η is proved.
* `Correct.lean`: the useful output read off a deployed tile is within a bound of the plain product.
* `Prove.lean`, `Prove/`: the honest prover, compiled as `pearl-prove`, whose run the deployed check accepts.

`Refines`, `Correct` and `Prove/` are roots of their own.

What acceptance of the deployed check establishes, for any prover. The first three take `OneOperand` (each fixed operand
has one root and one size over the run's passes); `answer_good`, `sound_tied` and `sound_play_joint` take a run that is
no test instance. "Good" is said at the values that all of the prover's accepted answers show, and a collision is of
messages hashed in checking them, on one sample or on two (`Rewound`).

* `answer_good`, ONE accepted answer: each requested tile with a ticket is good, or over its inert-work bound, or two of
  the prover's openings collide.
* `published_answers`: the published number exceeds 1 - 1/400 of the good tiles' multiply-accumulates (`CreditClaim`)
  with probability at most `DELTA`, 1/100, or two of the prover's answers collide. The probability is over uniform
  tickets, not over the SHA-512 sample. A test instance is credited nothing.
* `sound_tied`: at every first challenge where the prover has an accepted run, the tiles that are not good, at the salt
  the challenge gives, hold more than the published ε of the tickets with probability at most `DELTA`, over uniform
  tickets, or a collision.
* `sound_play_joint_declared`: over both challenges, an accepted run with no collision leaves the tiles that are not good
  more than the published ε with probability at most `DELTA` + `η`, at the salt the declaration and the first challenge
  fix, on a version-2 record; `sound_play_joint` is the same at the run's own salt, on `OneOperand`. Primitive
  idealized: the SHA-512 sample, within `η` of uniform (`SampleWithin`). That, and tickets with weight, are conditions
  inside the event: a run at which they fail is not counted.
* `runs_of_verdict`: an accept of Core's graph against any prover is one of the runs these speak of.
* `AcceptedRun.oneOperand`: a version-2 record gives `OneOperand`.
* `salt_of_declaration`: two accepted runs on one version-2 record and one first challenge have one salt, or a collision.

Open: completeness, `AdmissibleForms` and `HonestRunAccepted` (`Open.lean`).

What the deployed check does not establish:

* `converse_fails_y`: where a call commits its outputs y, the deployed equation refuses an opening whose y rows do not
  open, which the library's words of the opening do not show (`openingOf_y`).
* `epsilon_three`: at the lists' three samples the published ε is about 78.5%.
-/

@[expose] public section
