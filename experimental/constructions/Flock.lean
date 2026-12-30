module

public import constructions.Flock.Rounds
public import constructions.Flock.Session
public import constructions.Flock.Masked
public import constructions.Flock.Statement
public import constructions.Flock.Spot
public import constructions.Flock.Binding
public import constructions.Flock.Challenge
public import constructions.Flock.Reading
public import constructions.Flock.Verifier.Decision
public import constructions.Flock.Verifier.MaskedEqual
public import constructions.Flock.Verifier.Work
public import constructions.Flock.Verifier.Surplus
public import constructions.Flock.Prover.SessionGraph

/-! # Flock and masked Flock

An interactive argument that one circuit is locally correct against commitments to its inputs and outputs.
Masked Flock is the same argument with its algebraic messages masked and the masks' consistency proved. The two
parties alternate (`Rounds.lean`: `conversation`), and the graph's last turn is the verifier's decision on every message
(`Session.lean`: `graphWith` at `Plain.ops` or `Masked.ops`). The programs are here, in namespace `Verity.Flock`.
They read the deployed verifier, so unlike the other nine they build with the proof package. The headlines are in
`security/Proofs/Constructions/Flock/`; the docstring of `security/Proofs/Constructions/Flock.lean` is the map: each
headline, its path, its hypotheses and what it does not show.

In Core's design. Computation: none: this is a base argument about a declared circuit (`Table.statement`), whose
witness the prover holds. Construction: none, and no y; the values are that witness and its commitment. Response:
the commitment, the replies of each round and two proof frames, which open the commitment at the queries. Handoff:
not applicable: knowledge soundness fills SPOT's interface to a base argument (`Argued`, by `Instance.argued`), and
`Reads` of Core's request is still to be proved. Program form: the verifier's decision is one dataflow program for
both modes (`Verifier/`: `plain_graph`, `masked_graph`), and the prover's session is one too (`Prover/`:
`plainSession_eval`, `maskedSession_eval`); the graph's other turns are plain Lean functions.

## (i) What the prover has to solve

Fixed before each challenge (`Schedule.turns`):
* Before the first: the `Setting`, a Lean parameter no message carries: the files, the sample, the statement and
  the schedule; and the prover's nonce, position 0.
* Before the link points: the commitment, position 2. Position 1 is the coin tree's root and key, drawn by the
  verifier; no check opens the coins against it, so it binds no later coin.
* Before each round's coins: every reply up to that round. A coin turn reads every message before it (`conversation`).

Still the prover's choice: each later reply, given all it has seen, and after the last coins the two proof frames.

## (ii) What acceptance establishes

The proofs are of Core's play of the graph (`playAtWith`). PROBABILITY is over the verifier's live coins.

* `sound_of_setting_play`, `knowledge_sound_of_setting_play`: Flock, any prover. On a statement with no witness, the
  chance that it is accepted; and that it is accepted while the extractor returns no witness. Error: `soundError`,
  `knowledgeError`. No assumption on the prover; checks on the files, and for knowledge `PlanAgrees`. Break returned:
  a SHA-512 collision, by named finders whose chance bounds each prover term (`soundError_le_found`).
* `sound_of_masked_setting_play`, `knowledge_sound_of_masked_setting_play`: the same for masked Flock, both at the
  error `Masked.knowledgeError`; the finders' bound is `Masked.knowledgeError_le_found`.
* `complete_of_fitted_play`, `complete_of_masked_fitted_play`: the honest prover is accepted but for
  `2 (m - 13) / 2^128`, and `δZk t` when masked, at checks on the files and an honest witness (`Traced t w`).
* `shvzk_of_masked_fitted_play`: ONE execution's view of masked Flock is within `2 · nPreZk t · δ` of a simulator's
  that is given the coins, an arbitrary table of bits and no witness. Primitive idealized: hm96 leaves hide
  (`Hm96Hiding`, error δ).
* `accepted_steps`. ONE execution of the dataflow program, either mode: an accepted decision runs a number of steps
  that the setup, the schedule and the record's sizes fix.

Not established: a number for every prover, since the error's terms are of the table game that prover induces
(`Numbers.lean` has numbers at m = 25 with SHA-512 idealized against the named finders, each at most κ, as
`sound_of_setting_play_25`); zero knowledge against a verifier that departs from the protocol; that the deployed
command runs these steps.

## (iii) How Verity uses it

Flock is the base argument of SPOT. `spot_flock_registered` (COUNT, any prover): sixteen registered blocks of two;
`rate_registered_25` is its share of the runs. Each still to be proved at a deployed table: `registered`, `same`,
`fixed`, `read₁`, `read₂`, `reads`. For masked Flock `Masked.Child.argued` fills the interface; nothing reads it yet.

The deployed check: the decision calls `Flock.verify`, or `Flock.Zk.verify` when masked, with the deployed refusals
(`Plain.verify_eq`), and `plain_decide` and `masked_decide` say the dataflow program is that decision.

Parameter point: m = 25 (`rate_registered_25`): `31/32 + knowledge25 κ b + β / runs`, with `β` not bounded.

Do not conclude: that Flock hides its witness, which is claimed of masked Flock alone; or a bound of one as
security, where the finders' chances are not bounded. -/

@[expose] public section
