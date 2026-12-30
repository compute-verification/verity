import constructions.FlockTyped.Session
import constructions.FlockTyped.Masked
import constructions.FlockTyped.OpeningProver
import constructions.FlockTyped.Hidden
import constructions.FlockTyped.OpeningHidden
import constructions.FlockTyped.OpeningHiddenProver
import constructions.FlockTyped.Pads
import constructions.FlockTyped.Inner
import constructions.FlockTyped.MaskedFront
import constructions.FlockTyped.MaskedRepetition
import constructions.FlockTyped.MaskedSession
import constructions.FlockTyped.OpeningTables
import constructions.FlockTyped.RingSwitchTables
import constructions.FlockTyped.SessionTables
import constructions.FlockTyped.MaskedTables
import constructions.FlockTyped.Statement
import constructions.FlockTyped.Conversation
import constructions.FlockTyped.Digests
import constructions.FlockTyped.MaskedConversation

/-! # Flock and masked Flock, as ordinary functions

An argument of knowledge for Core's circuit statements: a circuit with commitments to chosen tuples of its wires
(`CircuitStatement`; `DecidedStatement` adds a decision of which gates it claims). The prover holds an `Opening`, one
assignment of the wires and the commitments' blinds, that satisfies `Relation`. The verifier computes `constraints`
from the statement, the prover a table of bits from its opening (`encode`), and a table satisfies the constraints
exactly where it encodes an opening (`encode_correct`, `decode_correct`; `Statement.lean`).

`session` is the honest prover and `flock` the verifier's check (`Session.lean`). The prover commits to the table; the
verifier draws two link points; two repetitions follow on that one commitment, each of four phases (`zerocheck`,
`lincheck`, `ringSwitch`, `opening`), and the openings of both come after the last coin. A phase is one computation,
which returns what the next phase needs and its response, and one check of a response, which returns the claim after
it and the equations owed (`repetition`, `checkRepetition`, `equations`). Masked Flock (`maskedSession`,
`maskedFlock`; `MaskedSession.lean`) runs the first three phases behind pads, a masked opening (`hiddenOpening`,
`checkHidden`) and an inner argument for the equations the pads hide (`innerProof`, `checkInner`).

In Core's design. Computation: none: a base argument about a declared circuit, whose opening the prover holds.
Construction: none of its own and no useful output; its correctness laws are `session_correct` and
`masked_session_correct`, the check accepts the honest session. Response: the table's commitment, each phase's
replies, and after the last coin the openings: at each level a root, samples and the opened rows with their paths.
Handoff: not applicable: what SPOT's interface to a base argument reads is knowledge soundness, stated here as
`KnowledgeSoundness` and not yet proved of `flock`. Program form: every phase, `session` and `flock` are plain Lean
functions, and where one runs from a table the table is proved equal to the function (`Memo.lean`). The order of
the turns is `conversation` (masked: `maskedConversation`), a chain of Common's turns on Core's execution: each
message one value of the response, each draw one group of the coins, the verdict `flock` on what is read back.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the statement, a Lean parameter no message carries, which fixes every size (`constraints`).
* Before the link points: the commitment to the table (`commitment`), computed from the opening and the tape alone.
* Before each draw: every message before it. `messages_of_coinsBefore`, for any prover of `conversation`: coins
  that agree before a move give the same messages before it. `session_causal`: the honest session's messages, turn
  by turn, are fixed by the coins before them.

Still the prover's choice: the opening, and the tape: the salts of the leaves, and in masked Flock the pads and the
filling of the mask slot (`MaskedTape`).

## (ii) What acceptance establishes

* `session_correct`, `masked_session_correct`. ONE execution, the honest prover: `flock` accepts `session`'s
  response for a table of 2^22 to 2^35 bits, a tape that holds the salts, coins of the schedule's lengths and no
  drawn outer coordinate of a zerocheck equal to 1; `maskedFlock` accepts every session `maskedSession` sends, for
  a table from 2^25 bits with an unread mask slot and coins of the deployed lengths. No assumption.
* `statement_complete`, `masked_statement_complete`. COUNT over every tape and every coin tuple of the schedule's
  lengths (`uniformDraws`, `maskedUniformDraws`) at the deployed field, the honest prover, any statement and any
  opening that satisfies `Relation`: the draws on which the check refuses are at most the draws' number over 2^122,
  for a table of 2^22 bits (masked: 2^25) to 2^35. No assumption; what is asked is decidable: the table's size in
  that range and, masked, tapes that hold the salts.
* `run_law`, `honest_law`. ONE execution of `conversation`, on codecs that read back what they write (`Codecs`) and
  coins of the schedule's lengths: any prover's run is accepted exactly where every message comes, the response
  reads and `flock` accepts it; the honest prover's response is `session`'s (tables of 2^22 to 2^35 bits). No
  assumption.
* `conversation_complete`, `Deployed.conversation_statement_complete`. COUNT: the completeness above, of the honest
  prover's run of `conversation`, over the same draws with the same error.
* `verifyBytes_iff`. ONE execution: on every record text and proof files the check read from the wire's bytes,
  `verifyBytes`, accepts exactly when the deployed verifier `Flock.verify` does, at a statement under hm96 with
  SHA-512 that retains its rounds and whose ranges fit their slots. Checks on the statement; no assumption.
* `typed_sound_of_setting_play`, `typed_knowledge_sound_of_setting_play`, `typed_complete_of_fitted_play`.
  PROBABILITY over the verifier's live coins, any prover: the headlines of `constructions/Flock` with this library's
  `verify` deciding, on that library's graph. Errors, hypotheses and the break returned are that entry's.
* `maskedVerifyBytes_iff`. ONE execution: `maskedVerifyBytes` accepts exactly the bytes the deployed masked verifier
  `Flock.Zk.verify` accepts, at such a statement with narrow leaves. Checks on the statement; no assumption.
* `masked_sound_of_setting_play`, `masked_knowledge_sound_of_setting_play`, `masked_complete_of_fitted_play`,
  `masked_shvzk_of_fitted_play`. PROBABILITY over the verifier's live coins: the masked headlines of
  `constructions/Flock` with this library's masked `verify` deciding, on that library's graph; the last is for an
  honest verifier and assumes the leaf hash hides. Errors and hypotheses are that entry's.
* `rounds_sound`, with `lincheck_rounds_sound` and `zerocheck_rounds_sound`. COUNT over the n coins of a sumcheck's
  rounds, any messages that read only the coins before them: a wrong claim is right after the rounds on at most
  2n of every |E| coin tuples, |E| the field's size. No assumption.

Not established: knowledge soundness of `flock` and zero knowledge of `maskedFlock`: `KnowledgeSoundness` and
`Simulation` are statements, proved of no run of this library's `conversation`; a law for the honest run of
`maskedConversation`, whose prover as defined here decides to stop from coins drawn after messages it has sent; any
bound on the prover's time.

## (iii) How Verity uses it

Nothing of Verity's reads this library yet: SPOT's base argument is `constructions/Flock`. The first missing
hypothesis is `KnowledgeSoundness` of `flock` on the run of any prover, with an extractor that returns an `Opening`
of the circuit statement.

The deployed check: `Flock.verify`, which `verifyBytes` equals (`verifyBytes_iff`); masked, `Flock.Zk.verify`, which
`maskedVerifyBytes` equals (`maskedVerifyBytes_iff`).

Parameter point: tables of 2^22 to 2^35 bits; two repetitions; a field of 2^128 elements; leaves with 1536 salt bits
under SHA-512. `Example/Toy.lean` is a seven-gate statement, and
`security/Proofs/Constructions/FlockTyped/Example/run.sh` runs `session` and `flock` on it at 2^22 bits.

Do not conclude: that masked Flock hides its opening from a verifier that chooses its coins, which no theorem here
says; that the example's commitment binds, since it is a toy; or that this prover is fast: it is the definition of
the honest messages. -/
