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
import constructions.FlockTyped.Simulator
import constructions.FlockTyped.OpeningTables
import constructions.FlockTyped.RingSwitchTables
import constructions.FlockTyped.SessionTables
import constructions.FlockTyped.MaskedTables
import constructions.FlockTyped.Statement
import constructions.FlockTyped.Conversation
import constructions.FlockTyped.Digests
import constructions.FlockTyped.MaskedConversation

/-! # Flock and masked Flock, as ordinary functions

An argument for Core's circuit statements: a circuit with commitments to chosen tuples of its wires
(`CircuitStatement`; `DecidedStatement` adds a decision of which gates it claims). The prover holds an `Opening`, one
assignment of the wires and the commitments' blinds, that satisfies `Relation`. The verifier computes `constraints`
from the statement, the prover a table of bits from its opening (`encode`): the table of an opening that satisfies
`Relation` satisfies the constraints, and a table that satisfies them decodes to such an opening (`encode_correct`,
`decode_correct`; `Statement.lean`).

`session` is the honest prover and `flock` the verifier's check (`Session.lean`). The prover commits to the table; the
verifier draws two link points; two repetitions follow on that one commitment, each of four phases (`zerocheck`,
`lincheck`, `ringSwitch`, `opening`), and the openings of both come after the last coin. A phase is one computation,
which returns what the next phase needs and its response, and one check of a response, which returns the claim after
it and the equations owed (`repetition`, `checkRepetition`, `equations`). Masked Flock (`maskedSession`,
`maskedFlock`; `MaskedSession.lean`) runs the zerocheck and the lincheck behind pads, sends the ring switch's slices
as they are, and adds a masked opening (`hiddenOpening`, `checkHidden`) and an inner argument for the equations the
pads hide (`innerProof`, `checkInner`).

In Core's design. Computation: none: a base argument about a declared circuit, whose opening the prover holds.
Construction: none of its own and no useful output; its correctness laws are `session_correct` and
`masked_session_correct`, the check accepts the honest session. Response: the table's commitment, each phase's
replies, the opening's with each next level's cap and samples, and after the last coin the opened rows with their
salts and paths. Handoff: not applicable: what SPOT's interface to a base argument reads is knowledge soundness,
stated here as `KnowledgeSoundness` and composed for any prover's run from counts some of which are still to be proved
(`conversation_knowledge_sound`). Program form: every phase, `session` and `flock` are plain Lean functions, and where
one runs from a table the table is proved equal to the function (`Memo.lean`; the verifiers' entries,
`verifyTables_eq` and `maskedVerifyTables_eq`). The order of the turns is `conversation` (masked:
`maskedConversation`), a chain of Common's turns on Core's execution: each message one value of the response, each
draw one group of the coins, the verdict `flock` on what is read back.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the statement, a Lean parameter no message carries, which fixes every size (`constraints`).
* Before the link points: the commitment to the table (`commitment`), computed from the opening and the tape alone.
* Before each draw: every message before it. `messages_of_coinsBefore`, for any prover of `conversation`: coins that
  agree before a move give the same messages before it. `session_causal`, on codecs that read back what they write and
  coins of the schedule's lengths: the honest session's messages, turn by turn, are fixed by the coins before them.

Still the prover's choice: every later message, given all it has seen. The honest prover chooses only the opening and
the tape: the salts of the leaves, and in masked Flock the pads, level 0's blinds and the filling of the mask slot
(`MaskedTape`).

## (ii) What acceptance establishes

* `session_correct`, `masked_session_correct`. ONE execution, the honest prover: `flock` accepts `session`'s response
  for a table of 2^22 to 2^35 bits that satisfies the constraints, a tape that holds the salts, coins of the
  schedule's lengths and no drawn outer coordinate of a zerocheck equal to 1; `maskedFlock` accepts every session
  `maskedSession` sends, for such a table from 2^25 bits with an unread mask slot, a tape that holds the salts and
  coins of the deployed lengths. No assumption.
* `statement_complete`, `masked_statement_complete`. COUNT over the uniform draws at the deployed field
  (`uniformDraws`: every tape and every coin tuple of the schedule's lengths; masked, `maskedUniformDraws`: every coin
  tuple and any given tapes that hold the salts), the honest prover, any statement whose commitment has a
  `CommitmentCircuit`, a circuit proved to compute it, and any opening that satisfies `Relation`: the draws on which
  the check refuses, a masked draw at which the prover stops among them, are at most the draws' number over 2^122, for
  a table of 2^22 bits (masked: 2^25) to 2^35, mask slot included. No assumption; the sizes asked are decidable.
* `run_law`, `honest_law`. ONE execution of `conversation`, on codecs that read back what they write (`Codecs`) and
  coins of the schedule's lengths: any prover's run is accepted exactly where every message comes, the response reads
  and `flock` accepts it; the honest prover's response is `session`'s (tables of 2^22 to 2^35 bits). No assumption.
* `conversation_complete`, `Deployed.conversation_statement_complete`. COUNT: the completeness of `flock` above, of
  the honest prover's run of `conversation` on such codecs, over the same draws with the same error. Nothing of the
  kind for `maskedConversation`.
* `verifyBytes_iff`. ONE execution: on every record text and proof files the check read from the wire's bytes,
  `verifyBytes`, accepts exactly when the deployed verifier `Flock.verify` does, at a well-formed deployed statement
  (`StmtWF`, `RegionsWF`) under hm96 with SHA-512 that retains its rounds and whose ranges fit their slots. Checks on
  the statement; no assumption.
* `typed_sound_of_setting_play`, `typed_knowledge_sound_of_setting_play`, `typed_complete_of_fitted_play`. PROBABILITY
  over the verifier's live coins: the headlines of `constructions/Flock` with this library's `verify` deciding, on
  that library's graph: soundness and knowledge soundness for any prover, completeness for the honest prover. Errors,
  hypotheses and the break returned are that entry's.
* `maskedVerifyBytes_iff`. ONE execution: `maskedVerifyBytes` accepts exactly the bytes the deployed masked verifier
  `Flock.Zk.verify` accepts, at such a statement with narrow leaves. Checks on the statement; no assumption.
* `masked_sound_of_setting_play`, `masked_knowledge_sound_of_setting_play`, `masked_complete_of_fitted_play`,
  `masked_shvzk_of_fitted_play`. The masked headlines of `constructions/Flock` with this library's masked `verify`
  deciding, on that library's graph, at profiles with narrow leaves. The first three: PROBABILITY over the verifier's
  live coins. The last, for an honest verifier: at any fixed coins, PROBABILITY over the prover's tape; primitive
  idealized: hm96's leaves hide (`Hm96Hiding`, error δ). Errors and other hypotheses are that entry's.
* `rounds_sound`, with `lincheck_rounds_sound` and `zerocheck_rounds_sound`. COUNT over the n coins of a sumcheck's
  rounds, any messages that read only the coins before them: a wrong claim is right after the rounds on at most b·n of
  every |E| coin tuples, |E| the number of elements drawn from and b the coins at which one round moves two different
  claims to the same one. b = 2 for the lincheck and, where no outer coordinate is 1, for the zerocheck, in
  characteristic 2. No assumption.

Not established: knowledge soundness of `flock`. `conversation_knowledge_sound` composes `KnowledgeSoundness` on the
run of any prover of `conversation` from counts. Proved of them: the link points' (`link_sound`), the extractor's
reruns (`extraction`), the tree's binding as broken pairs (`merkle_binding`, `broken_pairs`). `Prop`s still to be
proved: the front's count at the run (`FrontSound`; its events are counted for messages that read only the coins
before them, `front_count`), the opening's (`OpeningSound`, which `opening_sound` composes from six counts, the last
level's proved, `lastLevel_zero`), and a list decoder for the code (`ListComplete`). Zero knowledge of `maskedFlock`:
`Simulation`, stated of `maskedSession`, which does not refuse at a deficient mask slot as the deployed prover does,
is proved of nothing; knowledge soundness of `maskedFlock` is not stated. Nor: a law for the honest run of
`maskedConversation`, whose prover as defined here decides to stop from coins drawn after messages it has sent, or
more for a prover that deviates in it than `masked_run_law` and `masked_session_order`; an instance of `Codecs`; a
`CommitmentCircuit` for the deployed commitment (the example's is of a toy); a theorem joining a circuit statement's
`constraints` to a deployed statement's, so the completeness above and `verifyBytes_iff` are about different
constraints; any bound on the prover's or the verifier's time.

## (iii) How Verity uses it

Nothing of Verity's reads this library yet: SPOT's base argument is `constructions/Flock`. The first missing
hypotheses are the counts `conversation_knowledge_sound` still takes as `Prop`s (`FrontSound`, `OpeningSound`,
`ListComplete`); with them `flock` has an extractor that returns an `Opening` of the circuit statement.

The deployed check: `Flock.verify`, which `verifyBytes` equals (`verifyBytes_iff`); masked, `Flock.Zk.verify`, which
`maskedVerifyBytes` equals (`maskedVerifyBytes_iff`).

Parameter point: tables of 2^22 to 2^35 bits; two repetitions; a field of 2^128 elements; leaves with 1536 salt bits
under SHA-512. `Example/Toy.lean` is a seven-gate statement, and
`security/Proofs/Constructions/FlockTyped/Example/run.sh` runs `session` and `flock` on it at 2^22 bits.

Do not conclude: that masked Flock hides its opening from a verifier that chooses its coins, which no theorem here
says; that the example's commitment binds, since it is a toy; or that this prover is fast: it is the definition of the
honest messages. -/
