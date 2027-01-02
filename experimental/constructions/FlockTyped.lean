module

public import constructions.FlockTyped.ReplyChecks
public import constructions.FlockTyped.Session
public import constructions.FlockTyped.LinkProgram
public import constructions.FlockTyped.LincheckChecked
public import constructions.FlockTyped.BitChannel
public import constructions.FlockTyped.ZerocheckResult
public import constructions.FlockTyped.RingSwitchChecked
public import constructions.FlockTyped.Compile
public import constructions.FlockTyped.MaskedIOP
public import constructions.FlockTyped.Polynomial
public import constructions.FlockTyped.Authentication
public import constructions.FlockTyped.Read
public import constructions.FlockTyped.OpeningProgram
public import constructions.FlockTyped.OpeningAddress
public import constructions.FlockTyped.EncodingProgram
public import constructions.FlockTyped.Masked
public import constructions.FlockTyped.OpeningProver
public import constructions.FlockTyped.Hidden
public import constructions.FlockTyped.OpeningHidden
public import constructions.FlockTyped.OpeningHiddenProver
public import constructions.FlockTyped.Pads
public import constructions.FlockTyped.Inner
public import constructions.FlockTyped.MaskedFront
public import constructions.FlockTyped.MaskedRepetition
public import constructions.FlockTyped.MaskedSession
public import constructions.FlockTyped.Simulator
public import constructions.FlockTyped.RingSwitchTables
public import constructions.FlockTyped.Statement
public import constructions.FlockTyped.Conversation
public import constructions.FlockTyped.Channel
public import constructions.FlockTyped.FieldMessages
public import constructions.FlockTyped.FrameSizes
public import constructions.FlockTyped.Request
public import constructions.FlockTyped.OpeningPhase
public import constructions.FlockTyped.Digests
public import constructions.FlockTyped.MaskedConversation
public import constructions.FlockTyped.Frame

/-! # Flock and masked Flock, as ordinary functions

An argument for Core's circuit statements: a circuit with commitments to chosen tuples of its wires
(`CircuitStatement`; `DecidedStatement` adds a decision of which gates it claims). The prover holds an `Opening`, one
assignment of the wires and the commitments' blinds, that satisfies `Relation`. The verifier computes `constraints`
from the statement, the prover a table of bits from its opening (`encode`): the table of an opening that satisfies
`Relation` satisfies the constraints, and a table that satisfies them decodes to such an opening (`encode_correct`,
`decode_correct`; `Statement.lean`).

Before authentication, `IOP.prove` publishes codewords and `IOP.accepts` reads their queried rows.
`IOP.accepts_authenticated` proves that replacing reads by honest Merkle openings preserves the decision.
`IOP.compile_prove` identifies the resulting wire messages with the optimized prover's entire typed response.
For masked Flock, `IOP.publish_hiddenTable` and `IOP.compile_openHidden` give the corresponding
equalities for the initial tree and each masked opening. `IOP.compilePads_eq` covers the separate
pad root and the ordered column answers. `IOP.compile_proveMasked` combines them for the entire
optional response. The tables and pads are private prover state. Only the compiled response is sent.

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
stated here as `KnowledgeSoundness` and composed for any prover's run from counts, each proved
(`conversation_knowledge_sound`), with an extractor that searches every table. Program form: every phase, `session`
and `flock` are plain Lean functions, and where one runs from a table the table is proved equal to the function
(`Memo.lean`; the verifiers' entries, `verifyTables_eq` and `maskedVerifyTables_eq`). The order of the turns is
`conversation` (masked: `maskedConversation`), a chain of Common's turns on Core's execution: each message one value
of the response, each draw one group of the coins, the verdict `flock` on what is read back. In each mode the
session's messages and draws are one value (`sessionPhase`, `maskedSessionPhase`; `Phase`, format and order alone),
and its turns, the messages of a response, the draws of the coins and both readers are read off it: a message is
changed in one place.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the first: the statement, a Lean parameter no message carries, which fixes every size (`constraints`).
* Before the link points: the commitment to the table (`commitment`), computed from the opening and the tape alone.
* Before each draw: every message before it. `messages_of_coinsBefore`, for any prover of `conversation`: coins that
  agree before a move give the same messages before it. `session_causal`, on codecs that read back what they write and
  coins of the schedule's lengths: the honest session's messages, turn by turn, are fixed by the coins before them.

Still the prover's choice: every later message, given all it has seen. The honest prover chooses only the opening and
the tape: the salts of the leaves, and in masked Flock the pads, level 0's blinds and the filling of the mask slot
(`MaskedTape`). The masked honest prover stops, sending no more, where the mask slot's rank test fails or a repetition
stops (`MaskedSessionCoins.stops`), each test on the coins drawn by then (`stops_staged`).

## (ii) What acceptance establishes

* `session_correct`, `masked_session_correct`, `masked_session_answers`. ONE execution, the honest prover: `flock`
  accepts `session`'s response for a table of 2^22 to 2^35 bits that satisfies the constraints, a tape that holds the
  salts, coins of the schedule's lengths and no drawn outer coordinate of a zerocheck equal to 1; `maskedFlock`
  accepts every session `maskedSession` sends, for such a table from 2^25 bits with an unread mask slot, a tape that
  holds the salts, pads whose salts have the leaves' number of bits (`Pads.Salted`) and coins of the deployed lengths,
  and `maskedSession` sends one at every such coins that do not stop the prover. No assumption.
* `statement_complete`, `masked_statement_complete`. COUNT over the uniform draws at the deployed field
  (`uniformDraws`: every tape and every coin tuple of the schedule's lengths; masked, `maskedUniformDraws`: every coin
  tuple and any given tapes that hold the salts, `MaskedTape.Holds`, of which one exists at every size,
  `maskedTape_holds`), the honest prover, any statement whose commitment has a `CommitmentCircuit`, a circuit proved
  to compute it, and any opening that satisfies `Relation`: the draws on which the check refuses are at most the
  draws' number over 2^122, for a table of 2^22 to 2^35 bits; masked, for a table of 2^25 to 2^35 bits, mask slot
  included, the draws on which the check refuses or the prover stops are at most that number plus the draws at which
  the mask slot's rank test fails (`RankFails`). `Deployed.rankFails_count` bounds those, for a table of 2^m bits and
  a mask slot that is aligned, of at least 2^13 bits, inside its block and of at least 1024 words: at most 4·m of
  every 2^128 draws. `Deployed.masked_statement_complete_closed` is the masked statement with that bound in it, an
  error of 2^-122 + 4·m·2^-128 of the draws, for a statement whose mask slot has at least 1024 words; the slot's other
  three conditions hold of every statement's. No assumption; the sizes asked are decidable.
* `verdictAt_iff` and `maskedVerdictAt_iff` characterize a positive verdict for any prover.
  With `Codecs` and challenges of the prescribed lengths, the verifier must receive every message,
  parse the response and pass the corresponding check. These conditions also suffice.
  `response_honest` recovers the plain session. `maskedRunResponse_honest` recovers the masked response
  except when the challenges stop the prover, in which case it returns none.
* `conversation_complete`, `Deployed.conversation_statement_complete`; masked, `masked_conversation_complete`,
  `Deployed.masked_conversation_statement_complete`. COUNT: the completeness of `flock` and of `maskedFlock` above, of
  the honest prover's run of the conversation on such codecs, over the same draws with the same errors;
  `Deployed.masked_conversation_statement_complete_closed` is the masked one with the closed error.
  `Deployed.deployed_codecs` is such codecs, a number as its 128 bits and a digest of 64 bytes as its 512, at which
  `Deployed.conversation_statement_complete_deployed` is the unmasked statement with no codec left to choose. Its
  digests are vectors of 64 bytes, not the deployed verifier's byte arrays, and its hashes any functions.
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
* `masked_flock_simulation`, `Deployed.masked_flock_simulation`, with `masked_flock_zk`. PROBABILITY over the honest
  prover's tape, uniform over its window (`Window`), at any fixed coins of the deployed lengths, for an honest
  verifier: `Simulation`, Core's `SHVZK`, holds of `maskedSession`. What the session sends, at an opening that
  satisfies `Relation`, and what the simulator `simulated` makes from the statement and the coins with no opening are
  within `simulationError` in statistical distance (`StatClose`), one error for all coins: 2·δ for each leaf that can
  stay unopened, at the deployed parameters 2·(2^40 + 2·2^13)·δ. Primitive idealized: the leaf hash hides its content
  up to δ a leaf (`LeafHides`); it holds of a constant hash (`leafHides_const`), and of no hash that also binds is it
  proved. Checks on the parameters: the codes separate their positions (`CodesSeparate`) proved at the deployed ones
  (`Deployed.codesSeparate`), and the encoded table of an opening satisfies the constraints, proved of the statement
  map (`encode_correct`). A check on the statement: `Covered` (regions of whole words, an aligned mask slot they do
  not read, a table of 2^25 to 2^35 bits), which holds of one (`covered_witness`).
* `conversation_sound_exhaustive_run`, `Deployed.conversation_sound_exhaustive_deployed`,
  `Deployed.knowledge_sound_deployed`. COUNT over the link points, both repetitions' coins and the extractor's seeds
  (`seededDraws`), any prover of `conversation`, at the deployed field and a table of 2^22 to 2^35 bits: the draws on
  which `flock` accepts and the extractor, which searches every table (`searchDecoder`), finds no opening of the
  circuit statement are at most `Errors.bound` at the deployed counts (`Deployed.errors`: the link's, the front's and
  the opening's, `openingBound` at the radius `Deployed.radAt` and the list size `Deployed.listAt`), plus the draws on
  which the run is broken, unbound or lost (`Broken`, `Unbound`, `Lost`). A check on the statement: its block has at
  most 2^35 bits; the number of tables near a word is `Deployed.listSize`'s. No assumption. Each of the three events
  is bounded for any prover (`conversation_knowledge_sound_bounded`, and at the deployed parameters
  `Deployed.knowledge_sound_deployed`): the broken draws by the pairs of runs that collide at level 0
  (`broken_pairs`), the lost ones by a share 2^d₀/(e·reruns) (`extraction`), small only when the reruns outnumber
  level 0's positions, and the unbound ones by `unboundBound` (`unbound_count`, `conversation_unbound_share`): at each
  level above 0, the square root of the product of the prefixes' number, the positions, the queries and the pairs of
  runs on one prefix that collide. `Errors.bound` at the deployed counts is at most 2^-200 of the draws (`Numbers`,
  proved: `Deployed.errors_small`) at a statement of at most 2^10 ports, a second check on the statement. So
  `Deployed.knowledge_sound_deployed` has no hypothesis but the two checks and at least one rerun: the accepted draws
  with no extracted opening are at most 2^-200 of the draws plus the three events' bounds. The extractor's time is not
  bounded.
* `Deployed.bytes_knowledge_sound`, with `Deployed.constraintsOf_stmtOut`. COUNT: `Deployed.knowledge_sound_deployed`,
  its draws, its relation and its bound, at the deployed hashes (hm96's node and leaf under SHA-512, 1536 salt bits),
  with a run accepted where the deployed verifier `Flock.verify` accepts files that hold its coins and its response
  (`Deployed.BytesAccept`). The deployed statement is the circuit statement's constraints written out
  (`Deployed.stmtOut`), whose typed constraints are those constraints again (`constraintsOf_stmtOut`, of any
  constraints). The same two checks on the statement and at least one rerun; no assumption. No circuit file sets up
  that deployed statement, the provers are those of `conversation`, and no file is proved to be accepted.
* `rounds_sound`, with `lincheck_rounds_sound` and `zerocheck_rounds_sound`. COUNT over the n coins of a sumcheck's
  rounds, any messages that read only the coins before them: a wrong claim is right after the rounds on at most b·n of
  every |E| coin tuples, |E| the number of elements drawn from and b the coins at which one round moves two different
  claims to the same one. b = 2 for the lincheck and, where no outer coordinate is 1, for the zerocheck, in
  characteristic 2. No assumption.

Not established: knowledge soundness of `flock` with an efficient extractor. `conversation_knowledge_sound` composes
`KnowledgeSoundness` on the run of any prover of `conversation` from counts, each proved for any prover: the front's
(`front_sound`, from checks on the parameters and distinct elements to draw from; `conversation_knowledge_sound_front`
is the composition with it discharged), the link points' (`link_sound`), the opening's (`opening_sound_run`: the six
counts `opening_sound` composes, at any prover's run, from the number of tables near a word, `ListSize`, and the lane
coins' fold, `LanesFold`, both proved at the deployed code, `Deployed.listSize` and `Deployed.lanesFold_deployed`),
the extractor's reruns (`extraction`), the tree's binding as broken pairs (`merkle_binding`, `broken_pairs`). A
decoder that searches every table lists every table within the radius (`searchDecoder`, `searchDecoder_complete`), and
`conversation_sound_exhaustive` is the composition at it: its extractor's time is not bounded, so it is not knowledge
soundness with an efficient extractor, which needs an efficient list decoder for the code. Nor a bound that is small
without it: the lost draws' share is small only when the reruns outnumber level 0's positions, and the broken and
unbound draws are bounded by counts of colliding pairs of runs, not by a number.

For the masked bit protocol, `Deployed.maskedTape_knowledge_sound` bounds knowledge error in terms
of recovery and collision events. The extractor's running time remains open. `Deployed.checked_simulated`
covers adaptive verifiers with commitments to their challenges. It assumes hiding, a binding bound,
restart access, a public dummy opening and the stated resource and error bounds. See the endpoint
results in `FlockTyped/INTERFACE.md` for how the bit protocol differs from the deployed byte format.

Open deployment questions include whether every prover on the deployed wire gives a prover of
`conversation` with the same behavior. Other open items include
completeness on the wire's bytes at a circuit statement (codecs at the deployed verifier's own digests, and a file the
deployed verifier accepts); a `CommitmentCircuit` for the deployed commitment (the example's is of a toy); a circuit
file that sets up `Deployed.stmtOut`'s statement: for the deployed circuit files' own statements the join is
`typed_knowledge_sound_of_setting_play`, with the errors of `constructions/Flock`; any bound on the prover's or the
verifier's time.

## (iii) How Verity uses it

Nothing of Verity's reads this library yet: SPOT's base argument is `constructions/Flock`. The first missing piece is
an efficient list decoder (`ListComplete` at a decoder with a bound on its lists and on its cost); with it `flock` has
an efficient extractor that returns an `Opening` of the circuit statement.

The deployed check: `Flock.verify`, which `verifyBytes` equals (`verifyBytes_iff`); masked, `Flock.Zk.verify`, which
`maskedVerifyBytes` equals (`maskedVerifyBytes_iff`).

Parameter point: tables of 2^22 to 2^35 bits; two repetitions; a field of 2^128 elements; leaves with 1536 salt bits
under SHA-512. `Example/Toy.lean` is a seven-gate statement; `security/Proofs/Constructions/FlockTyped/Example/run.sh`
runs `session` and `flock` on it at 2^22 bits, and `security/Proofs/Constructions/FlockTyped/Example/converse.sh`
replays that session's messages turn by turn through `conversation`, which is the honest prover's run of it
(`Example.replay_honest`). `security/Proofs/Constructions/FlockTyped/Example/masked.sh` runs `maskedSession` and
`maskedFlock` on it at 2^25 bits, the smallest table masked completeness covers; it takes hours.

Do not conclude: that masked Flock hides its opening from a verifier that chooses its coins, which no theorem here
says; that the example's commitment binds, since it is a toy; or that this prover is fast: it is the definition of the
honest messages. -/

@[expose] public section
