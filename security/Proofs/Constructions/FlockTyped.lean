module

public import Proofs.Constructions.FlockTyped.BoundedPrivacy
public import Proofs.Constructions.FlockTyped.BytesKnowledgeSound
public import Proofs.Constructions.FlockTyped.ChallengeUniform
public import Proofs.Constructions.FlockTyped.ChallengeHistory
public import Proofs.Constructions.FlockTyped.ClaimTransfer
public import Proofs.Constructions.FlockTyped.Example.Replay
public import Proofs.Constructions.FlockTyped.FoldedSides
public import Proofs.Constructions.FlockTyped.LincheckBits
public import Proofs.Constructions.FlockTyped.MaskedTapeSecurity
public import Proofs.Constructions.FlockTyped.MaskedVerifyEqual
public import Proofs.Constructions.FlockTyped.MaskedVerifyReport
public import Proofs.Constructions.FlockTyped.ProjectedBound
public import Proofs.Constructions.FlockTyped.ProjectedDelivery
public import Proofs.Constructions.FlockTyped.RecordReplay
public import Proofs.Constructions.FlockTyped.RecordedProbability
public import Proofs.Constructions.FlockTyped.SessionDelivery
public import Proofs.Constructions.FlockTyped.StraightLinePrivacy
public import Proofs.Constructions.FlockTyped.TapeSecurity
public import Proofs.Constructions.FlockTyped.ViewEquivalence

/-!
# The proofs about Flock and masked Flock

## Transferring an existing argument

`Proofs.Core.Interaction` connects the earlier security statements to
`Complete`, `KnowledgeSound` and `Private`. For one table,
`Deployed.record_knowledge_sound` applies the old knowledge bound to
the bit endpoints if a writer turns each accepting run into an accepting
record. `Deployed.record_replay` recovers the record verifier’s entire view
on every rerun from the extractor's chosen challenges and the received bits.
The writer sees only issued challenges and bits already delivered. The writer,
witness translation and work bounds remain separate obligations.
`unpackBlocks_uniform` proves equality of the challenge distributions
under the block count and capacity conditions.

## Flock over a bit channel

Both verifier endpoints in `RawTape` take the public constraints
`S = constraints C s least`, a per-reply bit limit and a challenge tape.
`Deployed.tapeVerifier` and `Deployed.maskedTapeVerifier` send those bits
in projection order. The prover receives challenges only over the channel.
Statement and commitment parameters enter when constructing S and when
relating acceptance to the original statement.

For composition, fix a circuit description and let each public input
select a statement. `argument_complete` and `argument_knowledge_sound`
provide Core's two guarantees on the same `Endpoint.recordTape`. The
extractor has a fixed query schedule and unrestricted local computation.
`argument_bits_simulated` uses the same record with an arbitrary auditor.
Given its prior state and the bits it received, replay recovers every
interruption, including the auditor's residual state. The simulator
must pay for replay and its comparison must survive replay.
`argument_simulated` also accepts complete replies as the starting point.

* `tapeVerifier_causal`, `tapeVerifier_delivers` and `tapeVerifier_fresh`
  describe the interrupted endpoint, the prefix received by the peer
  and the conditional distribution of the next challenge bits.
  For arbitrary constraints, `tapeVerifier_schedule` and
  `maskedTapeVerifier_schedule` identify a positive replay with a positive
  return under some delivery schedule. Both modes use `Format.Framed.complete_iff`
  to separate refusal by the sender from the receiver’s frame limit.
* `tapeVerifier_iff_direct` characterizes acceptance for every opening and
  pair of tapes by the direct IOP verdict and three public length checks.
* `verifyTape_run` proves that replaying the verifier's private record
  agrees with live execution at any frame limit. `verifyTape_iff` also
  justifies cutting plain replies at fixed offsets. The record contains the entire verifier
  tape and the delivered prover bits. A record alone cannot establish
  the order in which the prover learned the challenges.
* `tape_complete` bounds rejection by 2⁻¹²² for every sufficient salt tape.
  `tape_knowledge_sound` bounds failure of `recoverTape` against any
  fixed peer. `UsesDecoder.queriesSeed` gives the exact query list. Full offline
  cost remains open. Its error includes three counted terms in addition to 2⁻²⁰⁰.
  `verifier_tapes` identifies the independent uniform samples for reruns.
* `independentMasked_knowledge_sound` removes the shared randomness between
  the live verifier and the extractor in `checkedMasked_knowledge_sound`.
  With perfectly hiding challenge commitments, k independent batches add
  at most 1/(e k) to the knowledge error, averaging the collision rates over
  the receipt randomness. Local runtime and the cost of sampling openings
  with a fixed receipt are open.
* For a fixed adaptive auditor, `compiled_bits_private_iff` reduces joint
  statistical simulation of all interruptions to its prior state and the
  delivered reply bits, at the same error. This uses 22 ≤ m ≤ 35. Without
  size bounds, `compiled_deliveries_private_iff` also keeps the count of
  delivered challenge bits. These results assume no honest challenge law.
* `compiled_replies_private_iff` characterizes statistical simulation across
  all adaptive auditors by simulation of the auditor state and complete replies.
  `compiled_joint_private_iff` includes those replies and every interruption of
  the same run in a single view. Both directions preserve the error.
  Constructing a simulator for the unmasked replies remains a separate obligation.
* For masked Flock, `adaptive_simulation` guesses among K public tapes and
  checks the resulting deliveries with the original verifier. The cost of n
  trials and the bound (1 − 1/K)ⁿ + η + Kε enter `masked_simulated`.
  `all_paths_simulation` removes the miss probability η at exponential K.
* `probe_simulated` learns the challenges from n dummy runs. For two dummy
  runs that disagree with probability ρ on a challenge bit both delivered,
  `probeMiss_le` bounds prediction error by min(1/(n+1), b^n) + nρ at each state,
  where b is the chance of missing the maximum challenge length. The simulator
  needs restart access. It receives no challenge tape.
* With committed challenges, `checked_retry_simulation` charges incompatible
  challenges to two valid openings of one receipt. `posted_view` includes an interrupted
  commitment frame in both simulations. `posted_expected_simulation`
  transfers the bound through that frame. `checked_capped_simulation` samples the same prior once and
  uses one initial dummy session plus at most k × n further attempts before
  replay. `Race.capped_samples` gives the equivalent fixed sample count.
  For L possible stopping lengths the cap adds at most 2kL/(n+1) to the
  statistical error. `checked_expected_simulation` takes n = 2kL · 2ᵏ.
  Early stopping gives at most 1 + 2kL calls in expectation and at most
  2⁻ᵏ extra error. The count stays private. This requires restart access
  to the same initial state. The cost of each call, prior sampling and
  replay still matter. The worst-case call bound is exponential.
  `Race.two_lengths` exhibits loss ≥ 1/(2(kn+1)) for this capped sampler
  even with perfect fixed-path trials and just two stopping lengths.
* `dualMode_private` gives a different tradeoff for the same framed prover.
  Real parameters can support perfect hiding for `checkedMasked_knowledge_sound`.
  Under simulated parameters a private key recovers every validly opened bit.
  The simulator uses one fixed-path sample and no resets. For each allowed
  view test, `setupTest` runs the actual prover with a supported witness.
  Its distinguishing advantage between the setups adds to the fixed-path
  error. The two parameter distributions, extraction correctness, hiding,
  indistinguishability and the two resource budgets require instantiation.

The remaining sections cover the underlying mathematical protocol,
the masked variant, and the separate deployed byte format.

## The kit
* `Algebra/*`: folds as sums, the library's sums, the equality weights (`eqAt_sum`).
* `Counts/*`: the draws of coins and how many of them an event takes (`hits_coin`, `hits_block`, `hits_linear`,
  `hits_dependent`); a false claim turned true over rounds (`rounds_sound`); a form of two blocks of coordinates
  (`hits_eqAt_apart`); a block of coins beside the
  rest (`hits_splits`); a map whose every value the draws take equally often (`Spread`, `spread_draws`,
  `card_restricted`).

## Flock's phases
* `LinkPhase`: the link's law (`link_correct`).
* `TableRoundsLaw`: a sumcheck on two tables from its one step (`Moves.rounds`, `Moves.sound`, `rounds_flip`).
* `ZerocheckLaw`, `ZerocheckPhase`: the zerocheck's law (`zerocheck_phase_correct`).
* `SkipSound`, `ZerocheckEvents`: its coins against any messages, and the cover of a false claim's escapes
  (`outer_one`, `skip_apart`, `zerocheck_rounds_sound`, `zerocheckRound_event`, `product_false`, `zerocheck_cover`).
* `LincheckLaw`, `LincheckTables`, `LincheckPhase`: the lincheck's law (`foldedRow_eq`, `lincheck_phase_correct`).
* `LincheckEvents`: its coins and cover (`batch_apart`, `pin_point`, `last_apart`, `lincheck_rounds_sound`,
  `lincheckRound_event`, `lincheck_cover`).
* `RingSwitchPhase`: the ring switch's law (`ringSwitch_correct`).
* `RingSwitchEvents`: its coins and cover (`point_apart`, `ringSwitch_cover`).
* `OpeningRing`, `OpeningJoin`, `OpeningSample`, `OpeningRounds`, `OpeningAsk`: the opening's pieces
  (`rounds_correct`, `sample_correct`, `ask_correct`).
* `OpeningFold`, `OpeningWeight`, `OpeningPieces`, `OpeningResidual`: the last word's weight (`residual_correct`).
* `OpeningLevels`, `OpeningShape`, `OpeningLaw`: the opening's law (`opening_holds`).
* `SessionLaw`: the check accepts the honest session (`session_correct`).

## Masked Flock
* `MaskedLaw`, `RingSwitchMasked`, `PadsLaw`: a check on forms in the pads, at the pads, is the check in the clear
  (`masked_checkLincheck`, `masked_checkRingSwitch`, `eval_read_cover`, `row_holds`, `through_holds`).
* `Hidden`: the mask slot's fill and the hidden rows (`fill_correct`, `fill_links`, `hiddenRow_unpadded`).
* `OpeningHidden*`: the masked opening's law and its check behind the pads (`hidden_holds`, `masked_checkHidden`).
* `OpeningHiddenSound`: the cost of carrying a false lane claim through blinding (`hits_hidden_pair`).
* `OpeningHiddenLanes`, `OpeningHiddenFold`: the first fold, including the hand-over (`hits_hidden_fold`).
* `InnerLaw`: the inner argument's law (`inner_correct`).
* `InnerSound`: exact sacrifice equation and error bounds for sacrifice and batching at fixed pads.
* `InnerColumns`: the probability of missing authenticated disagreements unless the verifier paths yield a hash collision.
* `InnerReruns`: recover pad columns from reruns and count the positions seen only in the fresh run.
* `InnerRecovery`: one pad vector fixed by the saved table and the algebraic bound for all subsequent tests.
* `InnerSeal`, `InnerCheckSound`: recover the sealed scalar and bound the verifier on close and far responses.
* `InnerBound`: one conditional bound for the complete inner check on arbitrary responses.
* `MaskedInnerBound`: bound passes with inconsistent recovered pads.
* `PhaseStrategy`, `MaskedStrategy`: derive that message order for both repetitions of any prover.
* `MaskedFrontSound`: recover the plain front checks from arbitrary masked messages at fixed pads.
* `MaskedRepetitionSound`: conditional reduction to the plain front and the hidden opening at the same claim.
* `MaskedFrontLaw`, `MaskedRepetitionLaw`, `MaskedSessionLaw`: the check accepts every honest masked session, and where
  the prover answers (`maskedFront_correct`, `masked_session_correct`, `masked_session_answers`).

## The conversation
* `FormatLaw` and `ReplyFormats` prove that both live formats recover the response before any suffix
  (`Format.session_reads`, `Format.maskedSession_reads`). They do not import the reference conversation.
* `Turns`, `DrawsBack` and `ConversationLaw` recover the challenges and prove causal order in the message experiment
  (`Draws.session_back`, `recordTurns_prefix`, `session_order`).
* `WireReplay` and `WireMaskedReplay` identify both live decisions with decoding followed by the
  mathematical checks on arbitrary inputs (`plain_decision`, `masked_decision`).
* `PhaseLists`, `PhaseLaw` and `FrontOrder` count messages and challenges in the reference conversation.
  `front_backs` needs only the number codec to recover the challenges.
* `OpeningPhaseLaw`: the opening's phase, at the schedule's lengths (`openingPhase_fits`, `openingPhase_shaped`,
  `openingPhase_backs`).
* `CausalTurns`, `OpeningLevelsAgree`, `OpeningCausal`, `FrontCausal`, `SessionCausal`: each honest message reads only the
  coins before it (`front_causal`, `opening_causal`, `session_causal`); any prover's response, filled from its moves'
  messages (`send_shape`), likewise (`Phase.fill_follows`, `Phase.fill_reads`).
* `Channel` uses one prover across all challenge streams of a fixed
  endpoint (`Phase.strategy_exchange`).
* `Network` relates a completed endpoint trace to one prover for every challenge stream.
  `messages` allows several deliveries per turn. For one delivery per message,
  `Records.grouped_run` discharges framing. `Records.replay` also covers a
  failed parse or missing reply. Core’s `KnowledgeSound.replay` transfers the
  extractor when the transcripts agree on the supported challenges.
* `PhaseDelivery` (`Network.Records.phase`) recovers a well-shaped response from
  a stream of bits using the phase's own readers, including length-prefixed lists.
* `ProjectedDelivery` derives the complete or unfinished reply from a projected circuit's
  delivery plan with fixed prover inputs (`Records.projected`, `Records.projectedStopped`).
* `FieldDelivery` (`Network.front_trace`) connects the three field phases to their delivery lists.
  `FrontDelivery` (`Network.frontPlan_framed`) derives these lists from the three circuit programs,
  using `ZeroDelivery`, `LincheckProgram` and `SwitchDelivery`. `Network.frontPlan_bits`
  proves that the bit reader recovers the same replies at the same challenge boundaries.
* `causal_iff` characterizes the reply families that one prover can supply on the supported challenges.
  The characterization allows missing replies. The observable prefix comes from the endpoint.
  `HonestCoins` fills in the unseen challenge suffix.
* `MaskedDrawsBack`, `MaskedConversationLaw`: the masked session's phase, at the deployed lengths, and the same for masked
  Flock's run against any prover (`masked_draws_back`, `masked_session_order`).
* `StopRun`: a prover that stops: its messages before the stop are fixed by the draws before each (`sentBefore_agrees`).
* `MaskedBack` proves the dimensions of the masked opening (`hiddenOpening_shaped`).
* `MaskedCoins`: the coins the masked honest prover completes from the draws so far (`completeMaskedCoins_mixed`).
* `MaskedCausal`: the masked session's answer reads only the coins before each message (`maskedSession_agrees`).
* `MaskedStops`: the masked prover's stop at each move reads only the coins drawn by it, and it stops at some move
  exactly where the coins stop it (`MaskedSessionCoins.stopsAt_fixed`, `stopsAt_iff`).
* `ChannelView` and `TranscriptSimulation` give the whole delivery log through refusal. At fixed challenges
  `transcript_simulation` uses a live completion preserving the draws before each delivered reply.
  `PreservesReplies.of_stop` permits replacing the triggering challenge and the suffix. For independent
  draws `transcript_simulation_repair` charges the probability of refusal on the replacement sequence.
  The identity gives `transcript_simulation_bound`.
* `TranscriptCompletion` keeps the draws through the last delivered reply and tries public suffixes.
  `trySuffixes_stops` characterizes failure for any list. With exhaustive references, `trySuffixes_exact`
  tests whether a live completion exists for this prefix argument.
* `MaskedHonestLaw` gives the prefix visible through the challenge that triggers refusal (`masked_transcript`).

## The deployed verifiers
* `DeployedField`, `DeployedPacking`, `DeployedOpeningHashes`: the deployed field, packing and hashes, and the facts the
  laws ask of them (`facts`, `packing_facts`, `hm96_hashes`).
* `DeployedRows`, `DeployedConstraints`, `DeployedSetup`: the constraints a deployed statement stands for
  (`constraintsOf`, `constraints_fold`, `setup_slots`).
* `DeployedZerocheck`, `DeployedFold`, `DeployedLincheck`, `DeployedRingSwitch`, `DeployedLink`, `DeployedChain`,
  `Deployed`: the first phases, deployed and typed (`phases_ringSwitch`, `zerocheck_deployed_correct`,
  `outer_deployed_apart`, `claim_holds_iff`, `claim_packed`); `DeployedPhasesConverse`, back (`phases_accept`).
* `DeployedOpening*`: the opening, there and back (`ligerito_forward`, `ligerito_of_typed`).
* `DeployedRepetition`, `DeployedSession*`: a repetition and the session, there and back (`session_run`, `session_runs`).
* `Verify*`: at a well-formed statement of one table, `verifyBytes` accepts exactly the bytes the deployed verifier does
  (`verifyBytes_iff`, `verifyBytes_iff_setup`, `verifyBytes_refines_hm96`).
* `DeployedForms`, `DeployedSteps`, `DeployedInner*`: the forms in the pads and the inner check, both ways
  (`inner_run_iff`, `inner_iff`, `inner_runs`).
* `DeployedMaskedFront*`: the masked front, both ways (`front_run`, `front_runs`).
* `DeployedHidden*`, `DeployedMaskedOpening*`: the masked opening, both ways (`hidden_run`, `hidden_runs`), and at the
  ring switch's basis (`opening_run`, `opening_runs`).
* `MaskedVerify*`: at a well-formed statement of one table, not wide-leaf, `maskedVerifyBytes` accepts exactly the bytes
  the deployed masked verifier does (`maskedVerifyBytes_of_verify`, `maskedVerifyBytes_iff`).

### Comparisons with the earlier construction

Only these two build targets also import the earlier Flock construction.
Both remain in the package build and proof audit.

* `MaskedVerifyHeadlines` imports `VerifyHeadlines`. They replace the verifier in the earlier
  plain and masked protocol proofs (`typed_play`, `masked_play`).
* `MaskedVerifyTables` imports `VerifyTables`. They establish equality for the verifiers computed
  from tables (`verifyTables_eq`, `maskedVerifyTables_eq`).

## Knowledge soundness
* `SoundSkeleton`, `SoundBounds`: the headline from named counts, and in shares (`knowledge_sound`,
  `knowledge_sound_bounded`).
* `FrontCover`, `FrontCount`: the front's cover and its events counted over its coins (`front_cover`, `front_count`).
* `FrontFamily` reads the same messages from challenge prefixes in both modes (`FrontMoves.ofReplies_response`).
* `FrontList` proves `Plain.verifyFront_sound` for the verifier arithmetic.
  Both modes use `front_list_bound` for a fixed list of candidates, counting
  a challenge draw once if any continuation could make a false candidate pass.
* `FrontSound`: the skeleton's `FrontSound` at any prover's run of the conversation, its front messages functions of
  the coins before them (`front_sound`).
* `LinkSound`, `OpeningFoldSplit`, `OpeningSound`, `OpeningLastLevel`: the link's and the opening's counts
  (`link_sound`, `link_sound_deployed`, `foldProximity_of`, `opening_sound`, `lastLevel_zero`).
* `OpeningLanesFold`: a level's lane coins fold its word at the deployed field but on few coins (`lanesFold`).
* `OpeningQueryCount`, `OpeningHiddenQueries`: the shared query bound and its masked instance (`hidden_kept_few`).
* `OpeningHiddenDecode`: every nearby corrected word comes from a padded candidate, outside the fold exceptions.
* `OpeningHiddenMisses`: size of the candidate list and the count of both fold exceptions.
* `OpeningHiddenCandidate`, `OpeningHiddenBound`: count false claims across the entire list (`hidden_fold_bound`).
* `OpeningHiddenSample`, `OpeningHiddenStart`: include the first batching challenge (`hidden_start_bound`).
* `OpeningSamplePrefix`: two samples isolate at most one candidate on the claim (`sample_prefix`).
* `OpeningHiddenBatch`, `OpeningHiddenStep`: the masked first level after blinding (`hidden_samples_queries`).
* `OpeningHiddenOrder`: the opening and sample order in either repetition (`masked_opening_order`, `hidden_sample_answers`).
* `OpeningSuffix`: the sample and query bound at an ordinary intermediate level (`suffix_samples_queries`).
* `OpeningSuffixOrder`: the remaining phases and the cap before sampling (`hidden_fold_order`, `fold_cap_order`).
* `OpeningSuffixClaim`: the actual verifier claim across all continuations (`suffix_level_order`).
* `OpeningHiddenLast`: both modes share the proof of the final equation (`checkFrom_last`).
* `OpeningTerminal` bounds the final query test for a fixed prior claim and words (`terminal_count`).
* `OpeningHiddenTerminal` derives that test from authenticated masked rows (`hidden_terminal`).
* `OpeningTerminalBound` counts masked query blocks across all continuations of a prefix (`hidden_queries_last`).
* `OpeningTerminalOrder` fixes the opening response, weight and claim from earlier rows (`hidden_terminal_fixed`).
* `OpeningTerminalPool` applies the final query bound to successful masked verifier runs (`hidden_terminal_pool`).
* `OpeningHiddenRows`: authenticated rows in query order, including the extra words at level zero.
* `OpeningLayout` derives the authenticated positions from caps and challenges alone, including malformed
  runs (`checkFrom_levels`). On complete schedules both modes request the ideal table positions
  (`IOP.checked_requests`). The extraction argument uses `checked_position` before testing a path.
* `OpeningRecovery`: lost positions and a collision finder for any verified row width (`rowsOn_recovered`).
* `Counts.Shares` transfers fractional bounds between finite draw counts with rounding down (`scaled_count`).
* `Counts.Comparison` fixes one set of reruns per prefix and counts conflicts on independent suffixes (`comparison_at_split`).
* `OpeningFixedPool` chooses one comparison word for the continuations of each cap (`fixed_rows`).
* `MaskedPool`: lost positions across both live repetitions (`hits_masked_lost`).
* `MaskedCap`: the challenges fixing each later cap (`hidden_cap_order`).
* `MaskedLaterRows`: missing rows after each cap in either repetition (`hits_masked_later`).
* `OpeningCapDraws`, `MaskedCapDraws`: the actual session draws split at any later cap (`masked_session_at_cap`).
* `OpeningPrefixRows`, `MaskedPrefixRows`: agreement on the actual draws and the collision finder (`masked_rows_at_cap`, `findRowCollision_iff`).
* `MaskedRowBound`: all later words in both repetitions (`masked_later_bound`).
* `MaskedAllRows`: the shared first word and every later word (`masked_with_root`).
* `OpeningQueryDraws` enumerates positions, consistency challenges and batching as one block (`everyQuery_draws`).
* `MaskedTerminalDraws` isolates that block in either repetition (`session_terminal_split`).
* `MaskedTerminalCheck` derives the clear suffix checks directly from the repetition (`masked_terminal_check`).
* `MaskedTerminalOrder` fixes the basis and recovery pools across that block (`terminal_order`, `terminal_pools`).
* `MaskedTerminalBound` counts the final query error on the live session draws (`masked_terminal_bound`).
* `OpeningSuffixBound` counts the actual samples and queries for fixed lane challenges (`suffix_level_bound`).
* `OpeningSuffixState` identifies the ordinary transitions after the hand-over (`hidden_next_iff`).
* `OpeningSuffixPrefix` fixes all earlier replies and the state for equal earlier rows (`hidden_prefix_fixed`).
* `OpeningSuffixRows` recovers that equality and the current word from the pools (`hidden_pool_fixed`).
* `OpeningSuffixPool` counts intermediate failures for authenticated continuations (`hidden_suffix_pool`).
* `OpeningMaskedLanes` derives the lane order and message count at every later level (`hidden_suffix_lane_order`, `hidden_lane_length`).
* `OpeningLanePool` counts lane errors before the next cap exists (`hidden_lane_pool`).
* `MaskedSuffixLaw` locates a lost invariant in either passing repetition (`maskedFlock_suffix`).
* `MaskedTerminalLaw` derives a nearby table from the verifier outside those errors (`maskedFlock_terminal`).
* `MaskedTerminalTrials` combines both repetitions on the actual root reruns (`masked_terminal_trials`).
* `Counts.Partition` isolates a challenge in a nested enumeration with exact multiplicities (`InBlocks.count`).
* `OpeningBlocks` isolates each lane block and the following samples and queries (`opening_lane_blocks`, `opening_suffix_blocks`).
* `MaskedBlocks` lifts any opening block to either repetition (`masked_session_blocks`).
* `MaskedLevelCount` restricts the conditional count to parsed live responses (`masked_level_count`).
* `MaskedLevelBound` counts individual level errors in the full session (`masked_lane_bound`, `masked_suffix_bound`).
* `OpeningHandover` reads the first query block and its exact verifier state (`hiddenBefore_one`).
* `OpeningHandoverOrder` fixes both answer functions across continuations of the first cap (`handover_order`).
* `OpeningHandoverBound` counts transitions from an unexplained blinded claim to an explained claim (`handover_bound`).
* `MaskedHandover` applies the count to the parsed session (`masked_handover_bound`).
* `MaskedSuffixCount` counts from the blinded claim through the final query across both repetitions and root reruns (`masked_handover_trials`).
* `MaskedRadius` specializes the ordinary list and fold bounds to the padded first level (`masked_lists`, `masked_folds`).
* `MaskedStartLaw` recovers the front checks and the same blinded fold for every solution of the pad equations (`maskedFlock_start`).
* `MaskedStartDraws` groups the batch, first lanes and blinding pair in the actual draw list (`masked_start_blocks`).
* `MaskedStartBound` applies the padded list argument to the same causal family (`start_bound`).
* `MaskedStartCount` counts the initial error for either repetition on parsed replies (`masked_start_count`).
* `MaskedCandidate` obtains an original batch candidate outside the row and opening errors (`maskedFlock_candidate`).
* `MaskedFrontDraws` groups the front challenges in delivery order (`masked_front_blocks`).
* `MaskedFrontCount` and `MaskedLinkCount` count front and public-region errors (`masked_front_count`, `masked_link_count`).
* `DecodeColumns` uses one agreement test for both codes (`mem_decodeColumns`).
  `MaskedDecoder` proves exact membership in the padded list (`decodedPads_exact`)
  and bounds the decoder's field operations (`decodePaddedRows_complexity`).
* `MaskedTable` gives a satisfying table on the bounded list (`maskedFlock_table`).
* `MaskedRecovery` decodes a circuit opening using only the reruns (`masked_recovery`).
* `MaskedExtract` reduces failed extraction on a passing session to six errors (`masked_extract`).
* `MaskedCosts` counts the initial padding, front and link errors on one candidate list (`masked_early_count`).
* `MaskedCount` combines all six errors at fixed reruns (`masked_count`).
* `MaskedTrials` averages over reruns and applies the row bound (`masked_trials`).
* `MaskedInnerDraws` varies the inner challenges of either repetition (`session_inner_count`).
* `MaskedPads` chooses pads before the front and bounds inconsistent equations given recovered openings (`masked_pad_count`).
* `PadParameters` verifies the decoding radius and challenge distribution (`pad_parameters`).
* `SessionSupport` derives nonempty session draws from a nonempty challenge source (`masked_session_ne_nil`).
* `PadDraws` splits the session at the two pad commitments (`column_split`, `seal_split`).
* `PadColumns` and `PadSeals` bound missing openings and count conflicting ones (`column_rate`, `seal_rate`).
* `PadRecovery` combines the two comparisons without independence (`pad_recovery`).
* `PassingPads` bounds invalid pads in parsed sessions (`passing_pads`).
* `MaskedBitHonest` transfers completeness to the live masked verifier when each honest reply fits (`projectedMasked_complete`).
* `KnowledgeSound.fromInputs` preserves the specified decoder through local replay.
  It reads only the private tape and the prover bits delivered on each rerun.
* `MaskedSessionCount` and `MaskedChallengeTape` prove that uniform bit strings give exactly the prescribed
  challenges across the main run and reruns (`masked_verifier_tapes`).
* `masked_before_openings` bounds the bits delivered to any peer when its
  challenge prefix has a well-formed completion that triggers a public stop.
  Neither deferred opening can have begun.
* `MaskedTapeVerifier` supplies one bit per send and replays the same endpoint (`verifyMaskedTape_run`).
* `MaskedTapeSecurity` transfers both guarantees to bit strings (`maskedTape_complete`, `maskedTape_knowledge_sound`).
* `RecordedTrials` bounds extraction failure on parsed responses (`recorded_trials`).
* `RecordedKnowledge` proves Core knowledge soundness for arbitrary bit provers
  (`projectedMasked_knowledge_sound`) using the replies delivered to the verifier.
* `OpeningAgreement`: disagreement is exactly a missing or conflicting verified row (`verified_rows_iff`).
* `Counts/Strata`, `Counts/Fibers`, `OpeningQueryBlock`, `OpeningQueryWeight`, `OpeningQueries`: the queries' count at a
  level, at fixed coins before them (`queries_block`, `hits_far`, `next_claim`, `queries_prefix`, `hits_strata_miss`,
  `hits_fiber`).
* `OpeningCarried` proves `checked_rows_iff` for both modes. Each authenticated entry agrees with its word
  exactly when all requested rows agree in order and width, including repeated positions and the last query.
* `OpeningOrder`: any prover's opening follows the coins (`openingAt_follows`, `responses_follow`), level by level
  (`level_follows`, `fold_cut`); the coins before a level's lanes fix its word and the weight there
  (`lanes_coinsBefore`, `word_coinsBefore`, `weight_fixed`).
* `CapOrder`: at any prover's run of the conversation, a cap above level 0 is read from the close before it and fixed
  by the coins before that move (`cap_read`, `cap_fixed`).
* `OpeningFoldsMiss`: `FoldsMiss` at any prover's run, from the lane coins' count (`foldsMiss`).
* `OpeningLanesCount`: a claim off a front's sum put on the halved front's by the lane rounds, counted (`lanes_count`).
* `OpeningLanesRun`, `OpeningCarried`: any prover's lane messages as functions of the lane coins before them, the
  check's state before a level's lanes fixed by the coins before them, and each fold's round messages, where the bit
  holds, its level's lanes (`laneMsg_causal`, `laneMsg_response`, `head_fixed`, `rows_words`, `carriedAt_congr`,
  `checkOpening_sends`).
* `OpeningLaneTables` counts nearby tables for any causal replies (`lanes_near_count`).
* `OpeningLanePrefix` extends reached histories and bounds all their continuations (`lanes_prefix`).
* `OpeningSuffixLanes` fixes the terminal word before the final queries (`hidden_last_order`).
* `OpeningLanesSum`: the check's lane messages number its lane coins (`lanes_sent`), and `LanesSum` at any prover's run
  (`lanesSum`).
* `OpeningSamplesCount`, `OpeningSamplesRun`, `OpeningOutOfDomain`: a level's two samples counted over their coins,
  any prover's sample values as functions of the sample coins before them, and `OutOfDomain` at any prover's run
  (`samples_count`, `sampleMsg_order`, `sampleMsg_response`, `lanes_fixed`, `outOfDomain`).
* `OpeningFirstSample`: a table of elements as a packed table, level 0's value fixed by the coins before its batching
  coin, and `FirstSample` at any prover's run (`packed_unpackTable`, `value_fixed`, `firstSample`).
* `OpeningQueriesRun`: the queries' count at a run of any prover (`queries_sound`).
* `OpeningQueryOrder`: the order instances at any prover's run of the conversation (`query_order`), so the queries'
  count there (`queries_sound_conversation`).
* `OpeningLastQueries`: the last level's queries' order at any prover's run of the conversation (`last_order`), so
  their count there (`lastQueries_sound`, `lastQueries_conversation`).
* `DeployedCoins`: every number of F128 once, its low bits uniform (`coinList_uniform`, `coinList_uniformAt`).
* `ExtractionSound`: the extraction count for any prover (`extraction`).
* `MerkleBinding`: two openings of one position are a collision (`merkle_binding`, `broken_pairs`).
* `Plurality`: at each class and position the row the fewest runs contradict, contradicted by u runs with u² at most
  the pairs of runs that show two rows (`plurality_sq`), and over classes and positions (`classWords_sq`).
* `UnboundCount`: on a run whose caps above level 0 are fixed on one prefix of coins, the unbound draws at the
  plurality words counted (`unbound_count`, `unbound_share`).
* `UnboundRun`: with `cap_fixed`, the unbound count at any prover's run of the conversation
  (`conversation_unbound_share`), and the knowledge soundness in shares with it (`conversation_knowledge_sound_bounded`).
* `ConversationRoot` and `ConversationSound` fix the root before the challenges
  (`response_rooted`) and compose the counts for any list decoder satisfying
  `ListComplete` and the list bound (`conversation_knowledge_sound_front`).
* `ConversationListSize` transfers the level-zero bound to distinct tables
  (`packed_ne`, `size_of_listSize`).
* `DeployedDecoder` proves exact membership in the plain decoder's list,
  even for malformed rows (`mem_decodeTables`), and the polynomial field
  operation bound for its Guruswami–Sudan step (`decodeRows_complexity`).
* `OpeningCoinBlocks`: the opening's coins as one product of blocks, each block splitting the repetitions' coins, and
  every coins of it of the schedule's lengths (`splits_blocksProduct`, `splits_slot`, `splits_batch`, `splits_lanes`,
  `splits_samples`, `splits_query`, `fit_repetitionProduct`).
* `OpeningSoundRun` derives the opening error on the actual draws
  (`openingBound`, `opening_sound_run`). `DeployedOpeningSound` checks the
  parameters (`opening_sound_deployed`). `DeployedKnowledgeSound` combines
  this with list decoding and the front and link errors
  (`conversation_knowledge_sound_deployed`, `knowledge_sound_deployed`).
* `PadError` bounds the inner equations by 2^-114 per repetition (`sessionPadCost_le`).
* `MaskedSuffixError` bounds the levels after level zero by 2^-98 (`masked_suffix_error`).
* `MaskedQueryError` uses the padded radius at level zero (`masked_handover_error`).
* `MaskedEarlyError` bounds the initial batch, front checks and link (`masked_early_error`).
* `MaskedError` combines the algebraic contributions for either repetition (`masked_algebra_error`).
* `RecordedProbability` separates algebraic error from missing and conflicting openings (`recordedWithin.probability`).
* `DeployedErrors`: the deployed errors at most 2^-200 of the tuples, from each block's share
  (`Deployed.errors_small_of`, `Deployed.errors_small`).
* `DeployedLevels`: the deployed levels good as the model's, the deployed radius within the model's and the lists
  (`levels_good`, `radAt`, `within_radAt`, `listAt`).
* `DeployedListSize`: `ListSize` at the deployed radius and lists, from the older tree's Johnson bound
  (`Deployed.close_of_near`, `Deployed.listSize`).
* `DeployedKnowledgeSound`: the knowledge soundness in shares there, for any prover, the unbound and the reruns' counts
  proved (`Deployed.knowledge_sound_deployed`).
* `DeployedEndpoint` applies the same bound to a fixed prover endpoint and the program verifier
  on the whole-message channel (`Deployed.endpoint_knowledge_sound`).
* `StatementOut`, `BytesKnowledgeSound`: a circuit statement's constraints as a deployed statement that no circuit file
  sets up (`stmtOut`, `constraintsOf_stmtOut`), and the knowledge soundness in shares with the deployed bytes verifier
  accepting (`Deployed.bytes_knowledge_sound`). An arbitrary whole-message endpoint inherits the same bound
  when accepted files decode to its exchange (`Deployed.endpoint_bytes_knowledge_sound`).
* `DeployedSkip`: the skip domain's polynomials from interpolation at its nodes, at the deployed skip domain
  (`skipPolynomials_of_nodes`, `Deployed.skipPolynomials` at `skipPoints`, `skipW`, `skipO`, `skipV`).

## Circuit statements
* `StatementRows`, `StatementLayout`, `StatementLaw`, `StatementMask`: the constraints of a statement are the statement
  (`encode_correct`, `decode_correct`, `regions_whole`, `maskSlot_unread`).
* `Example/Run` and `Example/MaskedRun` replay a seven-gate statement through `verifyPlain` and `verifyMasked`.
  Both reject malformed challenges and replies. The replay theorems `projectedVerifier_native` and
  `projectedMaskedVerifier_native` cover any peer and frame limit, with fitted challenges in plain mode.
* `Example/Replay` proves both test inputs have the required challenge widths. At every frame limit that
  fits, the live verifier gives the replay verdict (`Example.replay_honest`, `Example.masked_replay_honest`).
  The masked statement assumes the IOP returned tables. The fixture uses a `Window`, so `window_holds`
  supplies its salt bound.

## Completeness
* `Completeness`: how many uniform draws reject the honest session (`completeness`).
* `MaskedCompleteness`: the same of the masked session, over uniform coins and any given tapes that hold the salts, the
  draws where the mask slot's rank test fails counted apart (`masked_completeness`).
* `CompletenessAt`: both at the deployed field (`completeness_at_pow`, `masked_completeness_at_pow`).
* `StatementCompleteness`: at a circuit statement (`statement_complete`, `masked_statement_complete`).
* `DeployedCodecs` gives field and digest round trips (`deployed_codecs`).
* `TapeSecurity` transfers plain completeness through the ideal IOP to the live verifier (`tape_complete`).
* `MaskedBitHonest` proves the exact decision on the compiled response (`projectedMaskedVerifier_honest`).
  `MaskedTapeSecurity` counts failures on uniform verifier tapes (`maskedTape_complete`).
* `MaskRanked`: the rank test is the span of the claims' weights over the slot's words (`columnsIndependent_iff`,
  `maskRanked_iff`), and at the deployed field it is `maskRankOk` (`Deployed.maskRanked_iff_maskRankOk`).
* `RankCount`: the rank test's count at the deployed field (`Deployed.rankFails_count`).
* `MaskedStatementClosed`: masked Flock's completeness for circuit statements with a closed error
  (`masked_statement_complete_closed`).

## Zero knowledge
* `Zk*`: masked Flock's session and its simulator through the zero-knowledge core's one table (`masked_flock_zk`).
* `ZkSimulation`: `Simulation` over uniform windows, `StatClose` at one ε for all coins (`masked_flock_simulation`,
  `Deployed.masked_flock_simulation`). For the full log including refusal,
  `Deployed.masked_transcript_simulation` adds the probability that all public suffixes fail.
  A covered statement is given by `covered_witness`.
-/

@[expose] public section
