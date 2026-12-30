import Proofs.Constructions.FlockTyped.Algebra.Lists
import Proofs.Constructions.FlockTyped.Algebra.Sums
import Proofs.Constructions.FlockTyped.Algebra.EqualityWeights
import Proofs.Constructions.FlockTyped.Counts.Draws
import Proofs.Constructions.FlockTyped.Counts.Rounds
import Proofs.Constructions.FlockTyped.Counts.Vanishing
import Proofs.Constructions.FlockTyped.Counts.Wides
import Proofs.Constructions.FlockTyped.TableRoundsLaw
import Proofs.Constructions.FlockTyped.LincheckLaw
import Proofs.Constructions.FlockTyped.ZerocheckLaw
import Proofs.Constructions.FlockTyped.LoopLaw
import Proofs.Constructions.FlockTyped.LoopSound
import Proofs.Constructions.FlockTyped.MaskedLaw
import Proofs.Constructions.FlockTyped.LincheckTables
import Proofs.Constructions.FlockTyped.LincheckPhase
import Proofs.Constructions.FlockTyped.SkipSound
import Proofs.Constructions.FlockTyped.ZerocheckEvents
import Proofs.Constructions.FlockTyped.LincheckEvents
import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Proofs.Constructions.FlockTyped.DeployedField
import Proofs.Constructions.FlockTyped.DeployedZerocheck
import Proofs.Constructions.FlockTyped.DeployedFold
import Proofs.Constructions.FlockTyped.DeployedLincheck
import Proofs.Constructions.FlockTyped.Deployed
import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds
import Proofs.Constructions.FlockTyped.DeployedOpeningQueries
import Proofs.Constructions.FlockTyped.DeployedOpeningResidual
import Proofs.Constructions.FlockTyped.DeployedOpeningBasis
import Proofs.Constructions.FlockTyped.DeployedOpeningHashes
import Proofs.Constructions.FlockTyped.DeployedOpeningRun
import Proofs.Constructions.FlockTyped.DeployedOpeningLoop
import Proofs.Constructions.FlockTyped.DeployedOpeningForward
import Proofs.Constructions.FlockTyped.DeployedOpeningForwardLoop
import Proofs.Constructions.FlockTyped.DeployedOpeningForwardRun
import Proofs.Constructions.FlockTyped.DeployedOpeningForwardCheck
import Proofs.Constructions.FlockTyped.OpeningRing
import Proofs.Constructions.FlockTyped.OpeningRounds
import Proofs.Constructions.FlockTyped.OpeningSample
import Proofs.Constructions.FlockTyped.OpeningAsk
import Proofs.Constructions.FlockTyped.OpeningResidual
import Proofs.Constructions.FlockTyped.OpeningLaw
import Proofs.Constructions.FlockTyped.SessionLaw
import Proofs.Constructions.FlockTyped.RingSwitchPhase
import Proofs.Constructions.FlockTyped.DeployedPacking
import Proofs.Constructions.FlockTyped.DeployedRingSwitch
import Proofs.Constructions.FlockTyped.LinkPhase
import Proofs.Constructions.FlockTyped.DeployedLink
import Proofs.Constructions.FlockTyped.DeployedChain
import Proofs.Constructions.FlockTyped.DeployedRows
import Proofs.Constructions.FlockTyped.DeployedConstraints
import Proofs.Constructions.FlockTyped.DeployedRepetition
import Proofs.Constructions.FlockTyped.DeployedSetup
import Proofs.Constructions.FlockTyped.DeployedPhasesConverse
import Proofs.Constructions.FlockTyped.RingSwitchEvents
import Proofs.Constructions.FlockTyped.RingSwitchMasked
import Proofs.Constructions.FlockTyped.DeployedOpeningConverse
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseFold
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseCheck
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLevel
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLoop
import Proofs.Constructions.FlockTyped.DeployedHiddenLevel
import Proofs.Constructions.FlockTyped.DeployedHiddenPad
import Proofs.Constructions.FlockTyped.DeployedHiddenLanes
import Proofs.Constructions.FlockTyped.DeployedHiddenStart
import Proofs.Constructions.FlockTyped.DeployedHiddenForward
import Proofs.Constructions.FlockTyped.DeployedHiddenCheck
import Proofs.Constructions.FlockTyped.DeployedHiddenRun
import Proofs.Constructions.FlockTyped.DeployedHiddenRows
import Proofs.Constructions.FlockTyped.DeployedHidden
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseFinal
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseRun
import Proofs.Constructions.FlockTyped.DeployedOpeningConverseRefines
import Proofs.Constructions.FlockTyped.DeployedSession
import Proofs.Constructions.FlockTyped.DeployedSessionFrames
import Proofs.Constructions.FlockTyped.DeployedSessionConverse
import Proofs.Constructions.FlockTyped.Verify
import Proofs.Constructions.FlockTyped.VerifyForward
import Proofs.Constructions.FlockTyped.VerifyConverse
import Proofs.Constructions.FlockTyped.VerifyEqual
import Proofs.Constructions.FlockTyped.VerifyReport
import Proofs.Constructions.FlockTyped.VerifyPlain
import Proofs.Constructions.FlockTyped.VerifyHeadlines
import Proofs.Constructions.FlockTyped.Hidden
import Proofs.Constructions.FlockTyped.OpeningHiddenMasked
import Proofs.Constructions.FlockTyped.OpeningHiddenLaw
import Proofs.Constructions.FlockTyped.OpeningHiddenAsk
import Proofs.Constructions.FlockTyped.OpeningHiddenLevels
import Proofs.Constructions.FlockTyped.OpeningHiddenTrack
import Proofs.Constructions.FlockTyped.OpeningHiddenRest
import Proofs.Constructions.FlockTyped.OpeningHiddenHolds
import Proofs.Constructions.FlockTyped.PadsLaw
import Proofs.Constructions.FlockTyped.InnerLaw
import Proofs.Constructions.FlockTyped.MaskedFrontLaw
import Proofs.Constructions.FlockTyped.MaskedRepetitionLaw
import Proofs.Constructions.FlockTyped.MaskedSessionLaw
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontContract
import Proofs.Constructions.FlockTyped.DeployedMaskedOpeningContract
import Proofs.Constructions.FlockTyped.DeployedMaskedOpening
import Proofs.Constructions.FlockTyped.MaskedVerify
import Proofs.Constructions.FlockTyped.MaskedVerifySession
import Proofs.Constructions.FlockTyped.MaskedVerifyRounds
import Proofs.Constructions.FlockTyped.MaskedVerifyForward
import Proofs.Constructions.FlockTyped.MaskedVerifyConverse
import Proofs.Constructions.FlockTyped.MaskedVerifyCounts
import Proofs.Constructions.FlockTyped.MaskedVerifyEqual
import Proofs.Constructions.FlockTyped.MaskedVerifyReport
import Proofs.Constructions.FlockTyped.MaskedVerifyEntry
import Proofs.Constructions.FlockTyped.MaskedVerifyTables
import Proofs.Constructions.FlockTyped.MaskedVerifyHeadlines
import Proofs.Constructions.FlockTyped.DeployedForms
import Proofs.Constructions.FlockTyped.DeployedSteps
import Proofs.Constructions.FlockTyped.DeployedInner
import Proofs.Constructions.FlockTyped.DeployedInnerFrames
import Proofs.Constructions.FlockTyped.TurnsLaw
import Proofs.Constructions.FlockTyped.DrawsBack
import Proofs.Constructions.FlockTyped.ConversationLaw
import Proofs.Constructions.FlockTyped.CausalTurns
import Proofs.Constructions.FlockTyped.OpeningLevelsAgree
import Proofs.Constructions.FlockTyped.OpeningCausal
import Proofs.Constructions.FlockTyped.FrontCausal
import Proofs.Constructions.FlockTyped.SessionCausal
import Proofs.Constructions.FlockTyped.HonestRun
import Proofs.Constructions.FlockTyped.MessagesBack
import Proofs.Constructions.FlockTyped.SessionBack
import Proofs.Constructions.FlockTyped.MaskedDrawsBack
import Proofs.Constructions.FlockTyped.MaskedConversationLaw
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSeam
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontZerocheck
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontLincheck
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSwitch
import Proofs.Constructions.FlockTyped.StatementRows
import Proofs.Constructions.FlockTyped.StatementLayout
import Proofs.Constructions.FlockTyped.StatementLaw
import Proofs.Constructions.FlockTyped.StatementMask
import Proofs.Constructions.FlockTyped.Example.Run
import Proofs.Constructions.FlockTyped.Completeness
import Proofs.Constructions.FlockTyped.MaskedCompleteness
import Proofs.Constructions.FlockTyped.CompletenessAt
import Proofs.Constructions.FlockTyped.StatementCompleteness
import Proofs.Constructions.FlockTyped.HonestCoins
import Proofs.Constructions.FlockTyped.HonestLaw
import Proofs.Constructions.FlockTyped.ConversationCompleteness
import Proofs.Constructions.FlockTyped.DeployedMaskedFront
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontConverse

/-!
# Flock's two sumchecks: their laws and ties

The functions and the graph are `experimental/constructions/FlockTyped.lean`'s. Every phase reads folds as sums
(`Algebra/Lists.lean`), the library's sums (`Algebra/Sums.lean`), the equality weights (`Algebra/EqualityWeights.lean`),
the draws of coins (`Counts/Draws.lean`), how many of them turn a false claim true over rounds whose messages read only
earlier coins (`Counts/Rounds.lean`: `rounds_sound`) and how many of them a nonzero form vanishes at (`Counts/Vanishing.lean`),
and how many pairs of numbers of the opening's field are dependent (`Counts/Wides.lean`).
`TableRoundsLaw.lean`, the laws of a sumcheck's rounds on two tables from its one step (`Moves`,
`rounds_flip`), which both sumchecks instantiate (`lincheck_moves`, `zerocheck_moves`),
and their soundness for messages that read only earlier coins (`lincheck_rounds_sound`, `zerocheck_rounds_sound`). At a field of characteristic 2:
`LincheckLaw.lean` and `ZerocheckLaw.lean`, completeness of each computation (`lincheck_correct`, `zerocheck_rounds`,
`zerocheck_correct`); `LoopLaw.lean`, the graph's honest run ends at the computation's claim (`tableLoop_honest`, `lincheckLoop_honest`,
`zerocheckLoop_honest`); `LincheckTables.lean`, the lincheck phase's tables as sums (`fold_eq`,
`foldedRow_eq`); `LincheckPhase.lean`, the phase's law, the top's `LincheckCorrect`
(`lincheck_phase_correct`); `MaskedLaw.lean`, the masked claim at the true pads is the claim in the clear
(`masked_rounds`, `masked_zerocheckRounds`, `maskedLincheckLoop_honest`, `masked_checkLincheck`); `LoopSound.lean`, soundness of the loop for
any prover over the draws of its coins (`loop_sound`, `tableLoop_sound`, `lincheckLoop_sound`, `zerocheckLoop_sound`), beside the
library's `loop_refused`, that a malformed reply ends it without a claim.
`SkipSound.lean`, soundness of the zerocheck's skip round for any prover (`skip_apart`).
`ZerocheckEvents.lean`, the zerocheck's outer coins and its cover (`outer_apart`, `outer_one`,
`product_false`, `zerocheckRound_event`, `zerocheck_cover`).
`LincheckEvents.lean`, the lincheck's batching, pin and last coins and its cover (`batch_apart`,
`pin_apart`, `pin_point`, `lincheckRound_event`, `last_apart`, `lincheck_cover`).
`ZerocheckPhase.lean`, the zerocheck phase's law, the top's `ZerocheckCorrect` (`zerocheck_phase_correct`), and its check
behind the pads (`masked_checkZerocheck`).
`DeployedField.lean`, the zerocheck's law at the deployed field, skip domain and fixed coordinates
(`zerocheck_deployed_correct`).
`DeployedZerocheck.lean`, the deployed zerocheck accepts what the typed check accepts (`zerocheck_run`).
`DeployedFold.lean`, the circuit the deployed lincheck folds is the typed one (`folded_eq`).
`DeployedLincheck.lean`, the deployed lincheck accepts what the typed check accepts (`lincheck_run`).
`Deployed.lean`, both phases of a deployed run, the claims handed to the opening, and the fixed coordinates' independence
(`phases_run`, `claim_rel`, `claim_holds_iff`, `claim_packed`, `pinned_independent`, `outer_deployed_apart`).
`DeployedOpeningConverse*.lean`, the deployed opening runs where the typed check accepts (`ligerito_of_typed`).
`DeployedOpeningPaths.lean`, the query positions and the paths are the deployed ones (`positions_deployed`,
`opens_deployed`, `merkleCheck_iff`).
`DeployedOpeningRounds.lean`, the lane rounds and batches are the deployed ones (`lane_deployed`, `lanes_tracks`,
`join_tracks`, `begin_tracks`).
`DeployedOpeningQueries.lean`, the queries' sum and the last equation are the deployed ones (`enforced_deployed`,
`lastEquation_deployed`).
`DeployedOpeningResidual.lean`, the last word's weights are the deployed final check's (`ResidualDeployed`,
`residual_deployed`).
`DeployedOpeningBasis.lean`, the deployed basis at the original point is the typed batched basis's (`basis_bridge`,
`basis_residual`).
`DeployedOpeningHashes.lean`, the words under the deployed packing and the hashes of `hm96-sha512/v1` (`pack_word`,
`saltOf_bits`, `hm96_hashes`).
`DeployedOpeningRun.lean`, the typed response, coins and openings read from a deployed proof and record, the refusals
the typed check cannot see (`Shape`), and the schedule's facts (`matches_of`); `DeployedOpeningLoop.lean`, the deployed
lane rounds (`challenges_run`), a level's claim, queries and paths (`level_tracks`, `merkle_level`, `enforced_level`)
and the level loop beside the typed fold (`loop_run`).
`OpeningRing.lean`, the opening's numbers K as a commutative ring; `OpeningRounds.lean`, the lane rounds' law
(`rounds_correct`); `OpeningSample.lean`, an out-of-domain sample's law (`sample_correct`); `OpeningAsk.lean`, a level's commitment and
queries' law (`ask_correct`); `OpeningFold.lean`, `OpeningWeight.lean` and `OpeningPieces.lean`, the honest weight
through the levels and `residual`'s pieces; `OpeningResidual.lean`, the last weight's law (`residual_correct`);
`OpeningJoin.lean`, `OpeningShape.lean` and `OpeningLevels.lean`, the check's claim, caps and paths beside the honest
prover's levels (`join_tracks`, `level_tracks`, `levels_track`); `OpeningLaw.lean`, the opening's law (`opening_holds`);
`SessionLaw.lean`, the composed laws: the honest repetition passes its check and Flock accepts the honest session
(`repetition_correct`, `session_correct`).
`RingSwitchPhase.lean`, the batched basis's entries (`switchBasis_get`) and the ring switch's law, the top's
`RingSwitchCorrect` (`ringSwitch_correct`).
`DeployedRingSwitch.lean`, the deployed ring switch accepts what the typed check accepts, and hands its opening the typed
total and coins, and the batched basis its opening extends (`ringSwitch_accepts`,
`basis_eq_typed`, `basis_at`), at the deployed packing (`DeployedPacking.lean`: `packing_facts`).
`LinkPhase.lean`, the link's law, the top's `LinkCorrect` (`link_correct`).
`DeployedLink.lean`, the deployed link claims are the typed ones, where the regions are (`extraClaims_link`).
`DeployedChain.lean`, one deployed repetition's zerocheck, lincheck and ring switch read by the typed checks
(`phases_ringSwitch`).
`DeployedRows.lean`, the rows of a deployed statement's matrices as lists of columns, counted as its layout counts them
(`statementRow`, `statementRow_count`).
`DeployedConstraints.lean`, the constraints a deployed statement stands for, realized by its circuit fold and with its
regions (`constraintsOf`, `constraints_fold`, `constraintsOf_regions`).
`DeployedRepetition.lean`, an accepting deployed repetition up to its opening, read by the typed `checkRepetition`
(`repetition_run`, `setup_wf`).
`DeployedSetup.lean`, the deployed setup checks the slot types the lincheck folds (`setup_slots`).
`DeployedPhasesConverse.lean`, the typed checks of the three phases make the deployed phases accept, on a record that
answers them (`phases_accept`, `statement_phases_accept`).
`RingSwitchEvents.lean`, the ring switch's seven coins, its batch coins and its cover (`point_apart`, `hits_linear`,
`ringSwitch_cover`).
`RingSwitchMasked.lean`, the ring switch's check behind the pads is the check in the clear (`masked_checkRingSwitch`).
`DeployedSession.lean`, an accepted deployed session read by the typed session's check (`sessionResponse`,
`sessionCoins`, `session_run`); `DeployedSessionFrames.lean`, the bytes the phases frame and the typed coins of a record
that fits a coin array (`phaseBytes`, `phases_answered`); `DeployedSessionConverse.lean`, the typed check runs the
deployed repetitions over coin arrays (`repetition_runs`, `session_runs`).
`PadsLaw.lean`, the pads: every slot its own pad, the read cover at the pads is the response, and the zerocheck's,
lincheck's and ring switch's checks on it are the checks in the clear (`Slot.index_injective`, `eval_read_cover`,
`read_checkZerocheck`, `read_checkLincheck`, `read_checkRingSwitch`); the product row and an equation routed through a
sent number (`row_holds`, `through_holds`). `InnerLaw.lean`, the inner argument's law (`inner_correct`,
`padsRoot_climb`). `DeployedForms.lean`, the deployed masked verifier's forms, rows and pad layout as the typed ones
(`FormIs`, `RowsAre`, `layoutOf`); `DeployedSteps.lean`, one step of a deployed run as an equivalence (`check_iff`,
`squeeze_iff`, `sample_iff`, `loop_iff`); `DeployedInnerRows.lean` and `DeployedInner.lean`, the deployed inner check on
the typed rows accepts exactly where the typed one does (`triple_deployed`, `inner_run_iff`, `inner_iff`);
`DeployedInnerFrames.lean`, it runs on every record that fits a coin array and the bytes it frames (`inner_answered`,
`innerCoins_agree`, `inner_runs`). `DeployedMaskedFront*.lean`, the deployed masked front in three spans
(`replay_split`): its zerocheck and lincheck spans leave the typed checks' forms (`zcSpan_run`, `zcSpan_runs`,
`lincheckSpan_run`, `lincheckSpan_runs`), and its ring switch span runs exactly where the
link claims' equations hold (`switchSpan_run`, `switchSpan_runs`); in turn, the whole
front, both ways (`front_run`, `front_runs`).
`DeployedHiddenLevel.lean`, masked Flock's opening read from the deployed one (`hiddenResponse`, `hiddenCoins`,
`hiddenOpenings`), and the masked schedule's facts (`hiddenMatches_of`);
`DeployedHiddenPad.lean`, `DeployedHiddenLanes.lean` and `DeployedHiddenForward.lean`, its padding, lane rounds and level
0's claim (`padAt_deployed`, `lanes_runZ`, `hidden_tracks`); `DeployedHiddenStart.lean`, `DeployedHiddenCheck.lean`,
`DeployedHiddenRun.lean`, `DeployedHiddenRows.lean` and `DeployedHidden.lean`, where the deployed masked opening accepts,
the typed one does and its rows are the hand-over's (`hidden_rows`, `hidden_run`).
`MaskedFrontLaw.lean`, the masked front's law (`maskedFront_correct`).
`Verify.lean`, the typed check as a verifier of the deployed bytes (`verifyBytes`); `VerifyRounds.lean` and
`VerifyCounts.lean`, the coins a run's frames ask for and the counts an accepted run's rounds have
(`counted_of_emitted`); `VerifySession.lean`, the deployed verdict check by check
(`verify_one_iff`); `VerifyForward.lean`, `VerifyConverse.lean` and `VerifyEqual.lean`, the two verifiers accept the same
bytes (`verifyBytes_of_verify`, `verify_of_verifyBytes`, `verifyBytes_iff`, `verifyBytes_iff_setup`,
`verifyBytes_refines_hm96`); `VerifyReport.lean`, the same tests naming the one that refuses
(`verifyReport_isOk`); `VerifyPlain.lean`, the profile's entry point (`verify`, `verify_isOk`);
`VerifyHeadlines.lean`, the plain headlines with that verifier deciding (`typed_complete_of_fitted_play`,
`typed_sound_of_setting_play`, `typed_knowledge_sound_of_setting_play`).
`Hidden.lean`, a mask slot's fill and the hidden rows (`fill_correct`, `fill_links`, `hiddenRow_correct`,
`hiddenRow_unpadded`); `OpeningHidden*.lean`, the masked opening's law (`hidden_holds`) and its check behind the pads
(`masked_checkHidden`).
`MaskedRepetitionLaw.lean`, the masked repetition's (`maskedRepetition_answers`); `MaskedSessionLaw.lean`, the masked
session's (`masked_session_correct`) and where its prover answers (`masked_session_answers`).
`Completeness.lean` and `MaskedCompleteness.lean`, how many uniform draws reject the honest session (`completeness`,
`masked_completeness`); `CompletenessAt.lean`, both at the deployed field (`completeness_at`,
`masked_completeness_at`), at most 2^-122 (`completeness_at_pow`, `masked_completeness_at_pow`).
`Statement*.lean`, the constraints of a circuit statement (`encode_correct`, `decode_correct`, `regions_whole`,
`maskSlot_unread`), and completeness for it with no hypothesis but its size (`statement_complete`,
`masked_statement_complete`); `Example/Run.lean`, a seven-gate statement run through `session` and `flock`
(`Example.run`, `Example.session_block`).
`DeployedMaskedFrontContract.lean`, what the masked session takes of the deployed masked front (`FrontRun`, `FrontRuns`).
`DeployedMaskedOpeningContract.lean`, what it takes of the deployed masked opening (`OpeningRun`, `OpeningRuns`);
`DeployedMaskedOpening.lean`, the first proved (`opening_run`), the second from the opening's converse
(`openingRuns_of`).
`MaskedVerify.lean`, the typed masked check as a verifier of the deployed bytes (`maskedVerifyBytes`);
`MaskedVerifySession.lean`, the deployed masked verdict check by check (`zk_verify_one_iff`); `MaskedVerifyRounds.lean`
and `MaskedVerifyCounts.lean`, a repetition's program piece by piece and the coins its frames ask for
(`maskedProg_parts`, `counts_of_framed`); `MaskedVerifyForward.lean`, what the deployed masked verifier accepts the
typed one accepts (`maskedVerifyBytes_of_verify`); `MaskedVerifyConverse.lean` and `MaskedVerifyEqual.lean`, given the
opening's converse (`MaskedPieces`, a hypothesis here and below), they accept the same bytes (`maskedVerifyBytes_iff`);
`MaskedVerifyReport.lean`, the same tests naming the one that refuses;
`MaskedVerifyEntry.lean`, the masked profile's entry point (`maskedVerify`, `maskedVerify_isOk`);
`MaskedVerifyTables.lean`, that entry point computed from tables, the one to run (`maskedVerifyTables_eq`);
`MaskedVerifyHeadlines.lean`, the masked headlines with that verifier deciding, under the same hypothesis
(`masked_complete_of_fitted_play`, `masked_sound_of_setting_play`, `masked_knowledge_sound_of_setting_play`, `masked_shvzk_of_fitted_play`).
`HonestCoins.lean`, every draw's width (`sessionDraws_widths`) and the coins the honest prover completes from the draws so
far (`completeCoins_mixed`); `HonestLaw.lean`, the honest prover's run of the conversation (`honest_law`);
`ConversationCompleteness.lean`, completeness of that run, at a circuit statement on all but 2^-122 of the uniform draws
(`conversation_complete`, `conversation_statement_complete`).
-/
