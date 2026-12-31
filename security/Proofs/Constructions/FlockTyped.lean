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
import Proofs.Constructions.FlockTyped.DeployedHiddenRuns
import Proofs.Constructions.FlockTyped.DeployedHiddenConverseFold
import Proofs.Constructions.FlockTyped.DeployedHiddenConversePaths
import Proofs.Constructions.FlockTyped.DeployedHiddenConverseStart
import Proofs.Constructions.FlockTyped.DeployedHiddenConverse
import Proofs.Constructions.FlockTyped.DeployedHiddenOpening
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
import Proofs.Constructions.FlockTyped.ZkTable
import Proofs.Constructions.FlockTyped.ZkSlicesAffine
import Proofs.Constructions.FlockTyped.ZkLinkSlices
import Proofs.Constructions.FlockTyped.ZkTableAt
import Proofs.Constructions.FlockTyped.ZkAssemble
import Proofs.Constructions.FlockTyped.ZkHeadline
import Proofs.Constructions.FlockTyped.ZkSlots
import Proofs.Constructions.FlockTyped.ZkPre
import Proofs.Constructions.FlockTyped.ZkMaskSlices
import Proofs.Constructions.FlockTyped.ZkInner
import Proofs.Constructions.FlockTyped.ZkMasked
import Proofs.Constructions.FlockTyped.ZkLevels
import Proofs.Constructions.FlockTyped.ZkHonest
import Proofs.Constructions.FlockTyped.ZkPositions
import Proofs.Constructions.FlockTyped.ZkHonestLink
import Proofs.Constructions.FlockTyped.ZkHonestPointwise
import Proofs.Constructions.FlockTyped.ZkWindowEquiv
import Proofs.Constructions.FlockTyped.ZkWindowSplits
import Proofs.Constructions.FlockTyped.ZkSimPointwise
import Proofs.Constructions.FlockTyped.ZkSimSplit
import Proofs.Constructions.FlockTyped.ZkPadding
import Proofs.Constructions.FlockTyped.ZkRank
import Proofs.Constructions.FlockTyped.ZkSimulation
import Proofs.Constructions.FlockTyped.DeployedCodes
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
import Proofs.Constructions.FlockTyped.RingSwitchTablesLaw
import Proofs.Constructions.FlockTyped.SessionTablesLaw
import Proofs.Constructions.FlockTyped.FoldedSides
import Proofs.Constructions.FlockTyped.VerifyTables
import Proofs.Constructions.FlockTyped.MaskedVerifyHeadlines
import Proofs.Constructions.FlockTyped.DeployedForms
import Proofs.Constructions.FlockTyped.DeployedSteps
import Proofs.Constructions.FlockTyped.DeployedInner
import Proofs.Constructions.FlockTyped.DeployedInnerFrames
import Proofs.Constructions.FlockTyped.TurnsLaw
import Proofs.Constructions.FlockTyped.FormatLaw
import Proofs.Constructions.FlockTyped.PhaseLaw
import Proofs.Constructions.FlockTyped.FrontOrder
import Proofs.Constructions.FlockTyped.DrawsBack
import Proofs.Constructions.FlockTyped.ConversationLaw
import Proofs.Constructions.FlockTyped.CausalTurns
import Proofs.Constructions.FlockTyped.OpeningLevelsAgree
import Proofs.Constructions.FlockTyped.OpeningCausal
import Proofs.Constructions.FlockTyped.FrontCausal
import Proofs.Constructions.FlockTyped.SessionCausal
import Proofs.Constructions.FlockTyped.HonestRun
import Proofs.Constructions.FlockTyped.OpeningPhaseLaw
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
import Proofs.Constructions.FlockTyped.Example.Converse
import Proofs.Constructions.FlockTyped.Example.Masked
import Proofs.Constructions.FlockTyped.Completeness
import Proofs.Constructions.FlockTyped.MaskedCompleteness
import Proofs.Constructions.FlockTyped.CompletenessAt
import Proofs.Constructions.FlockTyped.StatementCompleteness
import Proofs.Constructions.FlockTyped.HonestCoins
import Proofs.Constructions.FlockTyped.HonestLaw
import Proofs.Constructions.FlockTyped.ConversationCompleteness
import Proofs.Constructions.FlockTyped.StopRun
import Proofs.Constructions.FlockTyped.MaskedBack
import Proofs.Constructions.FlockTyped.MaskedCoins
import Proofs.Constructions.FlockTyped.MaskedCausal
import Proofs.Constructions.FlockTyped.MaskedStops
import Proofs.Constructions.FlockTyped.DeployedCodecs
import Proofs.Constructions.FlockTyped.MaskedHonestLaw
import Proofs.Constructions.FlockTyped.MaskedConversationCompleteness
import Proofs.Constructions.FlockTyped.MaskRanked
import Proofs.Constructions.FlockTyped.Counts.Spread
import Proofs.Constructions.FlockTyped.RankCount
import Proofs.Constructions.FlockTyped.MaskedStatementClosed
import Proofs.Constructions.FlockTyped.DeployedMaskedFront
import Proofs.Constructions.FlockTyped.DeployedMaskedFrontConverse
import Proofs.Constructions.FlockTyped.Counts.Apart
import Proofs.Constructions.FlockTyped.Counts.Reruns
import Proofs.Constructions.FlockTyped.Counts.Blocks
import Proofs.Constructions.FlockTyped.Counts.Fibers
import Proofs.Constructions.FlockTyped.Counts.Strata
import Proofs.Constructions.FlockTyped.SoundSkeleton
import Proofs.Constructions.FlockTyped.SoundBounds
import Proofs.Constructions.FlockTyped.LinkSound
import Proofs.Constructions.FlockTyped.FrontCover
import Proofs.Constructions.FlockTyped.FrontCount
import Proofs.Constructions.FlockTyped.FrontSound
import Proofs.Constructions.FlockTyped.OpeningFoldSplit
import Proofs.Constructions.FlockTyped.OpeningSound
import Proofs.Constructions.FlockTyped.OpeningLastLevel
import Proofs.Constructions.FlockTyped.OpeningLanesFold
import Proofs.Constructions.FlockTyped.OpeningQueryBlock
import Proofs.Constructions.FlockTyped.OpeningQueryWeight
import Proofs.Constructions.FlockTyped.OpeningQueries
import Proofs.Constructions.FlockTyped.OpeningRows
import Proofs.Constructions.FlockTyped.OpeningOrder
import Proofs.Constructions.FlockTyped.OpeningFoldsMiss
import Proofs.Constructions.FlockTyped.OpeningLanesCount
import Proofs.Constructions.FlockTyped.OpeningLanesRun
import Proofs.Constructions.FlockTyped.OpeningCarried
import Proofs.Constructions.FlockTyped.OpeningLanesSum
import Proofs.Constructions.FlockTyped.OpeningSamplesCount
import Proofs.Constructions.FlockTyped.OpeningSamplesRun
import Proofs.Constructions.FlockTyped.OpeningOutOfDomain
import Proofs.Constructions.FlockTyped.OpeningFirstSample
import Proofs.Constructions.FlockTyped.OpeningQueriesRun
import Proofs.Constructions.FlockTyped.OpeningQueryOrder
import Proofs.Constructions.FlockTyped.OpeningLastQueries
import Proofs.Constructions.FlockTyped.DeployedCoins
import Proofs.Constructions.FlockTyped.ExtractionSound
import Proofs.Constructions.FlockTyped.MerkleBinding
import Proofs.Constructions.FlockTyped.Plurality
import Proofs.Constructions.FlockTyped.UnboundCount
import Proofs.Constructions.FlockTyped.CapOrder
import Proofs.Constructions.FlockTyped.UnboundRun
import Proofs.Constructions.FlockTyped.ConversationRoot
import Proofs.Constructions.FlockTyped.ConversationSound
import Proofs.Constructions.FlockTyped.ConversationListSize
import Proofs.Constructions.FlockTyped.OpeningCoinBlocks
import Proofs.Constructions.FlockTyped.OpeningSoundRun
import Proofs.Constructions.FlockTyped.DeployedSkip
import Proofs.Constructions.FlockTyped.DeployedLevels
import Proofs.Constructions.FlockTyped.DeployedListSize
import Proofs.Constructions.FlockTyped.DeployedOpeningSound
import Proofs.Constructions.FlockTyped.DeployedErrors
import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound
import Proofs.Constructions.FlockTyped.StatementOut
import Proofs.Constructions.FlockTyped.BytesKnowledgeSound

/-!
# The proofs about Flock and masked Flock

What `experimental/constructions/FlockTyped.lean` states is proved here, except `KnowledgeSoundness`, which follows from
named counts not all proved. A line is a group of files, what it proves, and its headline theorems.

## The kit
* `Algebra/*`: folds as sums, the library's sums, the equality weights (`eqAt_sum`).
* `Counts/*`: the draws of coins and how many of them an event takes (`hits_coin`, `hits_block`, `hits_linear`,
  `hits_dependent`); a false claim turned true over rounds (`rounds_sound`); a form of two blocks of coordinates
  (`hits_eqAt_apart`); a fresh draw alone in an event among reruns (`fresh_alone_any`); a block of coins beside the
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
* `InnerLaw`: the inner argument's law (`inner_correct`).
* `MaskedFrontLaw`, `MaskedRepetitionLaw`, `MaskedSessionLaw`: the check accepts every honest masked session, and where
  the prover answers (`maskedFront_correct`, `masked_session_correct`, `masked_session_answers`).

## The conversation
* `TurnsLaw`, `DrawsBack`, `ConversationLaw`: the session's phase at the schedule's lengths, its messages and draws read
  back (`readSession_back`, `readSessionCoins_back`); the run against any prover: accepted exactly where its response
  reads and `flock` accepts it (`run_law`), its messages in the order of the draws (`order_law`, `session_order`).
* `FormatLaw`, `PhaseLists`, `PhaseLaw`, `FrontOrder`: every phase's messages and draws counted and read back
  (`Phase.replied`, `Phase.drawn`), where its formats read back what they write: the front's do (`front_backs`).
* `OpeningPhaseLaw`: the opening's phase, at the schedule's lengths (`openingPhase_fits`, `openingPhase_shaped`,
  `openingPhase_backs`).
* `CausalTurns`, `OpeningLevelsAgree`, `OpeningCausal`, `FrontCausal`, `SessionCausal`: each honest message reads only the
  coins before it (`front_causal`, `opening_causal`, `session_causal`); any prover's response, filled from its moves'
  messages (`send_shape`), likewise (`Phase.fill_follows`, `Phase.fill_reads`).
* `HonestRun`, `HonestCoins`, `HonestLaw`: the honest prover's run is the honest session (`honest_law`); a
  run replayed from its messages is the run (`replay_run`).
* `MaskedDrawsBack`, `MaskedConversationLaw`: the masked session's phase, at the deployed lengths, and the same for masked
  Flock's run against any prover (`masked_draws_back`, `masked_run_law`, `masked_session_order`).
* `StopRun`: a prover that stops: its messages before the stop are fixed by the draws before each (`sentBefore_agrees`).
* `MaskedBack`: the masked response read back from its messages (`readMaskedSession_back`, `hiddenOpening_shaped`).
* `MaskedCoins`: the coins the masked honest prover completes from the draws so far (`completeMaskedCoins_mixed`).
* `MaskedCausal`: the masked session's answer reads only the coins before each message (`maskedSession_agrees`).
* `MaskedStops`: the masked prover's stop at each move reads only the coins drawn by it, and it stops at some move
  exactly where the coins stop it (`MaskedSessionCoins.stopsAt_fixed`, `stopsAt_iff`).
* `MaskedHonestLaw`: the masked honest prover's run is the masked session's answer, or refused where the coins stop it
  (`masked_honest_law`).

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
  (`verifyBytes_iff`, `verifyBytes_iff_setup`, `verifyBytes_refines_hm96`), and the plain headlines with it deciding
  (`typed_complete_of_fitted_play`, `typed_sound_of_setting_play`, `typed_knowledge_sound_of_setting_play`).
* `DeployedForms`, `DeployedSteps`, `DeployedInner*`: the forms in the pads and the inner check, both ways
  (`inner_run_iff`, `inner_iff`, `inner_runs`).
* `DeployedMaskedFront*`: the masked front, both ways (`front_run`, `front_runs`).
* `DeployedHidden*`, `DeployedMaskedOpening*`: the masked opening, both ways (`hidden_run`, `hidden_runs`), and at the
  ring switch's basis (`opening_run`, `opening_runs`).
* `MaskedVerify*`: at a well-formed statement of one table, not wide-leaf, `maskedVerifyBytes` accepts exactly the bytes
  the deployed masked verifier does (`maskedVerifyBytes_of_verify`, `maskedVerifyBytes_iff`), and the masked headlines
  with it deciding (`masked_complete_of_fitted_play`, `masked_sound_of_setting_play`,
  `masked_knowledge_sound_of_setting_play`, `masked_shvzk_of_fitted_play`).
* `FoldedSides`, `RingSwitchTablesLaw`, `SessionTablesLaw`, `VerifyTables`, `MaskedVerifyTables`: both
  verifiers computed from tables, the ones to run, are the same functions (`foldedRowSides_eq`, `switchedBasis_eq`,
  `verifyTables_eq`, `maskedVerifyTables_eq`).

## Knowledge soundness
* `SoundSkeleton`, `SoundBounds`: the headline from named counts, and in shares (`knowledge_sound`,
  `knowledge_sound_bounded`).
* `FrontCover`, `FrontCount`: the front's cover and its events counted over its coins (`front_cover`, `front_count`).
* `FrontSound`: the skeleton's `FrontSound` at any prover's run of the conversation, its front messages functions of
  the coins before them (`front_sound`).
* `LinkSound`, `OpeningFoldSplit`, `OpeningSound`, `OpeningLastLevel`: the link's and the opening's counts
  (`link_sound`, `link_sound_deployed`, `foldProximity_of`, `opening_sound`, `lastLevel_zero`).
* `OpeningLanesFold`: a level's lane coins fold its word at the deployed field but on few coins (`lanesFold`).
* `Counts/Strata`, `Counts/Fibers`, `OpeningQueryBlock`, `OpeningQueryWeight`, `OpeningQueries`: the queries' count at a
  level, at fixed coins before them (`queries_block`, `hits_far`, `next_claim`, `queries_prefix`, `hits_strata_miss`,
  `hits_fiber`).
* `OpeningRows`: an accepted opening's rows are its words at the queries' positions (`rows_words`).
* `OpeningOrder`: any prover's opening follows the coins (`openingAt_follows`, `responses_follow`), level by level
  (`level_follows`, `fold_cut`); the coins before a level's lanes fix its word and the weight there
  (`lanes_coinsBefore`, `word_coinsBefore`, `weight_fixed`).
* `CapOrder`: at any prover's run of the conversation, a cap above level 0 is read from the close before it and fixed
  by the coins before that move (`cap_read`, `cap_fixed`).
* `OpeningFoldsMiss`: `FoldsMiss` at any prover's run, from the lane coins' count (`foldsMiss`).
* `OpeningLanesCount`: a claim off a front's sum put on the halved front's by the lane rounds, counted (`lanes_count`).
* `OpeningLanesRun`, `OpeningCarried`: any prover's lane messages as functions of the lane coins before them, the
  check's state before a level's lanes fixed by the coins before them, and each fold's round messages, where the bit
  holds, its level's lanes (`laneMsg_causal`, `laneMsg_response`, `head_fixed`, `rows_pinned`, `carriedAt_congr`,
  `checkOpening_sends`).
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
* `ConversationRoot`, `ConversationSound`: the conversation's root is one on every coins, and its knowledge soundness
  (`response_rooted`, `conversation_knowledge_sound`), its front counted (`conversation_knowledge_sound_front`), and
  at the decoder that searches every table, with no bound on the extractor's time (`conversation_sound_exhaustive`;
  its `size` is the list size on tables, not `ListSize` on level words).
* `ConversationListSize`: distinct tables pack apart, the list size on tables from `ListSize` at level 0, and the
  exhaustive soundness at `ListSize` (`packed_ne`, `size_of_listSize`, `conversation_sound_exhaustive_listSize`).
* `OpeningCoinBlocks`: the opening's coins as one product of blocks, each block splitting the repetitions' coins, and
  every coins of it of the schedule's lengths (`splits_blocksProduct`, `splits_slot`, `splits_batch`, `splits_lanes`,
  `splits_samples`, `splits_query`, `fit_repetitionProduct`).
* `OpeningSoundRun`: the opening's count at any prover's run with its bound explicit, the queries' two counts
  `queries_sound_conversation`'s and `lastQueries_conversation`'s, and the exhaustive soundness at it
  (`openingBound`, `splits_lastQuery`, `opening_sound_run`, `conversation_sound_exhaustive_run`).
* `DeployedOpeningSound`: both at the deployed parameters and a circuit statement, the checks on the parameters
  discharged, the radius and lists the model's (`levels_good`, `m_range`, `within_radAt`,
  `Deployed.opening_sound_deployed`, `Deployed.conversation_sound_exhaustive_deployed`).
* `DeployedErrors`: the deployed errors at most 2^-200 of the tuples, from each block's share
  (`Deployed.errors_small_of`, `Deployed.errors_small`).
* `DeployedLevels`: the deployed levels good as the model's, the deployed radius within the model's and the lists
  (`levels_good`, `radAt`, `within_radAt`, `listAt`).
* `DeployedListSize`: `ListSize` at the deployed radius and lists, from the older tree's Johnson bound
  (`Deployed.close_of_near`, `Deployed.listSize`).
* `DeployedKnowledgeSound`: the knowledge soundness in shares there, for any prover, the unbound and the reruns' counts
  proved (`Deployed.knowledge_sound_deployed`).
* `StatementOut`, `BytesKnowledgeSound`: a circuit statement's constraints as a deployed statement that no circuit file
  sets up (`stmtOut`, `constraintsOf_stmtOut`), and the knowledge soundness in shares with the deployed bytes verifier
  accepting (`Deployed.bytes_knowledge_sound`).
* `DeployedSkip`: the skip domain's polynomials from interpolation at its nodes, at the deployed skip domain
  (`skipPolynomials_of_nodes`, `Deployed.skipPolynomials` at `skipPoints`, `skipW`, `skipO`, `skipV`).

## Circuit statements
* `StatementRows`, `StatementLayout`, `StatementLaw`, `StatementMask`: the constraints of a statement are the statement
  (`encode_correct`, `decode_correct`, `regions_whole`, `maskSlot_unread`).
* `Example/Run`: a seven-gate statement run through `session` and `flock` (`Example.run`, `Example.session_block`).
* `Example/Converse`: its honest session's messages replayed through `conversation`, which is the honest prover's run
  (`Example.replay_honest`).
* `Example/Masked`: the statement run through `maskedSession` and `maskedFlock` (`Example.runMasked`,
  `Example.maskedSession_block`), at a tape that holds the salts (`Example.maskedTape_salted`).

## Completeness
* `Completeness`: how many uniform draws reject the honest session (`completeness`).
* `MaskedCompleteness`: the same of the masked session, over uniform coins and any given tapes that hold the salts, the
  draws where the mask slot's rank test fails counted apart (`masked_completeness`).
* `CompletenessAt`: both at the deployed field (`completeness_at_pow`, `masked_completeness_at_pow`).
* `StatementCompleteness`: at a circuit statement (`statement_complete`, `masked_statement_complete`).
* `ConversationCompleteness`: of the conversation's run (`conversation_complete`, `conversation_statement_complete`).
* `DeployedCodecs`: at the deployed codecs (`deployed_codecs`, `conversation_statement_complete_deployed`).
* `MaskedConversationCompleteness`: of the masked conversation's run (`masked_conversation_complete`,
  `masked_conversation_statement_complete`).
* `MaskRanked`: the rank test is the span of the claims' weights over the slot's words (`columnsIndependent_iff`,
  `maskRanked_iff`), and at the deployed field it is `maskRankOk` (`Deployed.maskRanked_iff_maskRankOk`).
* `RankCount`: the rank test's count at the deployed field (`Deployed.rankFails_count`).
* `MaskedStatementClosed`: masked Flock's completeness for circuit statements with a closed error
  (`masked_statement_complete_closed`, `masked_conversation_statement_complete_closed`).

## Zero knowledge
* `Zk*`: masked Flock's session and its simulator through the zero-knowledge core's one table (`masked_flock_zk`).
* `ZkSimulation`: `Simulation` over uniform windows, `StatClose` at one ε for all coins (`masked_flock_simulation`,
  `Deployed.masked_flock_simulation`); a covered statement (`covered_witness`).
-/
