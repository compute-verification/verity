module

public import Proofs.Constructions.Binding
public import Proofs.Constructions.Sha512
public import Proofs.Constructions.Hm96
public import Proofs.Constructions.MerkleExchange

/-!
# The constructions

A construction is one protocol, written as a graph in Core's language, together with what its acceptance establishes.
Each has a library, `experimental/constructions/<Name>/`, which holds no Mathlib. Its entry,
`experimental/constructions/<Name>.lean`, is the place where the protocol, the headline and every hypothesis are stated:
what is fixed before each challenge, what acceptance establishes, about one execution or as a count over executions, and
how Verity uses it. A package here holds what reads the deployed check of the same construction: its `Refines.lean`,
which ties that check to the library's, the files `Refines.lean` reads, and checks of other deployed executables.

| Library, `experimental/constructions/` | Implements | Headline | Refinement, in this directory |
|---|---|---|---|
| `PearlPlus.lean` | proof of useful work | `headline` | `refines_declared`, `PearlPlus/Refines.lean`; `refines_excluded` and `converse_tile`, `PearlPlus/Refines.lean`; `deployed_sound` and `deployed_count`, `PearlPlus/RefinesProver.lean`; `salt_of_declaration`, `PearlPlus/Passes.lean`; `sound_play_joint_declared`, `PearlPlus/General.lean`; open: `AdmissibleForms`, `HonestRunAccepted`, `Constructions/PearlPlus/Open.lean`; `deployed_sampleBelow` in `PearlPlus/RefinesHonest.lean` and `opened_product` in `PearlPlus/Correct.lean` |
| `PoUS.lean` | proof of useful space | `headline_runs` | `refines`, `PoUS/Refines.lean` |
| `PoUB.lean` | proof of useful bandwidth, by sketch receipts | `headline` | `refines`, `PoUB/RefinesSession.lean`; `refines_decoded`, `PoUB/RefinesDecoded.lean`; `samplerFair`, `deployed_headline`, `PoUB/RefinesSampler.lean`; `bridge`, `PoUB/RefinesProver.lean`; `deployed_point`, `PoUB/RefinesPooled.lean`; `pooled_count`, `credited_point`, `PoUB/RefinesPooled.lean` |
| `Network.lean` | network accounting, by attested records | `headline` | `refines`, `Network/Refines.lean` |
| `Policy.lean` | the inference-only policy check | `accepts_iff` | `refines_iff`, `play_refines`, `Policy/Refines.lean` |
| `Registration.lean` | the registration log check | `head_binds` | `refines_iff`, `play_refines`, `Registration/Refines.lean` |
| `Wipe.lean` | the memory attester's wipe | `headline` | `refines`, `publishes`, `counted_publishes`, `Wipe/Refines.lean` |
| `ForcedReads.lean` | memory traffic forced by keyed reads | `headline_rules` | none: it has no deployed check |
| `Spot.lean` | SPOT over any number of stages | `headline` | none: it is a proposal for Core |

Flock's library is `Flock.lean`; its proofs are in `Proofs/Constructions/Flock/`:

| Construction | Implements | Protocol | What acceptance establishes, against any prover | Honest accepted run |
|---|---|---|---|---|
| Flock, `Proofs/Constructions/Flock.lean` | an argument that one circuit is locally correct against commitments to its inputs and outputs | `graphWith Plain.ops`, `Constructions/Flock/Play.lean` | `sound_of_setting_play`, `knowledge_sound_of_setting_play`; `complete_of_fitted_play` | the fixture run, `experimental/evidence/flock/argument.sh`, outside the kernel |
| masked Flock, `Proofs/Constructions/Flock/Masked/Play.lean` | Flock with the verifier's view simulated for an honest verifier | `graphWith Masked.ops` | `sound_of_masked_setting_play`, `knowledge_sound_of_masked_setting_play`, `complete_of_masked_fitted_play` (`Masked/PlayComplete.lean`); `shvzk_of_masked_fitted_play` | no fixture run: the masked schedule starts at 2^25 rows; `Witness/Instance.lean` proves completeness at one concrete profile and witness |
| SPOT over Flock, `Proofs/Constructions/Flock/Spot/Leaves.lean` | SPOT over any sequence of stages with Flock as its argument | `Constructions.Spot.spot` with `moves` (`Spot/Protocol.lean`) for every request; Core's `Rounds.spot` at `Constructions.Spot.coreStages` | `spot_flock` (a count over every sequence of challenges, the coins and the extractor's seed, against any prover): one minus the design's coverage, Flock's knowledge count, and collisions returned; `spot_flock_registered`: 31/32 at sixteen blocks of two; `Reads` of Core's request still to be proved | none on Core's graph; `argument.sh` runs the registered session |

Composition is function application: SPOT takes an argument and a sampling design, and knows nothing of Flock.
`Constructions.Spot.spot` takes Flock's session as its argument in `Constructions/Flock/Spot/`: `spot_flock` bounds the runs Core's
`play` of the composed graph accepts, in extraction form. Core's `Coverage.sound` does not apply as stated: it
assumes the opening relation binding, which is false of all openings of a hash commitment (`Spot/NotBinding.lean`,
`not_binding`).

This file imports only what the packages share. Each package is a root of the library and builds by name
(`lake build Proofs.Constructions.Policy`, and so on); no file imports them all. Lean maps every imported file, and one
that imports all the packages sits within one percent of Linux's default limit on mappings (`vm.max_map_count`, 65,530),
because the deployed definitions import all of Mathlib (`Definitions/Core/Interaction.lean` and four others).

## Every deployed check, by the configuration that runs it

The tables above are the constructions. The one below is the inventory of deployed verifiers behind them, including the
variants no configuration runs, with what the packages here prove of each; "open" is a stated `Prop` still to be proved.

| Construction | Executable verifier | Run by which configuration | JSON the check reads | Relation | Soundness, and its error | Completeness | Open |
|---|---|---|---|---|---|---|---|
| `Policy` | `InferenceOnlyVerifier.Protocol.check` | **this check**: `policyOf`, in remote's and onsite's lists | `Flock.JsonParse` | `Statement.Holds` | `sound`: 0, at limits the auditor fixed and gates within the width bound | `complete`, `accepts_iff` | none |
| `Registration` | `Core.Registration.check` | **none**: no list has it; its executable, `core-registration`, is called by tests alone | none | `Holds` | `sound`: 0 | `complete`, of a log with no configuration item | `DocketLogged` |
| `PoUS` | `PousVerifier.RunProtocol.check` | **this check**, on the run's case: `space`, in onsite's list. `sound` holds at every point; `storage` is at `Run.DEPLOYED`, which no configuration sets; at the list's point an accept certifies nothing (`certify_list`) | none | `Relation` | `relation_or_break`: 0, or a break. `storage`: `1% + 2^-128` an audit, on the conjecture `P2RingAuditSecure`, a hardware bound (`DeviceModel`) and the ring game's tie to the audit (`Instantiates`); the last two hold with an accept, on `PrimeP16448`, or a collision (`Pous.Period.SecurityProofs.periodHeld_certified`). At the list's point no bound below `38/100` (`list_drop_one`) | `complete`, `complete_of_setup`, `verify_certified` | `P2RingAuditSecure`, `AnswersAreCode`, `AcceptsComplete`, `PrimeP16448` |
| `PoUS`, setup | `PousVerifier.SetupProtocol.check` | **inside this check**: onsite's list runs it as the run check's tie (`verify_setup`); alone, none | none | `SetupRelation`; the run's `Relation` gives it (`relation_setup`), not conversely (`setup_not_run`) | `setup_sound`: 0 | `setup_complete` on `AcceptsComplete`; `setup_certified` | `AcceptsComplete` |
| `PoUS`, verdict | `MemoryAttester.Judge.judge` (`MemoryAttester.verdict`) | **inside this check**: the run check's last step (`verify_verdict`); alone, the PoUS benchmark's live challenger, no list | none | `VerdictRelation`; the run's accept gives it (`verify_verdict`), not conversely (`verdict_not_run`) | `verdict_sound`, `judge_sound`: 0, or a collision or an LMS forgery | the deployed `MemoryAttester.Properties.SecurityProofs.verdict_accepted_of`; `verdict_certified` | none |
| `PoUS`, timed audit | `PousVerifier.TimedAudit.verdict` | **none**: the GPU harness's timed audit takes it as its verdict of record (`pous-timed-audit`) | `Lean.Json`'s accessors, on the parsed documents | `TimedAuditAnswers`: no key, id or device; with the run's `Relation`, one per-answer statement (`LeafAnswered`: `timed_leafAnswered`, `run_leafAnswered`) | `timed_sound`: 0, or a collision | `timed_complete` on `TimedConverse` | `TimedConverse` |
| `PoUS`, signed run | `PousVerifier.SignedRun.check` | **none**: no list or composite names `verity/pous/p2/v4/signed-run`. Its accept publishes `certified` false | none | `SignedRelation`; with the run's `Relation`, one statement (`SessionAudits`: `verify_sessionAudits`, `signed_sessionAudits`); no decoding of `C*` (`SETUP_ACCEPTED`, open in the code) | `signed_sound`: 0, or a collision or an LMS forgery; to `C*`'s leaves (`signed_leaves`, by `Merkle.pathBinds`): 0, or a node collision | `signed_accepts_iff`, `signed_complete` | none |
| `PoUS`, band chain | **none**: `band-chain/d12/v1`, Python only, the default of the codec registry (`verifier/schemes/__init__.py`) | **none**: every list runs `p2-16448/v4` | none | the ideal-permutation model's `Meets` for `chainBandSeg N (2^9) d` (`Pous.SecurityProofs.BandMultiMeetsFamily`), meant of its decode | check unverified | none | a Lean verifier; not superseded |
| `PoUS`, dense chain | **none**: `dense-chain/v1`, Python only, selectable | **none** | none | `Pous.SecurityProofs.ChainDenseMeets64`, one segment, meant of its decode | check unverified | none | a Lean verifier; not superseded |
| `PoUS`, P3 | **none**: `p3/v1`, Python only, research | **none** | none | `Pous.SecurityProofs.P3ConcreteMeets64` and its two siblings, stated of Lean's chain start, not the code's | check unverified, and no certificate | none | a Lean verifier, and the code's chain start; not superseded |
| `PoUS`, P2 v2 | **none**: `p2-16448/v2`, Python only, its ChaCha8 key expander nonconforming | **none** | none | none stated | check unverified | none | superseded by `p2-16448/v4`, the served codec, whose check is `PousVerifier`'s |
| `PearlPlus` | `PouwVerifier.PearlPlus.check` | **this check**, in remote's and onsite's lists, run as rounds (`Core.Remote.V1.workOf`; an accept of either list's run holds one of the check's: `remote_checked`, `onsite_checked`) | none | `TileEquation`, `GoodCell`, `CreditClaim` | `published_answers`: `DELTA` = 1/100 over uniform tickets, or two of the prover's answers collide, on `OneOperand`. `sound_play_joint`: `DELTA` + `η`, the sample's distance from uniform (`SampleWithin`), over both challenges | none here; `pearl-prove` evaluates an accepted run | a bound on `η` |
| `PoUB` | `Poub.P2Protocol.check` | **this check**, on the run's case: `bandwidth`, in onsite's list | `Lean.Json.parse` | `Relation` | `relation_of_accept`: 0. `present_bound`: `error`, that is `2^-40` + binding + sketch, or an LMS forgery or a SHA-512 collision. Its premises are consistent (`premises_hold`, on `Presentable`), but it is not shown small for the deployed run: `SketchRank` is proved at `2^-95` (`sketchRank_p2`), `SketchHashRandom` is met only by ideal keys, and the sketch model has 16 sign rows, tied by no premise to the registration's. `credited_point`, `relayed_credited_point`, for any deployed prover, no hash assumed: over 8,224 bytes credited for each answered receipt at `2^-40` of the attester's coins; `relayed_point`: over 2.71% of the receipts unanswered at `2^-40`. `sampling_graph_point`, on Core's graph, whose order is not the deployed session's: over 2.71% of the receipts' rows not carrying the store's block with at most `2^-40 + 6·2^-119` at `2^100` hash calls a window (`error_most`), on `cr/sha-512` | `complete`; `accept_ok`, on `Presentable` | `Presentable`, `HonestAccepted`, `ReadsCharged` |
| `PoUB`, v0 | `Poub.Protocol.check` | **none**: superseded by P2 | not read here | none stated here | the deployed `Subprotocol.SecurityProofs.lineHeldAtSubprotocol`, its own premises and bound | none | no package: its deployed proof file alone holds 65,028 of the 65,530 memory mappings a Lean process may |
| `Network`, records | `NetworkVerifier.Records.protocol.check` | **none**: its launcher is called by tests alone | none | `Relation` | `sound`: 0, or a collision or a forged certificate, where every published record is certified, at an honest attester | `complete` | `Attester.Observes`, stated of the library's attester |
| `Network`, rows | `NetworkVerifier.RowsAudit.protocol.check` | **none**: only `relay_check` calls it, and the relay accepts with it "absent" or "not-covered", so `rows_sound` covers a relay run only where its result says `lean: accepted` | none | `RowsRelation`; neither it nor `Relation` gives the other (`rows_not_relation`, `relation_not_rows`) | `rows_sound`: 0, or a collision or a forged certificate, at an honest attester | `rows_complete`, `two_runs` | none |
| `Network`, span | `NetworkVerifier.Span.protocol.check` | **none that is deployed**: `hostSpan`, in the development composite `onsite-counted`, where `verity/wipe/counted/v0` reads its count | none | `SpanHeld`; `Complete`, which `Relation` and `RowsRelation` each give (`complete_weaker`) | `span_accepts_iff`: 0. The count is of capacity, fixed by the marks (`count_marks_only`, `count_is_capacity`): the wipe's bound (`wipe_of_span`) rests on `SentWithinCapacity`, and the phase certificates add `Complete` (`span_sound`: 0, or a collision or a forged phase certificate, at an honest attester that certifies only complete records and saw the whole span and tail), which bounds bits only under `Carries` (`span_bits`) and which no deployed theorem takes | `span_accepts_iff`, `span_witness` | none |
| `Network`, period | `NetworkVerifier.Period.protocol.check` | **this check**, on the run's case: `communication`, in onsite's list | none | `PeriodFacts`, `Attested` | `period_accepts_iff`: 0 | `period_accepts_iff` | none here; the count of what a period leaks is the library's (`Explained`, `Counted`) |
| `Wipe` | `MemoryAttester.WipeSpec.check` on `WipeProtocol.protocol` | **this check**, the last of the wipe's own rounds: `wiped`, in onsite's list. Its accept certifies nothing (`certifies_nothing`) | `Flock.JsonParse` | `Relation` | `relation_or_break`: 0, or a break. `erasure`: `2^-128` + the labels' PRF advantage a wipe, on `Faithful` and an egress bound the list doesn't measure | `complete`, `premises_hold` | the PRF advantage's bound (`prf/sha-512`) |
| `Wipe`, counted | `WipeProtocol.checkCounted`, as `mkCounted` | **none that is deployed**: `countedWipe`, in the development composite `onsite-counted`, beside `hostSpan` | none | `Session`, the part of `Relation` without the coins' openings | `counted_session_or_break`: 0, or a break. `counted_erasure`: `2^-128` + the labels' PRF advantage a wipe, past the published `foreign_bits`, on `Model`; `composite_accepts`: 0. At the list's parameters the published bound exceeds the memory (`list_says_nothing`) | `counted_accepts_iff`, `model_holds` | the PRF advantage's bound (`prf/sha-512`) |

The lists are `Core.Remote.V1.list` and `Core.Onsite.list`, which `remote_list.toml` and `onsite_list.toml`
(`tools/verity/configurations/`) run; `remote.toml` and `onsite_full.toml` are refused. "JSON the check reads" is what `check`
itself calls, on values already decoded. Every protocol's decoders read bytes through `Core.canonicalJson`, over the total
`Flock.JsonParse.parse`, but for PoUS's, over `Core.Canonical`, a total reader that hands a string with an escape to
`Lean.Json.parse`. `Lean.Json.parse` is opaque to the kernel, so no accept that goes through it can be proved.

What they share: `Binding.lean`, an explicit SHA-512 collision (`Collides`); `Printed.lean`, the JSON values `Flock.canon`
prints; and `Merkle.lean`, the loop of `Merkle.verifyPath` (`climb`)
and its binding (`climb_bind`), which PoUB's store and PoUS's signed run read. Probabilities are the deployed tree's `Pouw.pr` (in `ℝ`) and
`Pous.pr` (in `ℝ≥0∞`), one uniform measure, joined by its `ResourceAccounting.pr_eq_toReal`.
-/

@[expose] public section
