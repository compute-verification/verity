import Proofs.Constructions.Binding

/-!
# The constructions

A construction is one protocol, written as a graph in Core's language, together with what its acceptance establishes.
The file at the top of each package is its entry. An entry says what is fixed before each challenge and what the prover
still chooses; what acceptance establishes, with its error and every assumption; and how Verity uses that, by a Lean
application or by naming the first hypothesis that is missing. A statement is about **one execution** (no probability)
or about a **distribution** over executions, and says which. A hypothesis is one of: none; an explicit break that the
theorem returns (a hash collision, a forged signature); an idealized primitive, named, with its error term; trust in a
named device; or a `Prop` still to be proved.

| Construction | Implements | Graph | What acceptance establishes, against any prover strategy | Honest accepted run |
|---|---|---|---|---|
| Flock, `Proofs/Flock/Argument.lean` | an argument that one circuit is locally correct against commitments to its inputs and outputs | `graphWith Plain.ops`, `Flock/Argument/Graph.lean` | `sound_of_setting_play`, `knowledge_sound_of_setting_play`, `two_stage_run_play`; `complete_of_fitted_play` | the fixture run, `experimental/evidence/flock/argument.sh`, outside the kernel |
| masked Flock, `Proofs/Flock/Argument/Masked/Play.lean` | Flock with the verifier's view simulated for an honest verifier | `graphWith Masked.ops` | `sound_of_masked_setting_play`, `knowledge_sound_of_masked_setting_play`, `complete_of_masked_fitted_play`; `shvzk_of_masked_fitted_play` | none: the masked schedule starts at 2^25 rows |
| Pearl+, `Constructions/Pouw.lean` | proof of useful work | `pearl`, `Pouw/Graph.lean` | `play_opened` (one execution); `sound_play`, `sound_play_joint` (at most 1/100 + η) | `pearl-prove`, `Pouw/Prove/` |
| PoUS, `Constructions/Pous.lean` | proof of useful space, with the P2 encoding | Core's `Rounds.pous`, `Pous/Graph.lean` | `pous_accepted`, `strategy_one_memory` (one execution, or a collision) | `Pous/Honest.lean` |
| PoUB, `Constructions/Poub.lean` | proof of useful bandwidth | Core's `Rounds.poub`, `Poub/Graph.lean` | `poub_accepted` (one execution); `sampling_play_bound`, `credited_play_bound` (a probability: over 2.71% of the receipts wrong with at most `2^-40 + 6·2^-119` at `2^100` hash calls a window, on the claim `cr/sha-512`; `Decoded` of the log still to be proved) | `Poub/Example.lean`, `Poub/ExamplePoint.lean` |
| Network, `Constructions/Network.lean` | network accounting, by signed records | Core's `Rounds.network`, `Network/Graph.lean` | `network_accepted`, `attested_sound` (one execution, on trust in the device) | `Network/Example.lean` |
| Policy, `Constructions/Policy.lean` | the inference-only policy check | `declaredPolicy`, Core's `Rounds.policyCheck`, `Policy/Graph.lean` | `play_accepted`, then `sound`, `accepts_iff` (no coin, error 0) | `satisfiable`; one accepted and one rejected run by evaluation |
| Registration, `Constructions/Registration.lean` | the registration log check | none yet: it needs a graph with the log and the declaration as two inputs | `sound`, `head_binds`; `registeredAtSetup` gives Core's premise | none |
| Wipe, `Constructions/Wipe.lean` | the memory attester's wipe | none yet: its messages come from three parties | `relation_or_break`; `erasure` on stated premises | `complete`, `premises_hold` |
| SPOT over Flock, `Proofs/Flock/Argument/Spot/Leaves.lean` | SPOT over any sequence of stages with Flock as its argument | `Spot.spot` with `moves` (`Spot/Interaction.lean`) for every request; Core's `Rounds.spot` at `Spot.coreStages` | `spot_flock` (a count over every sequence of challenges, the coins and the extractor's seed, against any prover): one minus the design's coverage, Flock's knowledge count, and collisions returned; `spot_flock_registered`: 31/32 at sixteen blocks of two; `Reads` of Core's request still to be proved | none on Core's graph; `argument.sh` runs the registered session |
| Forced memory reads, `experimental/constructions/ForcedReads.lean` | memory traffic forced by keyed reads (its own library, no Mathlib) | `ForcedReads.graph`, for any declared events | `headline` (a count over runs against the strategy a device induces, the codec's permutation and H idealized); `valley`: a share of at most `2^-126` | `ForcedReads/Honest.lean`, `Instance.lean` |

Composition is function application: SPOT takes an argument and a sampling design, and knows nothing of Flock.
`Spot.spot` takes Flock's session as its argument in `Flock/Argument/Spot/`: `spot_flock` bounds the runs Core's
`play` of the composed graph accepts, in extraction form. Core's `Coverage.sound` does not apply as stated: it
assumes the opening relation binding, which is false of all openings of a hash commitment (`Spot/NotBinding.lean`,
`not_binding`).

This file imports only what the packages share. Each package is a root of the library and builds by name
(`lake build Proofs.Constructions.Policy`, and so on); no file imports them all. Lean maps every imported file, and one
that imports all the packages sits within one percent of Linux's default limit on mappings (`vm.max_map_count`, 65,530),
because the deployed definitions import all of Mathlib (`Definitions/Core/Interaction.lean` and four others).

## Every deployed check, by the configuration that runs it

The table above is the constructions as graphs. The one below is the inventory of deployed verifiers behind them,
including the variants no configuration runs; "open" is a stated `Prop` still to be proved.

| Construction | Executable verifier | Run by which configuration | JSON the check reads | Relation | Soundness, and its error | Completeness | Open |
|---|---|---|---|---|---|---|---|
| `Policy` | `InferenceOnlyVerifier.Protocol.check` | **this check**: `policyOf`, in remote's and onsite's lists | `Flock.JsonParse` | `Statement.Holds` | `sound`: 0 | `complete`, `accepts_iff` | none |
| `Registration` | `Core.Registration.check` | **none**: no list has it; its executable, `core-registration`, is called by tests alone | none | `Holds` | `sound`: 0 | `complete` | `DocketLogged` |
| `Pous` | `PousVerifier.RunProtocol.check` | **this check**, on the run's case: `space`, in onsite's list. `sound` holds at every point; `storage` is at `Run.DEPLOYED`, which no configuration sets; at the list's point an accept certifies nothing (`certify_list`) | none | `Relation` | `relation_or_break`: 0, or a break. `storage`: `1% + 2^-128` an audit, on `P2RingAuditSecure`; its premises hold with an accept (`honest_storage`). At the list's point no bound below `38/100` (`list_drop_one`) | `complete`, `complete_of_setup`, `verify_certified` | `P2RingAuditSecure`, `AnswersAreCode`, `AcceptsComplete`, `PrimeP16448` |
| `Pous`, setup | `PousVerifier.SetupProtocol.check` | **inside this check**: onsite's list runs it as the run check's tie (`verify_setup`); alone, none | none | `SetupRelation`; the run's `Relation` gives it (`relation_setup`), not conversely (`setup_not_run`) | `setup_sound`: 0 | `setup_complete` on `AcceptsComplete`; `setup_certified` | `AcceptsComplete` |
| `Pous`, verdict | `MemoryAttester.Judge.judge` (`MemoryAttester.verdict`) | **inside this check**: the run check's last step (`verify_verdict`); alone, the PoUS benchmark's live challenger, no list | none | `VerdictRelation`; the run's accept gives it (`verify_verdict`), not conversely (`verdict_not_run`) | `verdict_sound`, `judge_sound`: 0, or a collision or an LMS forgery | `verdict_complete`, `verdict_certified` | none |
| `Pous`, timed audit | `PousVerifier.TimedAudit.verdict` | **none**: the GPU harness's timed audit takes it as its verdict of record (`pous-timed-audit`) | `Lean.Json`'s accessors, on the parsed documents | `TimedAuditAnswers`: no key, id or device; with the run's `Relation`, one per-answer statement (`LeafAnswered`: `timed_leafAnswered`, `run_leafAnswered`) | `timed_sound`: 0, or a collision | `timed_complete` on `TimedConverse` | `TimedConverse` |
| `Pous`, signed run | `PousVerifier.SignedRun.check` | **none**: no list or composite names `verity/pous/p2/v4/signed-run`. Its accept publishes `certified` false | none | `SignedRelation`; with the run's `Relation`, one statement (`SessionAudits`: `verify_sessionAudits`, `signed_sessionAudits`); no decoding of `C*` (`SETUP_ACCEPTED`, open in the code) | `signed_sound`: 0, or a collision or an LMS forgery; to `C*`'s leaves (`signed_leaves`, by `Merkle.pathBinds`): 0, or a node collision | `signed_accepts_iff`, `signed_complete` | none |
| `Pous`, band chain | **none**: `band-chain/d12/v1`, Python only, the default of the codec registry (`verifier/schemes/__init__.py`) | **none**: every list runs `p2-16448/v4` | none | the ideal-permutation model's `Meets` for `chainBandSeg N (2^9) d` (`Pous.SecurityProofs.BandMultiMeetsFamily`), meant of its decode | check unverified | none | a Lean verifier; not superseded |
| `Pous`, dense chain | **none**: `dense-chain/v1`, Python only, selectable | **none** | none | `Pous.SecurityProofs.ChainDenseMeets64`, one segment, meant of its decode | check unverified | none | a Lean verifier; not superseded |
| `Pous`, P3 | **none**: `p3/v1`, Python only, research | **none** | none | `Pous.SecurityProofs.P3ConcreteMeets64` and its two siblings, stated of Lean's chain start, not the code's | check unverified, and no certificate | none | a Lean verifier, and the code's chain start; not superseded |
| `Pous`, P2 v2 | **none**: `p2-16448/v2`, Python only, its ChaCha8 key expander nonconforming | **none** | none | none stated | check unverified | none | superseded by `p2-16448/v4`, the served codec, whose check is `PousVerifier`'s |
| `Pouw` | `PouwVerifier.PearlPlus.check` | **this check**, in remote's and onsite's lists, run as rounds (`workOf`): `remote_checked` and `onsite_checked` give its accept from theirs | none | `GoodCell`, `CreditClaim` | `published_runs`: `DELTA` = 1/100, or two of the prover's answers collide. `remote_good`, `onsite_good`: 0, or a collision. At a window record of version 1, both on `OneOperand` | `accept_of_tiles` | `AdmissibleForms`, `HonestRunAccepted` |
| `Poub` | `Poub.P2Protocol.check` | **this check**, on the run's case: `bandwidth`, in onsite's list | `Lean.Json.parse` | `Relation` | `relation_of_accept`: 0. `present_bound`: `error`, that is `2^-40` + binding + sketch, or an LMS forgery or a SHA-512 collision. Its premises are consistent (`premises_hold`, on `Presentable`), but no bound is shown small for the deployed run: `SketchRank` is proved at `2^-95` (`sketchRank_p2`), `SketchHashRandom` is met only by ideal keys, and nothing small bounds the binding term | `complete`; `accept_ok`, on `Presentable` | `Presentable`, `HonestAccepted`, `RawBindingBound`, `ReadsCharged`, `Fresh`, `Many`, `Produced`, `Located`, `Hard` |
| `Poub`, v0 | `Poub.Protocol.check` | **none**: superseded by P2 | not read here | none stated here | the deployed `Subprotocol.SecurityProofs.lineHeldAtSubprotocol`, its own premises and bound | none | no package: its deployed proof file alone holds 65,028 of the 65,530 memory mappings a Lean process may |
| `Network`, records | `NetworkVerifier.Records.protocol.check` | **none**: its launcher is called by tests alone | none | `Relation` | `sound`: 0, or a collision | `complete` | `Core.Observes` |
| `Network`, rows | `NetworkVerifier.RowsAudit.protocol.check` | **none**: only `relay_check` calls it, and the relay accepts with it `absent` or `not-covered`, so `rows_sound` covers a relay run only where its result says `lean: accepted` | none | `RowsRelation`; neither it nor `Relation` gives the other (`rows_not_relation`, `relation_not_rows`) | `rows_sound`: 0, or a collision | `rows_complete`, `two_runs` | none |
| `Network`, span | `NetworkVerifier.Span.protocol.check` | **none that is deployed**: `hostSpan`, in the development composite `onsite-counted`, where `verity/wipe/counted/v0` reads its count | none | `SpanHeld`; `Complete`, which `Relation` and `RowsRelation` each give (`complete_weaker`) | `span_accepts_iff`: 0. The count is of capacity, fixed by the marks (`count_marks_only`, `count_is_capacity`): the wipe's bound (`wipe_of_span`) rests on `SentWithinCapacity`, and the phase certificates add `Complete` (`span_sound`: 0, or a collision), which bounds bits only under `Carries` (`span_bits`) and which no deployed theorem takes | `span_accepts_iff`, `span_witness` | none |
| `Network`, period | `NetworkVerifier.Period.protocol.check` | **this check**, on the run's case: `communication`, in onsite's list | none | `PeriodFacts`, `Attested` | `period_accepts_iff`: 0. `secrets_le`: at most `2^K` secrets; `window_error` a window | `period_accepts_iff` | `Run.Registers`, `Compiled.KS`, `Run.Counted`, `Run.AcceptedHeld` |
| `Wipe` | `MemoryAttester.WipeSpec.check` on `WipeProtocol.protocol` | **this check**, the last of the wipe's own rounds: `wiped`, in onsite's list. Its accept certifies nothing (`certifies_nothing`) | `Flock.JsonParse` | `Relation` | `relation_or_break`: 0, or a break. `erasure`: `2^-128` + the labels' PRF advantage a wipe, on `Faithful` and an egress bound the list doesn't measure | `complete`, `premises_hold` | the PRF advantage's bound (`prf/sha-512`) |
| `Wipe`, counted | `WipeProtocol.checkCounted`, as `mkCounted` | **none that is deployed**: `countedWipe`, in the development composite `onsite-counted`, beside `hostSpan` | none | `Session`, the part of `Relation` without the coins' openings | `counted_session_or_break`: 0, or a break. `counted_erasure`: `2^-128` + the labels' PRF advantage a wipe, past the published `foreign_bits`, on `Model`; `composite_accepts`: 0. At the list's parameters the published bound exceeds the memory (`list_says_nothing`) | `counted_accepts_iff`, `model_holds` | the PRF advantage's bound (`prf/sha-512`) |

The lists are `Core.Remote.V1.list` and `Core.Onsite.list`, which `remote_list.toml` and `onsite_list.toml`
(`tools/verity/configurations/`) run; `remote.toml` and `onsite_full.toml` are refused. "JSON the check reads" is what `check`
itself calls, on values already decoded. Every protocol's decoders read bytes through `Core.canonicalJson`, over the total
`Flock.JsonParse.parse`, but for PoUS's, over `Core.Canonical`, a total reader that hands a string with an escape to
`Lean.Json.parse`. `Lean.Json.parse` is opaque to the kernel, so no accept that goes through it can be proved.

What they share: `Binding.lean`, an explicit SHA-512 collision (`Collides`); and `Merkle.lean`, the loop of `Merkle.verifyPath` (`climb`)
and its binding (`climb_bind`), which PoUB's store and PoUS's signed run read. Probabilities are the deployed tree's `Pouw.pr` (in `ℝ`) and
`Pous.pr` (in `ℝ≥0∞`), one uniform measure, joined by its `ResourceAccounting.pr_eq_toReal`.
-/
