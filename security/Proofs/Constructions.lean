import Proofs.Constructions.Core
import Proofs.Constructions.Binding

/-!
# The constructions: seven deployed checks, each against what its accept means

A construction is one deployed verifier, unchanged, with a relation, a soundness theorem, a completeness theorem and an
adapter to Core. Its files are `Relation`, `Verifier`, `Sound`, `Complete` and `Adapter`; only `Adapter` reads Core's
runtime. Policy is the one exception, since its relation is Core's own (`Security.Within`). Its umbrella holds a reader's map,
its assumptions and what it found for Core. An assumption is **proved** (or a break of it is an explicit witness the theorem
returns), **conditional** (a hypothesis a theorem takes), or **open** (a stated `Prop` still to be proved).

This file imports only what the packages share. Each package is a root of the library and builds by name
(`lake build Proofs.Constructions.Policy`, and so on); no file imports them all. Lean maps every imported file, and one
that imports all the packages sits within one percent of Linux's default limit on mappings (`vm.max_map_count`, 65,530),
because the deployed definitions import all of Mathlib (`Definitions/Core/Interaction.lean` and four others).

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
| `Poub` | `Poub.P2Protocol.check` | **this check**, on the run's case: `bandwidth`, in onsite's list | `Lean.Json.parse` | `Relation` | `relation_of_accept`: 0. `present_bound`: `error`, that is `2^-40` + binding + sketch, or an LMS forgery or a SHA-512 collision | `complete`; `accept_ok`, on `Presentable` | `Presentable`, `HonestAccepted`, `RawBindingBound`, `ReadsCharged`, `Fresh`, `Many`, `Produced`, `Located`, `Hard` |
| `Network`, records | `NetworkVerifier.Records.protocol.check` | **none**: its launcher is called by tests alone | none | `Relation` | `sound`: 0, or a collision | `complete` | `Core.Observes` |
| `Network`, rows | `NetworkVerifier.RowsAudit.protocol.check` | **none**: only `relay_check` calls it, and the relay accepts with it `absent` or `not-covered`, so `rows_sound` covers a relay run only where its result says `lean: accepted` | none | `RowsRelation`; neither it nor `Relation` gives the other (`rows_not_relation`, `relation_not_rows`) | `rows_sound`: 0, or a collision | `rows_complete`, `two_runs` | none |
| `Network`, span | `NetworkVerifier.Span.protocol.check` | **none that is deployed**: `hostSpan`, in the development composite `onsite-counted`, where `verity/wipe/counted/v0` reads its count | none | `SpanHeld`; `Complete`, which `Relation` and `RowsRelation` each give (`complete_weaker`) | `span_accepts_iff`: 0. The count is of capacity, fixed by the marks (`count_marks_only`, `count_is_capacity`): the wipe's bound (`wipe_of_span`) rests on `SentWithinCapacity`, and the phase certificates add `Complete` (`span_sound`: 0, or a collision), which bounds bits only under `Carries` (`span_bits`) and which no deployed theorem takes | `span_accepts_iff`, `span_witness` | none |
| `Network`, period | `NetworkVerifier.Period.protocol.check` | **this check**, on the run's case: `communication`, in onsite's list | none | `PeriodFacts`, `Attested` | `period_accepts_iff`: 0. `secrets_le`: at most `2^K` secrets; `window_error` a window | `period_accepts_iff` | `Run.Registers`, `Compiled.KS`, `Run.Counted`, `Run.AcceptedHeld` |
| `Wipe` | `MemoryAttester.WipeSpec.check` on `WipeProtocol.protocol` | **this check**, the last of the wipe's own rounds: `wiped`, in onsite's list. Its accept certifies nothing (`certifies_nothing`) | `Flock.JsonParse` | `Relation` | `relation_or_break`: 0, or a break. `erasure`: `2^-128` + the labels' PRF advantage a wipe, on `Faithful` and an egress bound the list doesn't measure | `complete`, `premises_hold` | the PRF advantage's bound (`prf/sha-512`) |

The lists are `Core.Remote.V1.list` and `Core.Onsite.list`, which `remote_list.toml` and `onsite_list.toml`
(`tools/verity/configurations/`) run; `remote.toml` and `onsite_full.toml` are refused. "JSON the check reads" is what `check`
itself calls, on values already decoded. Every protocol's decoders read bytes through `Core.canonicalJson`, over the total
`Flock.JsonParse.parse`, but for PoUS's, over `Core.Canonical`, a total reader that hands a string with an escape to
`Lean.Json.parse`. `Lean.Json.parse` is opaque to the kernel, so no accept that goes through it can be proved.

What they share: `Core.lean`, a deployed check inside Core's period, of which each `sound_of_run` is an instance;
`Binding.lean`, an explicit SHA-512 collision (`Collides`); and `Merkle.lean`, the loop of `Merkle.verifyPath` (`climb`)
and its binding (`climb_bind`), which PoUB's store and PoUS's signed run read. Probabilities are the deployed tree's `Pouw.pr` (in `ℝ`) and
`Pous.pr` (in `ℝ≥0∞`), one uniform measure, joined by its `ResourceAccounting.pr_eq_toReal`.
-/
