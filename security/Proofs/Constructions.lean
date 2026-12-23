import Proofs.Constructions.Policy
import Proofs.Constructions.Registration
import Proofs.Constructions.Pous
import Proofs.Constructions.Pouw
import Proofs.Constructions.Poub
import Proofs.Constructions.Network

/-!
# The constructions: six deployed checks, each against what its accept means

A construction is one deployed verifier, unchanged, with a relation, a soundness theorem, a completeness theorem and an
adapter to Core. Its files are `Relation`, `Verifier`, `Sound`, `Complete` and `Adapter`; only `Adapter` reads Core's
runtime. Policy is the one exception, since its relation is Core's own (`Security.Within`). Its umbrella holds a reader's map,
its assumptions and what it found for Core. An assumption is **proved** (or a break of it is an explicit witness the theorem
returns), **conditional** (a hypothesis a theorem takes), or **open** (a stated `Prop` still to be proved).

| Construction | Executable verifier | Relation | Soundness, and its error | Completeness | Open |
|---|---|---|---|---|---|
| `Policy` | `InferenceOnlyVerifier.Protocol.check` | `Statement.Holds` | `sound`: 0 | `complete`, `accepts_iff` | none |
| `Registration` | `Core.Registration.check` | `Holds` | `sound`: 0 | `complete` | `DocketLogged` |
| `Pous` | `PousVerifier.RunProtocol.check` | `Relation` | `relation_or_break`: 0, or a break. `storage`: `1% + 2^-128` an audit, on `P2RingAuditSecure` | `complete`, `complete_of_setup` | `P2RingAuditSecure`, `IndexCoin`, `AnswersAreCode`, `AcceptsComplete`, `PrimeP16448` |
| `Pouw` | `PouwVerifier.PearlPlus.check` | `GoodCell`, `CreditClaim` | `opened_good`: 0, or a collision. `published_good`: `DELTA` = 1/100 | `accept_of_tiles` | `RootsBind`, `AdmissibleForms`, `HonestRunAccepted`, `CorePouw`, `CoreFull` |
| `Poub` | `Poub.P2Protocol.check` | `Relation` | `relation_of_accept`: 0. `present_bound`: `error`, that is `2^-40` + binding + sketch | `complete` | `AcceptedCase`, `HonestAccepted`, `RawBindingBound`, `ReadsCharged`, `Fresh`, `Many`, `Produced`, `Located`, `Hard` |
| `Network`, records (tests alone) | `NetworkVerifier.Records.protocol.check` | `Relation` | `sound`: 0, or a collision | `complete` | `Core.Observes` |
| `Network`, rows (the relay's check; no configuration) | `NetworkVerifier.RowsAudit.protocol.check` | `RowsRelation`, which `rows_not_relation` separates from `Relation` | `rows_sound`: 0, or a collision | `rows_complete`, `two_runs` | none |
| `Network`, period (onsite's `communication`) | `NetworkVerifier.Period.protocol.check` | `PeriodFacts`, `Attested` | `period_accepts_iff`: 0. `secrets_le`: at most `2^K` secrets; `window_error` a window | `period_accepts_iff` | `Run.Registers`, `Compiled.KS`, `Run.Counted`, `Run.AcceptedHeld` |

What they share: `Core.lean`, a deployed check inside Core's period, of which each `sound_of_run` is an instance, and
`Binding.lean`, an explicit SHA-512 collision (`Collides`). Probabilities are the deployed tree's `Pouw.pr` (in `ℝ`) and
`Pous.pr` (in `ℝ≥0∞`), one uniform measure, joined by its `ResourceAccounting.pr_eq_toReal`.
-/
