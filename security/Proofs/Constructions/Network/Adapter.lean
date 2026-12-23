import Proofs.Constructions.Core
import Proofs.Constructions.Network.SpanSound
import security.Proofs.Protocols.Network

/-!
# Network accounting and Core: the check in the period, and what crossed a monitored link

The only file that reads Core. `sound_of_run` puts the records check in Core's period, as the check of `Rounds.network`, and
`rows_sound_of_run` and `span_sound_of_run` the rows and span checks.

Core's `Pebbling.ingress` takes three premises: the run fits the hardware (`Fits`), one
route enters the chosen devices (`Mediated`), and an authentic report of that route's values. The deployed check gives
none of the first two, and of the third it gives which values a truthful report holds: the declared rows.

* `Observes` is the gap: the attester's row at a bucket is the bits the link delivered over the bucket's ticks. It holds
  the clock (which ticks a bucket is), the serialization, and the padding a slot with no frame puts on the wire.
* `Mediated` and `Fits` are Core's own premises about the hardware, and no deployed check bears on either.

The devices are those an egress link enters: the unit's clients. Into the unit itself the records check compares no
content, so nothing here gives Core a report of a unit's own incoming traffic.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network.Core

open NetworkVerifier.Check (Params Evidence)
open Verity (Pebbling Placement CircuitDescription Mediated)
open Verity.Constructions.Core (AcceptedRun accepted accepted_iff)

/-! ## The check in Core's round -/

/-- **An accepted run of Core's period with this check as an accounting child** holds, in its own history, records the check
accepts, and `sound` says what they mean. -/
theorem sound_of_run {I : Rounds.Inputs} {X : Type} {p v attester : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I attester X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (Params × NetworkVerifier.Records.ByteEvidence)}
    {read : Rounds.Message → Option NetworkVerifier.Records.Commitment} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network attester v input observe select (fun s r => (read r).any fun c => accepted (recordsCheck s.1 c s.2)) ∈ accounting) :
    ∃ m d s i r c, run.Declared m d ∧ select d = some s ∧ run.SentBy attester m i r ∧ read r = some c ∧
      ∀ D : Device s.1, AllCertified c → D.Honest → D.Unforged (certifiedOf c) →
        Relation s.1 s.2.toEvidence D.seen ∨ ∃ eg ig, Properties.Certifier.ParamsDigests s.1 eg ig ∧
          Collides (D.Hashed (certifiedOf c) s.2.toEvidence eg) (D.Hashed (certifiedOf c) s.2.toEvidence eg) := by
  obtain ⟨m, d, s, i, r, c, hd, hs, hr, hc, ok⟩ := run.report mem
  obtain ⟨_, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, c, hd, hs, hr, hc, fun D signed honest unforged => sound ok signed honest unforged⟩

/-- The same for the rows check, whose declaration states only the parameters. -/
theorem rows_sound_of_run {I : Rounds.Inputs} {X : Type} {p v attester : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I attester X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option NetworkVerifier.RowsAudit.Params}
    {read : Rounds.Message → Option NetworkVerifier.Records.Commitment} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network attester v input observe select (fun s r => (read r).any fun c => accepted (rowsCheck s c ())) ∈ accounting) :
    ∃ m d s i r c, run.Declared m d ∧ select d = some s ∧ run.SentBy attester m i r ∧ read r = some c ∧
      ∀ D : RowsDevice s, D.Honest → D.Unforged (certifiedOf c) →
        RowsRelation s D ∨ Collides (D.Hashed c) (D.Hashed c) := by
  obtain ⟨m, d, s, i, r, c, hd, hs, hr, hc, ok⟩ := run.report mem
  obtain ⟨_, _, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, c, hd, hs, hr, hc, fun D honest unforged => rows_sound ok honest unforged⟩

/-- The same for the span check, whose report is the marks and the execution phases' certificates. -/
theorem span_sound_of_run {I : Rounds.Inputs} {X : Type} {p v attester : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I attester X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option NetworkVerifier.Span.Params}
    {read : Rounds.Message → Option (NetworkVerifier.Span.Commitment × NetworkVerifier.Span.Evidence)}
    (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network attester v input observe select (fun s r => (read r).any fun c => accepted (spanCheck s c.1 c.2)) ∈
      accounting) :
    ∃ m d s i r c, run.Declared m d ∧ select d = some s ∧ run.SentBy attester m i r ∧ read r = some c ∧
      ∀ {W : ℕ} (D : SpanDevice s W), let n := countOf s c.1
        n.endPhase + n.tail < W → D.Honest → D.Unforged c.2 →
        s.link.toUTF8.size < 2 ^ 16 ∧ (NetworkVerifier.Span.failsLink s.link).toUTF8.size < 2 ^ 16 →
        (Complete D.out.seen n.startPhase (n.endPhase + n.tail) ∧ Complete D.fails.seen n.startPhase (n.endPhase + n.tail)) ∨
          Collides (D.Hashed c.2) (D.Hashed c.2) := by
  obtain ⟨m, d, s, i, r, c, hd, hs, hr, hc, ok⟩ := run.report mem
  obtain ⟨n, prof, ok⟩ := accepted_iff.1 ok
  obtain ⟨-, rfl⟩ := span_accepts_iff.mp ⟨prof, ok⟩
  exact ⟨m, d, s, i, r, c, hd, hs, hr, hc, fun D inside honest unforged short => span_sound ok inside honest unforged short⟩

/-! ## The link's values -/

variable {p : Params} {a : Evidence} {Op : ℕ → Type} {C : CircuitDescription Op} {L : Type} {pl : Placement C L}

/-- The ticks of bucket `t`, by the attester's clock. -/
def ticks (clock : ℕ → ℕ) (t : ℕ) : List ℕ := List.range' (clock t) (clock (t + 1) - clock t)

/-- **Gap: the attester's rows are the link's bits.** Over bucket `t`'s ticks, the values delivered on the route `src → dst`
are the row the attester saw on link `ℓ`, slot by slot, a slot with no frame as its padding (`wire none`). -/
def Observes (q : Pebbling pl) (τ : C.Trace) (src dst : L) (clock : ℕ → ℕ) (wire : Option (List Bool) → List Bool)
    (D : Device p) (ℓ : Fin p.egress.size) : Prop :=
  ∀ t < buckets p, ((ticks clock t).flatMap fun u => (q.link src dst u).map fun d => τ d.gate) =
    (List.ofFn (D.row ℓ t)).flatMap wire

variable {q : Pebbling pl} {τ : C.Trace} {src dst : L} {clock : ℕ → ℕ} {wire : Option (List Bool) → List Bool}
  {D : Device p} {ℓ : Fin p.egress.size}

/-- Where the relation holds, the route's values over a bucket are the declared row's. -/
theorem link_values (obs : Observes q τ src dst clock wire D ℓ) (rel : Relation p a D.seen) {t : ℕ} (ht : t < buckets p) :
    ((ticks clock t).flatMap fun u => (q.link src dst u).map fun d => τ d.gate) =
      (List.ofFn (declaredRow p a ℓ t)).flatMap wire := by
  obtain ⟨hl, hr, -⟩ := rel t ht
  rw [obs t ht, D.row_seen (List.getElem?_eq_getElem hl), hr]

/-- **Core's network relation** (`Pebbling.carries`), at a bucket of one tick: the declared row's slots are the labels. -/
theorem carries (obs : Observes q τ src dst clock wire D ℓ) (rel : Relation p a D.seen) {t : ℕ} (ht : t < buckets p)
    (tick : clock (t + 1) = clock t + 1) :
    q.carries τ src dst (clock t) (List.ofFn (declaredRow p a ℓ t)) wire := by
  have h := link_values obs rel ht
  unfold Pebbling.carries
  simpa [ticks, tick] using h

/-- **All arrivals at the devices behind the link, over a bucket, are the declared row's**, by Core's `all_incoming`. -/
theorem arrivals {devices : L → Prop} {space : L → ℕ} {rate : L → L → ℕ} (fits : q.Fits space rate)
    (cut : Mediated devices rate src dst) (obs : Observes q τ src dst clock wire D ℓ) (rel : Relation p a D.seen) {t : ℕ}
    (ht : t < buckets p) :
    ((ticks clock t).flatMap fun u => (q.incoming devices u).map τ) = (List.ofFn (declaredRow p a ℓ t)).flatMap wire := by
  rw [← link_values obs rel ht]
  refine List.flatMap_congr fun u _ => ?_
  rw [q.all_incoming devices fits cut u, List.map_map]
  rfl

/-- **The bits that arrive are the grid's, whatever the traffic**: with every slot `n` bits on the wire, padding included,
each bucket delivers `r · n` bits. The count Core charges is the link's rate, and the declared frames change none of it. -/
theorem arrivals_length {devices : L → Prop} {space : L → ℕ} {rate : L → L → ℕ} (fits : q.Fits space rate)
    (cut : Mediated devices rate src dst) (obs : Observes q τ src dst clock wire D ℓ) {n : ℕ} (padded : ∀ x, (wire x).length = n)
    {t : ℕ} (ht : t < buckets p) :
    ((ticks clock t).flatMap (q.incoming devices)).length = p.grid.allocation * n := by
  have h := congrArg List.length (obs t ht)
  have h' : ((ticks clock t).flatMap fun u => (q.link src dst u).map fun d => τ d.gate).length =
      ((ticks clock t).flatMap (q.incoming devices)).length := by
    simp only [List.length_flatMap, q.all_incoming devices fits cut, List.length_map]
  rw [← h', h, List.length_flatMap, show (fun x => (wire x).length) = fun _ => n from funext padded, List.map_const',
    List.sum_replicate, List.length_ofFn, smul_eq_mul]

end Verity.Constructions.Network.Core
