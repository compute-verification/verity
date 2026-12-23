import Proofs.Constructions.Network.Sound
import security.Proofs.Protocols.Network
import verity.protocols.accounting.Attestation

/-!
# Network accounting and Core: what crossed a monitored link

The only file that reads Core. Core's `Pebbling.ingress` takes three premises: the run fits the hardware (`Fits`), one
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

/-! ## The check in Core's round -/

/-- The records check on the attester's message, for `Rounds.network`: the statement holds the parameters and the
opening, and `read` decodes the message to the published records. -/
def check (read : Rounds.Message → Option NetworkVerifier.Records.Commitment)
    (s : Params × NetworkVerifier.Records.ByteEvidence) (m : Rounds.Message) : Bool :=
  (read m).any fun c => match recordsCheck s.1 c s.2 with | .accept .. => true | _ => false

/-- A message that passes holds records the deployed check accepts, so `sound` applies to it. -/
theorem check_true {read : Rounds.Message → Option NetworkVerifier.Records.Commitment}
    {s : Params × NetworkVerifier.Records.ByteEvidence} {m : Rounds.Message} (h : check read s m = true) :
    ∃ c, read m = some c ∧ ∃ pub prof, recordsCheck s.1 c s.2 = .accept pub prof := by
  obtain ⟨c, hc, ok⟩ := (Option.any_eq_true _ _).1 h
  refine ⟨c, hc, ?_⟩
  split at ok
  · exact ⟨_, _, ‹_›⟩
  · cases ok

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
