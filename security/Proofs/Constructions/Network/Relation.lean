import Definitions.Certifier.Ingress
import Proofs.Constructions.Binding
import Properties.Certifier.Records
import Proofs.Properties.Certifier.Check.Strings

/-!
# Network accounting: what an accepted run means

`Relation` is about the traffic: at every bucket of the unit's windows, what each egress link released is the declared
schedule's row, and every boundary link's record is complete. `Device` is the attester: what it saw, and the records its
key signed. Nothing here reads a check.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction RecordHead certificateMessage certificateDigest messageInput recordHead)
open NetworkVerifier.Check (Params Certified Evidence LinkOpening)
open Properties.Certifier (LmsVerifies HeadString SaltedString TreeString CheckString bytesGrid programGrid)

/-- What the attester sees of the unit in one bucket: each egress link's row of frames, a jitter class, and each
boundary link's status, the egress links' first. -/
abbrev Seen (p : Params) := NetTiming.Obs p.egress.size (p.egress.size + p.ingress.size) p.grid.allocation

/-- The unit's buckets: `W` windows of `T`. -/
def buckets (p : Params) : ℕ := p.windows * p.grid.buckets

/-- The frames and clock syncs the prover declares for egress link `ℓ`. -/
def declaredLink (p : Params) (a : Evidence) (ℓ : Fin p.egress.size) : LinkOpening := a.links.getD ℓ.1 ⟨[], #[]⟩

/-- **The declared program's traffic**: link `ℓ`'s row at bucket `t`, its declared frames released first in first out
at the allocation, each when its declared sync makes it due. -/
def declaredRow (p : Params) (a : Evidence) (ℓ : Fin p.egress.size) (t : ℕ) : NetTiming.Row p.grid.allocation (List Bool) :=
  NetworkAttester.expectedRow p.grid.allocation p.grid.buckets p.windows
    (Properties.Certifier.declared p.windows (declaredLink p a ℓ)) (declaredLink p a ℓ).frames t

/-- **The relation.** At every bucket of the unit, each egress link released the declared program's row and every
boundary link's status is complete. It says nothing of what an ingress link carried. -/
def Relation (p : Params) (a : Evidence) (seen : List (Seen p)) : Prop :=
  ∀ t < buckets p, ∃ h : t < seen.length,
    (∀ ℓ, seen[t].rows ℓ = declaredRow p a ℓ t) ∧ ∀ κ, seen[t].status κ = NetTiming.Status.complete

/-- The declared program as the leak theorems read one: its rows are fixed by the opening, and read no ingress. -/
def declaredProgram (p : Params) :
    NetTiming.EgressPrediction p.egress.size p.grid.allocation Unit Evidence := ⟨fun t _ a ℓ => declaredRow p a ℓ t⟩

/-- The relation is the leak theorems' acceptance, with the opening as the advice. -/
theorem relation_iff_accepted {p : Params} {a : Evidence} {seen : List (Seen p)} :
    Relation p a seen ↔ NetTiming.Accepted (declaredProgram p) (fun _ _ => ()) (buckets p) seen a :=
  forall₂_congr fun _ _ => exists_congr fun _ => and_congr_left fun _ => funext_iff.symm

/-! ## The attester -/

/-- One record the attester's key signed. -/
structure Entry where
  keyId : ByteArray
  session : ByteArray
  link : String
  direction : Direction
  window : Int
  salt : ByteArray
  head : RecordHead

/-- `m` is the message a certificate of this record signs. -/
def Entry.Message (e : Entry) (m : ByteArray) : Prop :=
  ∃ dg, e.head.digest = .ok dg ∧
    certificateMessage e.keyId e.session e.link e.direction e.window (certificateDigest e.salt dg) = .ok m

/-- The attester: what crossed the unit's boundary, bucket by bucket, and every record its key signed. -/
structure Device (p : Params) where
  seen : List (Seen p)
  log : List Entry

/-- Boundary link `κ`, by direction and name. -/
def boundary (p : Params) (κ : Fin (p.egress.size + p.ingress.size)) : Direction × String :=
  Fin.addCases (fun ℓ : Fin p.egress.size => (.egress, p.egress[ℓ])) (fun ℓ : Fin p.ingress.size => (.ingress, p.ingress[ℓ])) κ

/-- Link `ℓ`'s row at bucket `t` as the attester saw it, empty past the end. -/
def Device.row {p : Params} (D : Device p) (ℓ : Fin p.egress.size) (t : ℕ) : NetTiming.Row p.grid.allocation (List Bool) :=
  match D.seen[t]? with
  | some x => x.rows ℓ
  | none => fun _ => none

/-- The grid the attester saw on link `ℓ` in window `w`. -/
def Device.grid {p : Params} (D : Device p) (ℓ : Fin p.egress.size) (w : ℕ) : Array (Array (Option ByteArray)) :=
  bytesGrid p.grid.buckets (D.row ℓ) w

/-- The head `h` records link `κ` in window `w` truthfully: it says complete only if the link's status was complete at
each of the window's buckets, and an egress link's head is that of the grid the attester saw. -/
def Device.Records {p : Params} (D : Device p) (κ : Fin (p.egress.size + p.ingress.size)) (w : ℕ) (h : RecordHead) : Prop :=
  (h.status = none → ∀ i < p.grid.buckets, ∀ x, D.seen[w * p.grid.buckets + i]? = some x → x.status κ = .complete) ∧
    ∀ ℓ : Fin p.egress.size, κ = Fin.castAdd _ ℓ →
      ∃ par dl, recordHead p.egress[ℓ] .egress w (D.grid ℓ w) h.status p.grid par dl = .ok h

/-- **Assumption: the attester is honest and sits on the unit's links** (`trusted-device`). It watched every bucket of
the unit, the frames it released are of the grid's length, and every record it signed in this session for one of the
unit's links and windows is truthful. -/
structure Device.Honest {p : Params} (D : Device p) : Prop where
  length : D.seen.length = buckets p
  padded : ∀ x ∈ D.seen, ∀ ℓ s f, x.rows ℓ s = some f → f.length = 8 * p.grid.frameBytes
  names : ∀ e ∈ D.log, e.head.link = e.link
  truthful : ∀ e ∈ D.log, e.session = p.session → ∀ κ, (e.direction, e.link) = boundary p κ →
    ∀ w < p.windows, e.window = (w : Int) → D.Records κ w e.head

/-- **Assumption: no signature the run published is a forgery.** Where a published certificate's signature verifies, under the
registered key, on the message its own fields name, that message is a record's in the attester's log. It asks nothing of other
messages: infinitely many share a digest, so some signature verifies on any message, and one signature on messages nobody signed. -/
def Device.Unforged {p : Params} (D : Device p) (c : NetworkVerifier.Check.Commitment) : Prop :=
  ∀ r ∈ c.records, ∀ m, certificateMessage r.certificate.keyId p.session r.certificate.link r.certificate.direction
    r.certificate.window r.certificate.digest = .ok m → LmsVerifies p m r.certificate.signature → ∃ e ∈ D.log, e.Message m

/-- The strings hashed in a run: the check's over the certified records `c`, and the attester's over its log and the
grids it saw. -/
def Device.Hashed {p : Params} (D : Device p) (c : NetworkVerifier.Check.Commitment) (a : Evidence) (eg x : ByteArray) : Prop :=
  CheckString p c a eg x ∨
    (∃ e ∈ D.log, HeadString e.head x ∨ SaltedString e.salt e.head x ∨
      ∃ dg, e.head.digest = .ok dg ∧
        messageInput e.keyId e.session e.link e.direction e.window (certificateDigest e.salt dg) = .ok x) ∨
    ∃ ℓ, ∃ w < p.windows, TreeString p.grid (D.grid ℓ w) x

end Verity.Constructions.Network
