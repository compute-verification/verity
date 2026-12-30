module

public import constructions.Common.Break
public import Definitions.Certifier.Ingress
public import Proofs.Constructions.Binding
public import Properties.Certifier.Records
public import Proofs.Properties.Certifier.Check.Strings

/-!
# Network accounting: what an accepted run means

`Relation` is about the traffic: at every bucket of the unit's windows, what each egress link released is the declared
schedule's row, and every boundary link's record is complete. `Attester` is the attester: what it saw, and the records its
key signed; `Attester.Forged`, the break a check's soundness returns. Nothing here reads a check.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Network

open NetworkVerifier (Direction RecordHead certificateMessage certificateDigest messageInput recordHead)
open NetworkVerifier.Check (Params Certified Evidence LinkOpening)
open Properties.Certifier (LmsVerifies HeadString SaltedString TreeString CheckString bytesGrid programGrid)

/-- A unit whose ingress links have the grid of its egress links. Nothing here reads its sync set. -/
@[simp] def unitOf (egress ingress : Array String) (windows : ℕ) (grid : NetworkVerifier.Check.Grid) (lms : Lms.Params)
    (key session : ByteArray) : Params :=
  { egress, ingress, windows, grid, lms, key, session, ingressGrid := grid,
    syncSet := ⟨[0], [1], by decide, by decide, by simp; decide, by simp, by simp⟩ }

/-- What the attester sees of the unit in one bucket: each egress link's row of frames, a jitter class, and each
boundary link's status, the egress links' first. -/
abbrev Seen (p : Params) := NetTiming.Obs p.egress.size (p.egress.size + p.ingress.size) p.grid.allocation

/-- The unit's buckets: `W` windows of `T`. -/
def buckets (p : Params) : ℕ := p.windows * p.grid.buckets

/-- Every bucket of the unit is bucket `i` of a window `w`. -/
theorem bucket_at {p : Params} {t : ℕ} (ht : t < buckets p) :
    ∃ w < p.windows, ∃ i < p.grid.buckets, w * p.grid.buckets + i = t :=
  ⟨_, Nat.div_lt_of_lt_mul (Nat.mul_comm .. ▸ ht), _, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by simp [buckets, h] at ht),
    Nat.div_add_mod' ..⟩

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
structure Attester (p : Params) where
  seen : List (Seen p)
  log : List Entry

/-- Boundary link `κ`, by direction and name. -/
def boundary (p : Params) (κ : Fin (p.egress.size + p.ingress.size)) : Direction × String :=
  Fin.addCases (fun ℓ : Fin p.egress.size => (.egress, p.egress[ℓ])) (fun ℓ : Fin p.ingress.size => (.ingress, p.ingress[ℓ])) κ

/-- Link `ℓ`'s row at bucket `t` as the attester saw it, empty past the end. -/
def Attester.row {p : Params} (D : Attester p) (ℓ : Fin p.egress.size) (t : ℕ) : NetTiming.Row p.grid.allocation (List Bool) :=
  match D.seen[t]? with
  | some x => x.rows ℓ
  | none => fun _ => none

/-- The grid the attester saw on link `ℓ` in window `w`. -/
def Attester.grid {p : Params} (D : Attester p) (ℓ : Fin p.egress.size) (w : ℕ) : Array (Array (Option ByteArray)) :=
  bytesGrid p.grid.buckets (D.row ℓ) w

/-- The head `h` records link `κ` in window `w` truthfully: it says complete only if the link's status was complete at
each of the window's buckets, and an egress link's head is that of the grid the attester saw. -/
def Attester.Records {p : Params} (D : Attester p) (κ : Fin (p.egress.size + p.ingress.size)) (w : ℕ) (h : RecordHead) : Prop :=
  (h.status = none → ∀ i < p.grid.buckets, ∀ x, D.seen[w * p.grid.buckets + i]? = some x → x.status κ = .complete) ∧
    ∀ ℓ : Fin p.egress.size, κ = Fin.castAdd _ ℓ →
      ∃ par dl, recordHead p.egress[ℓ] .egress w (D.grid ℓ w) h.status p.grid par dl = .ok h

/-- **Assumption: the attester is honest and sits on the unit's links** (`trusted-device`): it watched every bucket, and every
record it signed in this session for the unit is truthful. -/
structure Attester.Honest {p : Params} (D : Attester p) : Prop where
  length : D.seen.length = buckets p
  padded : ∀ x ∈ D.seen, ∀ ℓ s f, x.rows ℓ s = some f → f.length = 8 * p.grid.frameBytes
  names : ∀ e ∈ D.log, e.head.link = e.link
  truthful : ∀ e ∈ D.log, e.session = p.session → ∀ κ, (e.direction, e.link) = boundary p κ →
    ∀ w < p.windows, e.window = (w : Int) → D.Records κ w e.head

/-- A record the attester signed as complete is of a link complete at each of its window's buckets. -/
theorem Attester.Honest.complete_at {p : Params} {D : Attester p} (honest : D.Honest) {e : Entry} (he : e ∈ D.log)
    (hs : e.session = p.session) {κ : Fin (p.egress.size + p.ingress.size)} (hb : (e.direction, e.link) = boundary p κ)
    {w : ℕ} (hw : w < p.windows) (hwin : e.window = (w : Int)) (complete : e.head.status = none) {i : ℕ}
    (hi : i < p.grid.buckets) (h : w * p.grid.buckets + i < D.seen.length) :
    D.seen[w * p.grid.buckets + i].status κ = .complete :=
  (honest.truthful e he hs κ hb w hw hwin).1 complete i hi _ (List.getElem?_eq_getElem h)

/-- Where the certificate verifies under the registered key on its own fields' message, that is a message the attester signed. -/
def Attester.Owns {p : Params} (D : Attester p) (c : NetworkVerifier.Check.Certificate) : Prop :=
  ∀ m, certificateMessage c.keyId p.session c.link c.direction c.window c.digest = .ok m → LmsVerifies p m c.signature →
    ∃ e ∈ D.log, e.Message m

/-- **A forgery among the certificates `shown`**: one whose signature verifies under the registered key on its own fields'
message, which the attester did not sign. Those messages alone count: infinitely many share a digest, so some signature
verifies on one nobody signed. -/
def Attester.Forged {p : Params} (D : Attester p) (shown : NetworkVerifier.Check.Certificate → Prop) : Prop :=
  ∃ b : _root_.Constructions.Common.Forgery (fun key m s => LmsVerifies { p with key } m s) fun _ m => ∃ e ∈ D.log, e.Message m,
    b.key = p.key ∧ ∃ c, shown c ∧
      certificateMessage c.keyId p.session c.link c.direction c.window c.digest = .ok b.message ∧ c.signature = b.signature

/-- The certificates of the records `c`. -/
def Shown (c : NetworkVerifier.Check.Commitment) (k : NetworkVerifier.Check.Certificate) : Prop :=
  ∃ r ∈ c.records, r.certificate = k

/-- With no forgery among them, the certificates shown are the attester's. -/
theorem Attester.not_forged {p : Params} {D : Attester p} {shown : NetworkVerifier.Check.Certificate → Prop} :
    ¬ D.Forged shown ↔ ∀ c, shown c → D.Owns c :=
  ⟨fun h c hc m hm hs => by_contra fun no => h ⟨⟨p.key, m, c.signature, hs, no⟩, rfl, c, hc, hm, rfl⟩,
    fun h ⟨⟨_, m, _, hs, no⟩, hk, c, hc, hm, e⟩ => by cases hk; cases e; exact no (h c hc m hm hs)⟩

/-- The strings hashed in a run: the check's over the certified records `c`, and the attester's over its log and the
grids it saw. -/
def Attester.Hashed {p : Params} (D : Attester p) (c : NetworkVerifier.Check.Commitment) (a : Evidence) (eg x : ByteArray) : Prop :=
  CheckString p c a eg x ∨
    (∃ e ∈ D.log, HeadString e.head x ∨ SaltedString e.salt e.head x ∨
      ∃ dg, e.head.digest = .ok dg ∧
        messageInput e.keyId e.session e.link e.direction e.window (certificateDigest e.salt dg) = .ok x) ∨
    ∃ ℓ, ∃ w < p.windows, TreeString p.grid (D.grid ℓ w) x

end Verity.Constructions.Network
