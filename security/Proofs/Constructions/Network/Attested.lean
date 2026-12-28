import Proofs.Constructions.Network.Graph
import Proofs.Constructions.Network.Sound

/-!
# Network accounting: what an accepted run of the graph establishes

Each theorem is one of `Sound.lean`'s at the values `attested_accepted` finds in the run. The attester is `Device p`: what
it saw of the unit, and the records its key signed. Its truthfulness is `Device.Honest`, a premise. So is that every
published record is signed (`AllCertified`): the check accepts unsigned records, and acceptance does not give it.

Two cases of who delivers the report:

* anyone (`attested_sound`): no published signature is a forgery (`Device.Unforged`) is a premise;
* the attester itself (`attested_sound_direct`): the report is `observe` of its input, and where that holds only records it
  signed (`Device.Signed`) no premise on forgeries is taken.

Every statement is about `D.seen`. What the attester did not see is in no statement here, and no premise bounds it.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open Rounds Rounds.Execution
open NetworkVerifier (certificateDigest)
open NetworkVerifier.Check (Params Certificate)
open NetworkVerifier.Records (ByteEvidence Commitment)

variable {I : Inputs} {X : Type} {p : Params} {B : Boundary} {attester v : Party} {input : I attester X}
  {observe : X → Message} {a : Answers I} {d : Message} {h : Log} {out : Unit → Option Message}

/-- Two different strings the check or the attester hashed have one SHA-512 digest. -/
def Device.Collision (D : Device p) (c : Commitment) (opening : ByteEvidence) : Prop :=
  ∃ eg ig, Properties.Certifier.ParamsDigests p eg ig ∧
    Collides (D.Hashed (certifiedOf c) opening.toEvidence eg) (D.Hashed (certifiedOf c) opening.toEvidence eg)

/-- **An accepted run's traffic is the declared traffic**, whoever delivered the report: where every published record is
signed, the attester is honest and no published signature is forged, or two hashed strings collide. Error 0. -/
theorem attested_sound (hv : v ≠ a.prover) (ran : Played a (attested B p attester v input observe) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ opening c report i j, B.opening d = some opening ∧ B.records report = some c ∧
      h = deliveries attester v d report i j ∧ Sent a attester input observe i report ∧
      ∀ D : Device p, AllCertified c → D.Honest → D.Unforged (certifiedOf c) →
        Relation p opening.toEvidence D.seen ∨ D.Collision c opening := by
  obtain ⟨opening, c, report, i, j, hd, hc, ⟨_, _, ok⟩, hh, sent⟩ := attested_accepted hv ran yes
  exact ⟨opening, c, report, i, j, hd, hc, hh, sent, fun _ signed honest unforged => sound ok signed honest unforged⟩

/-! ## The attester delivers its own report -/

/-- The certificate is of a record in the attester's log. -/
def Device.Issued (D : Device p) (k : Certificate) : Prop :=
  ∃ e ∈ D.log, e.keyId = k.keyId ∧ e.session = p.session ∧ e.link = k.link ∧ e.direction = k.direction ∧
    e.window = (k.window : Int) ∧ ∃ dg, e.head.digest = .ok dg ∧ k.digest = certificateDigest e.salt dg

/-- Every published record is signed, and by the attester. -/
def Device.Signed (D : Device p) (c : Commitment) : Prop :=
  ∀ r ∈ c.records, ∃ r', r = .certified r' ∧ D.Issued r'.certificate

theorem Device.Signed.allCertified {D : Device p} {c : Commitment} (signed : D.Signed c) : AllCertified c := fun r hr =>
  let ⟨r', hr', _⟩ := signed r hr
  ⟨r', hr'⟩

/-- Records the attester signed carry no forgery. -/
theorem Device.Signed.unforged {D : Device p} {c : Commitment} (signed : D.Signed c) : D.Unforged (certifiedOf c) := by
  intro r hr m hm _
  obtain ⟨q, hq, hqr⟩ := Array.mem_filterMap.mp hr
  obtain ⟨r', rfl, e, he, h1, h2, h3, h4, h5, dg, hdg, h6⟩ := signed q hq
  obtain rfl := Option.some.inj hqr
  exact ⟨e, he, dg, hdg, by rw [h1, h2, h3, h4, h5, ← h6]; exact hm⟩

/-- **The same where the attester delivers its own report**: the premise on forgeries is replaced by one on what the
attester sends, that `observe` of its input holds only records it signed. -/
theorem attested_sound_direct (hv : v ≠ a.prover) (own : attester ≠ a.prover)
    (ran : Played a (attested B p attester v input observe) (fun _ => some d) h out) (yes : out () = some [true]) :
    ∃ opening c x i j, B.opening d = some opening ∧ a.input i input = some x ∧ B.records (observe x) = some c ∧
      h = deliveries attester v d (observe x) i j ∧
      ∀ D : Device p, D.Honest → D.Signed c → Relation p opening.toEvidence D.seen ∨ D.Collision c opening := by
  obtain ⟨opening, c, report, i, j, hd, hc, hh, sent, rel⟩ := attested_sound hv ran yes
  obtain ⟨x, hx, rfl⟩ := sent.1 own
  exact ⟨opening, c, x, i, j, hd, hx, hc, hh, fun D honest signed => rel D signed.allCertified honest signed.unforged⟩

/-! ## The traffic, link by link -/

/-- What the declared traffic says of one egress link: the frames the attester saw leave are the first of the declared
frames, in the declared order, and at most `8B` bits for each declared frame and each slot of the unit. -/
def LinkAccounted (p : Params) (opening : NetworkVerifier.Check.Evidence) (seen : List (Seen p)) (ℓ : Fin p.egress.size) :
    Prop :=
  NetTiming.linkFrames (seen.take (buckets p)) ℓ =
      ((declaredLink p opening ℓ).frames.map (·.payload)).take
        ((List.range (buckets p)).map (releases p opening ℓ)).sum ∧
    (NetTiming.linkFrames (seen.take (buckets p)) ℓ).flatten.length ≤
      min (declaredLink p opening ℓ).frames.length (buckets p * p.grid.allocation) * (8 * p.grid.frameBytes)

/-- **An accepted run accounts for each egress link's frames and bits**, under `attested_sound`'s premises. -/
theorem attested_traffic (hv : v ≠ a.prover)
    (ran : Played a (attested B p attester v input observe) (fun _ => some d) h out) (yes : out () = some [true]) :
    ∃ opening c report i j, B.opening d = some opening ∧ B.records report = some c ∧
      h = deliveries attester v d report i j ∧ Sent a attester input observe i report ∧
      ∀ D : Device p, AllCertified c → D.Honest → D.Unforged (certifiedOf c) →
        (∀ ℓ, LinkAccounted p opening.toEvidence D.seen ℓ) ∨ D.Collision c opening := by
  obtain ⟨opening, c, report, i, j, hd, hc, ⟨_, _, ok⟩, hh, sent⟩ := attested_accepted hv ran yes
  have fit := (records_accepts_iff.mp ⟨_, _, ok⟩).1
  exact ⟨opening, c, report, i, j, hd, hc, hh, sent, fun _ signed honest unforged =>
    (sound ok signed honest unforged).imp_left fun rel ℓ => ⟨traffic rel ℓ _ le_rfl, bits_out fit rel ℓ⟩⟩

end Verity.Constructions.Network
