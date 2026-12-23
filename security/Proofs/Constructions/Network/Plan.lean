import Proofs.Constructions.Network.Leak
import Proofs.Constructions.Network.Sound

/-! Statements first. No umbrella imports this file; it goes when each statement is a theorem or a named gap elsewhere. -/

set_option autoImplicit false

namespace Verity.Constructions.Network.Plan

open Verity.Constructions.Network
open NetworkVerifier.Check (Evidence)

/-- (i) The records check (`network-records`) accepts exactly the units whose records are the declared program's. -/
def RecordsAcceptIff : Prop :=
  ∀ (p : NetworkVerifier.Check.Params) (c : NetworkVerifier.Records.Commitment) (e : NetworkVerifier.Records.ByteEvidence),
    (∃ pub prof, recordsCheck p c e = .accept pub prof) ↔ Properties.NetworkRecords.ProgramRecords p c e.toEvidence

/-- (i) The period check (`network-period`, onsite's `communication`) accepts only periods with `PeriodFacts` whose
records are attested. The exact converse is over the check's own findings (`Verifier.lean`). -/
def PeriodAcceptFacts : Prop :=
  ∀ (p : NetworkVerifier.Period.Params) (c : NetworkVerifier.Period.Commitment) (e : NetworkVerifier.Period.Evidence)
    (pub : NetworkVerifier.Period.Public) (prof : NetworkVerifier.Period.Profile),
    periodCheck p c e = .accept pub prof → PeriodFacts p c e pub ∧ Attested p c e

/-- (iii) An accepted records check, with every record signed, gives `NetTiming.Accepted` of what the attester saw, or an
explicit SHA-512 collision among the strings the run hashes. -/
def RecordsToAccepted : Prop :=
  ∀ (p : NetworkVerifier.Check.Params) (c : NetworkVerifier.Records.Commitment) (e : NetworkVerifier.Records.ByteEvidence)
    (pub : Unit) (prof : NetworkVerifier.Check.Profile) (D : Device p),
    recordsCheck p c e = .accept pub prof → AllCertified c → D.Honest → D.Unforged →
      NetTiming.Accepted (declaredProgram p) (fun _ _ => ()) (buckets p) D.seen e.toEvidence ∨
        ∃ eg ig, Properties.Certifier.ParamsDigests p eg ig ∧ Collides (D.Hashed (certifiedOf c) e.toEvidence eg)

/-- (ii) What crossed each egress link is a prefix of its declared frames, at most `min(#frames, W·T·r) · 8B` bits. -/
def TrafficOut : Prop :=
  ∀ (p : NetworkVerifier.Check.Params) (a : Evidence) (seen : List (Seen p)), Properties.Certifier.EvidenceFits p a →
    Relation p a seen → ∀ ℓ : Fin p.egress.size,
      NetTiming.linkFrames (seen.take (buckets p)) ℓ <+: (declaredLink p a ℓ).frames.map (·.payload) ∧
      (NetTiming.linkFrames (seen.take (buckets p)) ℓ).flatten.length ≤
        min (declaredLink p a ℓ).frames.length (buckets p * p.grid.allocation) * (8 * p.grid.frameBytes)

/-- (v) The records check bounds the leak only by the number of openings: `#A · J^(W·T)` traffic patterns over a finite
set `A` of openings. Nothing in the check ties an opening to the ingress. -/
def PatternsLe : Prop :=
  ∀ (p : NetworkVerifier.Check.Params) (A : Finset Evidence) (J : ℕ),
    {seen : List (Seen p) | seen.length = buckets p ∧ (∀ x ∈ seen, x.jitter < J) ∧ ∃ a ∈ A, Relation p a seen}.encard ≤
      ((A.card * J ^ buckets p : ℕ) : ℕ∞)

/-- (iii) for the period check: a covert sender's good secrets number at most `2^K`, given `Run.Counted`. -/
def SecretsLe : Prop :=
  ∀ (p : NetworkVerifier.Period.Params) (c : NetworkVerifier.Period.Commitment) (e : NetworkVerifier.Period.Evidence)
    (pub : NetworkVerifier.Period.Public) (prof : NetworkVerifier.Period.Profile) (R : Run),
    periodCheck p c e = .accept pub prof → R.Shaped → R.Trusted → R.Registers → R.D.KS R.H → R.D.commit.Binds R.H →
      R.Counted p pub → {z | z ∈ R.Zs ∧ ∀ i, R.Good z i}.encard ≤ ((2 ^ pub.K : ℕ) : ℕ∞)

/-- (iv) An honest unit is accepted: the attester saw the declared traffic, the declared syncs are admitted, and each
phase has its one certified record, whose head is that of the grid the attester saw. -/
def HonestAccepted : Prop :=
  ∀ (p : NetworkVerifier.Check.Params) (c : NetworkVerifier.Records.Commitment) (e : NetworkVerifier.Records.ByteEvidence)
    (D : Device p) (eg ig : ByteArray), Properties.Certifier.EvidenceFits p e.toEvidence →
    Properties.Certifier.ParamsDigests p eg ig → Relation p e.toEvidence D.seen →
    (∀ ℓ : Fin p.egress.size, ∀ w < p.windows,
      Properties.Certifier.SyncAdmitted p e.toEvidence (declaredLink p e.toEvidence ℓ) w ∧
      ∃ r dg, Properties.NetworkRecords.recordsAt c .egress p.egress[ℓ] w = [.certified r] ∧
        Properties.NetworkRecords.CertificateVerifies p .egress p.egress[ℓ] w r dg ∧
        NetworkVerifier.recordHead p.egress[ℓ] .egress w (D.grid ℓ w) none p.grid eg true = .ok r.head) →
    (∀ l ∈ p.ingress.toList, ∀ w < p.windows, Properties.NetworkRecords.IngressRecord p c ig l w) →
    ∃ pub prof, recordsCheck p c e = .accept pub prof

/-- Finding: the period check does not verify the one-stage answers it reads. If the deployed `AnswersVerified` held, no
accepted period would have any answer. -/
def AnswersVerifiedOnlyVacuously : Prop :=
  Properties.NetworkPeriod.AnswersVerified →
    ∀ (p : NetworkVerifier.Period.Params) (c : NetworkVerifier.Period.Commitment) (e : NetworkVerifier.Period.Evidence)
      (pub : NetworkVerifier.Period.Public) (prof : NetworkVerifier.Period.Profile),
      periodCheck p c e = .accept pub prof → Properties.NetworkPeriod.answersRead e = #[]

/-- Finding: the period check's verdict does not depend on the jitter bound `K` is computed from. -/
def JitterUnread : Prop :=
  ∀ (p : NetworkVerifier.Period.Params) (c : NetworkVerifier.Period.Commitment) (e : NetworkVerifier.Period.Evidence) (J : ℕ),
    (∃ pub prof, periodCheck p c e = .accept pub prof) → ∃ pub prof, periodCheck { p with jitter := J } c e = .accept pub prof

end Verity.Constructions.Network.Plan
