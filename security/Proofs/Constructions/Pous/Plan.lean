import Proofs.Constructions.Pous.Relation
import Proofs.Constructions.Pous.Verifier
import Proofs.Pous.PeriodDeployed
import Proofs.Pous.PeriodWitnesses

/-!
# PoUS: the statements still to prove (not imported by the umbrella; deleted when empty)
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous.Plan

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period _root_.Pous.Period.SecurityProofs PousVerifier PousVerifier.Properties MemoryAttester
  MemoryAttester.Properties
open scoped ENNReal

/-- Sound (a), unconditional: an accept publishes `certify` of the point, establishes `Setup`, and the answers or a
break. -/
def Sound : Prop :=
  ∀ (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence) (out : RunProtocol.Public)
    (prof : Run.Point), verify p pub e = .accept out prof → ∀ dev : Challengers,
      out = RunProtocol.certify p.point ∧
        Setup p.point p.trusted.toList e.setup.commitment e.setup.store pub e.session p.sessionId ∧
        (Answered dev e.session e.setup.store ∨
          Break p.point p.trusted.toList pub e.digests e.session dev e.setup.store)

/-- At the deployed point, an accept is the event the storage bound is about (`Pous.EndToEnd.Accepted`). -/
def AcceptedOfVerify : Prop :=
  ∀ (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence) (out : RunProtocol.Public)
    (prof : Run.Point), p.point = Run.DEPLOYED → verify p pub e = .accept out prof →
      Accepted p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session p.sessionId

/-- Sound (b), conditional: the storage bound, every hypothesis named. -/
def Storage : Prop :=
  _root_.Pous.P2.Assumptions.P2RingAuditSecure RING_D RING_Q RING_L →
    ∀ {ι α ΩW ΩQ : Type} [Fintype ι] [Fintype α] (d : ResourceAccounting.Device ι)
      (r : ResourceAccounting.Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
      (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) (round : ℕ) (S : ℝ),
      DeviceModel r P τ RING_D RING_Q RING_L round → Instantiates P τ →
        S * (r.win .capacity).len + d.chip + ((∑ i, d.cap i * round : ℕ) : ℝ) ≤ _root_.Pous.EndToEnd.S →
          ∀ o : ΩW × ΩQ,
            Pouw.pr (fun x : (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams =>
                P.Accepts (o.1, o.2, x) ∧ ¬ P.Break (o.1, o.2, x) ∧
                  (r.held (o.1, o.2, x) : ℝ) < S * (r.win .capacity).len) ≤
              (Params.δ : ℝ) + Params.εMax.toReal

/-- Sound (b): the ring-model audit at the deployed budget. -/
def Ring : Prop :=
  _root_.Pous.P2.Assumptions.P2RingAuditSecure 16446 (2 ^ 20) (2 ^ 64) →
    ∀ (session : ByteArray) (W : Bits sch.n) (A : Server S 16446 (2 ^ 20) (2 ^ 64)),
      pr (Passes session W A) ≤ ENNReal.ofReal Params.δ + Params.εMax

/-- The numbers: the error is `1% + 2^-128` and the state bound `⌊18/19 · 2^19 · 16,448⌋` bits. -/
def Numbers : Prop :=
  (Params.δ : ℝ) + Params.εMax.toReal = 1 / 100 + (2⁻¹ : ℝ) ^ 128 ∧ _root_.Pous.EndToEnd.S = 8169621180

/-- Sound (c), evidence: ideal permutations (`m1p`), not P2; unconditional. -/
def IdealPermutations : Prop := _root_.Pous.Guarantees.P2SlackFamilyUncond

/-- Complete: an accepted run is published with `certify`, and setup completeness gives the setup half. -/
def Complete : Prop :=
  ∀ (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence),
    AcceptedAt p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session p.sessionId →
      verify p pub e = .accept (RunProtocol.certify p.point) p.point

/-- Complete: the honest full-state server passes the ring audit with probability 1. -/
def HonestRing : Prop := HonestPassesRing

/-- Complete: the storage bound's honest period meets its premises, and a certified run is accepted outside a
collision (`PrimeP16448` a hypothesis). -/
def HonestStorage : Prop :=
  _root_.Pous.P2.Assumptions.PrimeP16448 →
    DeviceModel honestRun certifiedAudit honestStrategy RING_D RING_Q RING_L 1 ∧
      Instantiates certifiedAudit honestStrategy ∧
      Fits honestDevice (honestRun.win .capacity).len 1 HONEST_S _root_.Pous.EndToEnd.S ∧
      ((∃ ω, certifiedAudit.Accepts ω ∧ ¬ certifiedAudit.Break ω) ∨ PlayCollision certifiedAudit)

/-- The decoder tie, last. -/
def Decoder : Prop := DecodeIsModel

end Verity.Constructions.Pous.Plan
