import Proofs.Constructions.Pous.Verifier
import Proofs.Pous.PeriodWitnesses

/-!
# PoUS: completeness

* `complete`: `verify` accepts every run whose setup and session the deployed checks accept, and publishes `certify`
  of the point (`verify_iff`).
* `complete_of_setup`: with setup's completeness (`AcceptsComplete`, open in the deployed tree, a named premise here),
  an honest `C*` gives the setup half, so `verify` accepts once the challenger's session passes the composed check.
* `honest_ring`: the honest full-state server passes the ring audit with probability 1
  (`Pous.EndToEnd.SecurityProofs.honestPassesRing`).
* `honest_storage`: the storage bound's honest period meets `DeviceModel`, `Instantiates` and the charge at the
  deployed budget, and its certified run is accepted outside a SHA-512 collision of its own data, under
  `PrimeP16448` (`periodHeldDeployed_certified`). Its session challenges block 0 every round: nothing ties that session
  to the ring game's sample.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period PousVerifier PousVerifier.Properties MemoryAttester

/-- **The verifier accepts what the deployed checks accept.** -/
theorem complete (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence)
    (h : AcceptedAt p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session p.sessionId) :
    verify p pub e = .accept (RunProtocol.certify p.point) p.point :=
  (verify_iff p pub e _ _).2 ⟨h, rfl, rfl⟩

/-- **Setup's half from setup's completeness.** Under `AcceptsComplete` (open), a `C*` that decodes to the committed
payload at valid parameters is accepted and publishes some `pub`; a session the composed check accepts against `pub`
is then accepted by `verify`. -/
theorem complete_of_setup (setup : AcceptsComplete) (p : RunProtocol.Params) (e : RunProtocol.Evidence)
    (honest : HonestSetup p.point.params e.setup.commitment e.setup.store) :
    ∃ pub, SetupProtocol.protocol.check p.point.params e.setup.commitment e.setup.store = .accept pub () ∧
      (Run.checkAt SCHEMES p.point p.trusted.toList pub e.digests e.session p.sessionId = .ok () →
        verify p pub e = .accept (RunProtocol.certify p.point) p.point) := by
  obtain ⟨pub, u, h⟩ := setup _ _ _ honest
  cases u
  exact ⟨pub, h, fun hr => complete p pub e ⟨h, hr⟩⟩

/-- **The honest server passes the ring audit**: it keeps all `2^19 · 16,448` bits of `C` (more than `S₀`) and
answers by lookup with no query; it passes with probability 1 at every payload. -/
theorem honest_ring : HonestPassesRing := EndToEnd.SecurityProofs.honestPassesRing

/-- **The storage bound's premises hold of the honest period**, and its certified run is accepted outside a
collision of its own data. `PrimeP16448` is open in Lean. -/
theorem honest_storage (prime : P2.Assumptions.PrimeP16448) :
    DeviceModel honestRun Period.SecurityProofs.certifiedAudit honestStrategy RING_D RING_Q RING_L 1 ∧
      Instantiates Period.SecurityProofs.certifiedAudit honestStrategy ∧
      Fits honestDevice (honestRun.win .capacity).len 1 HONEST_S _root_.Pous.EndToEnd.S ∧
      ((∃ ω, Period.SecurityProofs.certifiedAudit.Accepts ω ∧ ¬ Period.SecurityProofs.certifiedAudit.Break ω) ∨
        Period.SecurityProofs.PlayCollision Period.SecurityProofs.certifiedAudit) :=
  Period.SecurityProofs.periodHeldDeployed_certified prime

/-- **The certified honest witness challenges block 0 in every round**: its challenger's session records 105 indices,
all 0. -/
theorem certified_indices (ω : Unit × Unit × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) :
    ∀ run ∈ (Period.SecurityProofs.certifiedAudit.device ω).sessions
        Period.SecurityProofs.certifiedPrivateKey.publicKey,
      run.coins.indices = Array.replicate 105 0 := by
  simp [Period.SecurityProofs.certifiedAudit, Period.SecurityProofs.honestChallengerRun,
    Period.SecurityProofs.honestCoins]

end Verity.Constructions.Pous
