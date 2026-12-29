module

public import Proofs.Constructions.PoUS.Verifier
public import Proofs.Pous.PeriodWitnesses

/-!
# PoUS: completeness

* `complete`: `verify` accepts every run whose setup and session the deployed checks accept, and publishes `certify`
  of the point (`verify_iff`).
* `complete_of_setup`: with setup's completeness (`AcceptsComplete`, open in the deployed tree, a named premise here),
  an honest `C*` gives the setup half, so `verify` accepts once the challenger's session passes the composed check.
* The storage bound's premises hold with an accept, outside a SHA-512 collision of the run's own data: the deployed
  `Pous.Period.SecurityProofs.periodHeld_certified`, under `PrimeP16448`. Its session challenges block 0 every round
  (`certified_indices`): nothing ties that session to the ring game's sample.
-/

@[expose] public section

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.PoUS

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

/-- **The certified honest witness challenges block 0 in every round**: its challenger's session records 105 indices,
all 0. -/
theorem certified_indices (ω : Unit × Unit × ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams)) :
    ∀ run ∈ (Period.SecurityProofs.certifiedAudit.device ω).sessions
        Period.SecurityProofs.certifiedPrivateKey.publicKey,
      run.coins.indices = Array.replicate 105 0 := by
  simp [Period.SecurityProofs.certifiedAudit, Period.SecurityProofs.honestChallengerRun,
    Period.SecurityProofs.honestCoins]

end Verity.Constructions.PoUS
