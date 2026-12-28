import Proofs.Flock.Argument.Prover.Masked
import Proofs.Flock.Argument.Masked.Zk

/-!
# Zero knowledge moves from the modelled honest prover to the deployed one

`shvzk_deployed_of`: any SHVZK statement about Core's view of `honestReplyZkR` over a tape window is one about the
deployed prover (`honestReplyFw`), with the same simulator and error, at any host that passes the honest values. It takes
the statement as a hypothesis, so it does not import the headline: `shvzk_of_masked_fitted` and
`shvzk_of_masked_fitted_key` (`Masked/Shvzk.lean`) have its form.

The tape is still the model's window (`windowZk`), not the operating system's bytes: `Prover/Tape.lean` has that the
deployed samples are a tape of the model, not that the two laws are one.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open Rounds (Message History)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **SHVZK for the deployed masked prover from SHVZK for the modelled one.** -/
theorem shvzk_deployed_of (hc : CtxZ s t) {ms : _root_.Flock.ZkServer.Frame.MaskSlot}
    (hms : _root_.Flock.ZkServer.Drive.maskSlot t = .ok ms)
    {host : Claims.Flock.Wit → FlockComplete.TapeZk → (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128}
    (hh : ∀ w ω, HostIs t w ω (host w ω)) {Sims : (Unit × (Message × Live s) → PMF (Except String History)) → Prop}
    {Close : PMF (Except String History) → PMF (Except String History) → Prop}
    (h : Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
      (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
      (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp) Sims Close) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
      (fun _ w x => honestReplyFw (host w (windowZk.tape x).2) ms s t w (windowZk.tape x))
      (fun c : Message × Live s => c) (fun prover c _ => viewZk s prover c.1 c.2)
      (PMF.uniformOfFintype windowZk.Tp) Sims Close := by
  intro u
  obtain ⟨S, hS, hcl⟩ := h u
  refine ⟨S, hS, fun c w hw => ?_⟩
  have e : (fun x => viewZk s (honestReplyFw (host w (windowZk.tape x).2) ms s t w (windowZk.tape x)) c.2.1 c.2.2) =
      fun x => viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.2.1 c.2.2 := funext fun x =>
    runAt_honestReplyFw hc hms hw _ (hh _ _) c.2.1 c.2.2
  have h1 := hcl c w hw
  show Close ((fun x => viewZk s (honestReplyFw (host w (windowZk.tape x).2) ms s t w (windowZk.tape x)) c.2.1 c.2.2) <$>
    PMF.uniformOfFintype windowZk.Tp) (S c)
  rw [e]
  exact h1

end FlockArgument.Prover
