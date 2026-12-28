import Proofs.Flock.Argument.Prover.Host
import Proofs.Flock.Argument.Masked.Accepts

/-!
# Completeness of the masked argument, for the deployed prover

`complete_of_deployed_masked`: `complete_of_masked_fitted` with the deployed prover (`honestReplyFw`) in place of the
modelled honest one, within the same `δZk t`, at any host that passes the honest values.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockArgument.Masked FlockDeploy
open Rounds (Message History)

/-- **The verdict against the deployed prover is the verdict against the modelled one.** -/
theorem accepts_honestReplyFw {s : Setting} {t : _root_.Flock.Stmt} (hc : CtxZ s t)
    {ms : _root_.Flock.ZkServer.Frame.MaskSlot} (hms : _root_.Flock.ZkServer.Drive.maskSlot t = .ok ms)
    {w : Claims.Flock.Wit} (hT : Traced t w) (ρ : ByteArray × FlockComplete.TapeZk)
    {host : (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128} (hh : HostIs t w ρ.2 host) (first : Message)
    (ω : Live s) :
    acceptsWith Verity.Flock.Masked.ops s (honestReplyFw host ms s t w ρ) first ω =
      acceptsWith Verity.Flock.Masked.ops s (honestReplyZkR sha512 s t w ρ) first ω := by
  unfold acceptsWith
  rw [runAt_honestReplyFw hc hms hT ρ hh first ω]

/-- **Completeness for the deployed masked prover**: at a fitted masked setting, the plain tag class, one table and a
served statement, on every witness that satisfies the statement, at every tape and first message of its turn's length, Core's
run against the deployed prover is accepted but with probability at most `δZk t` over the live coins. -/
theorem complete_of_deployed_masked {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ ms, _root_.Flock.ZkServer.Drive.maskSlot t = .ok ms →
      ∀ host : Claims.Flock.Wit → FlockComplete.TapeZk → (ℕ → Hash.Msg) → ℕ → ℕ → ℕ → Array _root_.Flock.F128,
        (∀ w ω, HostIs t w ω (host w ω)) → ∀ first : Message, first.length = 8 * 320 - 1 →
          RunCompleteWith Verity.Flock.Masked.ops s (Traced t)
            (fun w ρ => honestReplyFw (host w ρ.2) ms s t w ρ) first (δZk t) := by
  obtain ⟨t, hs, hC⟩ := complete_of_masked_fitted h hT hc hV
  refine ⟨t, hs, fun ms hms host hh first hf w hw ρ => ?_⟩
  have := hC first hf w hw ρ
  have e : acceptsWith Verity.Flock.Masked.ops s (honestReplyFw (host w ρ.2) ms s t w ρ) first =
      acceptsWith Verity.Flock.Masked.ops s (honestReplyZkR sha512 s t w ρ) first :=
    funext fun ω => accepts_honestReplyFw ⟨p, sample, h, hT, hc, hs⟩ hms hw ρ (hh w ρ.2) first ω
  simpa only [e] using this

end FlockArgument.Prover
