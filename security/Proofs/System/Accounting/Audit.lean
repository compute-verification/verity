module

public import Definitions.System.Accounting.Audit
public import Proofs.Model.Argument

/-!
# An audit over a run: the proof

`AuditOver` is `Fixed` at each program's audited run, whose guarantee at the coins is weakened to the verifier's
verdict and set (`Sound.mono`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity ResourceAccounting Slowdown.Security

theorem AuditOver : Guarantees.AuditOver := by
  intro L E α₀ I p aud h
  refine Verity.SecurityProofs.Fixed I p fun P => ?_
  obtain ⟨ι, α, ΩW, ΩQ, ΩS, _, _, _, _, _, _, _, _, d, au, out, res, D, ε, hat, hc, hv, hD, hε, henf⟩ := h P
  refine ⟨ΩW × ΩQ × ΩS, inferInstance, inferInstance, out, hat, (enforces_coins_iff _ _).2 ?_⟩
  exact Sound.mono ((enforces_coins_iff _ _).1 henf) (fun ω hω => hv ω hω)
    (fun ω hω => hD ω (by rw [hc ω]; exact hω)) hε

end Slowdown.SecurityProofs
