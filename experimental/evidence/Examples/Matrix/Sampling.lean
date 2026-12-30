module

public import evidence.Examples.Matrix.Run
public import security.Proofs.Protocols.Sampling

@[expose] public section

namespace Verity.Accounting
open Security

/-- Any one incorrect tile rules out two starting positions. -/
theorem pair_rate (bad : Fin 4 → Prop) (nonempty : ∃ b, bad b) :
    hits (List.finRange 4) (fun i => ∀ j, ¬bad (pair i j)) ≤ 2 := by
  obtain ⟨b,hb⟩ := nonempty
  refine Nat.le_trans (hits.mono _ (b := fun i => pair i 0 ≠ b ∧ pair i 1 ≠ b) ?_) ?_
  · intro i clean
    have avoid (j : Fin 2) (eq : pair i j = b) : False := clean j (eq.symm ▸ hb)
    exact ⟨avoid 0,avoid 1⟩
  · rw [hits.count _ (fun i => pair i 0 != b && pair i 1 != b) (by intro i; simp)]
    clear hb
    revert b
    decide

variable {H C : Type}

/-- Two distinct tiles per period. Four equiprobable continuations per
    history charge at most two misses, plus the three failure counts. -/
theorem pair_sound (histories : List H)
    (one : H × Fin 4 → Prop) (actual : H × Fin 4 → C) (prohibited : C → Prop)
    (M : H × Fin 4 → Fin 4 → Prop) (late child physical : H × Fin 4 → Prop)
    (δ₁ δ₂ δ₃ : Nat)
    (early : ∀ u v, ¬late u → ¬late v → u.1 = v.1 → M u = M v)
    (checked : ∀ w, one w → ¬late w → ¬child w → ∀ j, ¬M w (pair w.2 j))
    (safe : ∀ w, one w → ¬late w → ¬child w → ¬physical w →
      (∀ b, ¬M w b) → ¬prohibited (actual w))
    (hlate : atMost histories (List.finRange 4) δ₁ late)
    (hchild : atMost histories (List.finRange 4) δ₂ child)
    (hphysical : atMost histories (List.finRange 4) δ₃ physical) :
    Sound one actual prohibited
      (atMost histories (List.finRange 4) (histories.length * 2 + δ₁ + δ₂ + δ₃)) :=
  sampling_sound histories (List.finRange 4) (fun w => pair w.2) 2 (fun _ => pair_rate)
    one actual prohibited M late child physical δ₁ δ₂ δ₃ early checked safe hlate hchild hphysical

end Verity.Accounting

namespace Verity.Matrix
open Accounting

/-- A single opening table witnesses both selected tile equations. -/
theorem sampled {s : Request} {a : Answer} (ok : relation s a = true) :
    Security.Sampled (pair s.start)
      (fun t τ => ∀ k, τ (ports t k) = recover s.declaration (ports t k))
      (correct s.declaration.salt) :=
  ⟨recover s.declaration, fun j => ⟨fun _ => rfl,selected ok j⟩⟩

end Verity.Matrix
