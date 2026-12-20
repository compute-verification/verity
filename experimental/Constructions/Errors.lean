import security.Protocols.SPOT

namespace Verity.Accounting
open Security

/-- The second tile wraps around from 3 to 0. -/
def pair (i : Fin 4) (j : Fin 2) : Fin 4 := if j = 0 then i else i + 1

@[simp] theorem pair_zero (i : Fin 4) : pair i 0 = i := rfl
@[simp] theorem pair_one (i : Fin 4) : pair i 1 = i + 1 := rfl

theorem pair_distinct (i : Fin 4) : pair i 0 ≠ pair i 1 := by
  revert i
  decide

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

variable {H R C B I : Type}

/-- Every count includes every continuation, including refusals and aborts. -/
def atMost (histories : List H) (coins : List R) (n : Nat) (event : H × R → Prop) :=
  hits (histories.flatMap fun h => coins.map (Prod.mk h)) event ≤ n

/-- Conditional soundness for one period. Timing or binding failures can
    invalidate the fixed set. Child proof errors can hide a sampled error.
    The physical premise must connect a correct declaration and successful
    checks to the actual computation, except on the charged event.
    No independence between failures is needed. -/
theorem period_sound (histories : List H) (coins : List R)
    (sample : H × R → I → B) (k : Nat)
    (rate : ∀ h (bad : B → Prop), (∃ b, bad b) →
      hits coins (fun r => ∀ j, ¬bad (sample (h,r) j)) ≤ k)
    (one : H × R → Prop) (actual : H × R → C) (prohibited : C → Prop)
    (M : H × R → B → Prop) (late child physical : H × R → Prop) (δ₁ δ₂ δ₃ : Nat)
    (early : ∀ u v, ¬late u → ¬late v → u.1 = v.1 → M u = M v)
    (checked : ∀ w, one w → ¬late w → ¬child w → ∀ j, ¬M w (sample w j))
    (safe : ∀ w, one w → ¬late w → ¬child w → ¬physical w →
      (∀ b, ¬M w b) → ¬prohibited (actual w))
    (hlate : atMost histories coins δ₁ late)
    (hchild : atMost histories coins δ₂ child)
    (hphysical : atMost histories coins δ₃ physical) :
    Sound one actual prohibited (atMost histories coins (histories.length * k + δ₁ + δ₂ + δ₃)) := by
  -- Extend the fixed set from timely, bound runs to all histories.
  have fixed : FixedBy (fun w : {w // ¬late w} => w.val.1) (fun w => M w.val) :=
    fun u v => early u.val v.val u.property v.property
  obtain ⟨bad,agree⟩ := fixed.factor
  have same (w) (ok : ¬late w) : M w = bad w.1 := agree ⟨w,ok⟩
  let pass := fun w => one w ∧ ¬late w ∧ ¬child w
  have missed := sampling histories coins (fun w => bad w.1) pass
    (fun w incorrect => ∀ j, ¬incorrect (sample w j)) k (fun _ _ eq => congrArg bad eq)
    (fun w ok => by rw [← same w ok.2.1]; exact checked w ok.1 ok.2.1 ok.2.2) rate
  have failures : atMost histories coins (δ₁ + (δ₂ + δ₃))
      (fun w => late w ∨ child w ∨ physical w) :=
    Nat.le_trans (hits.split _ (fun _ h => h)) (Nat.add_le_add hlate
      (Nat.le_trans (hits.split _ (fun _ h => h)) (Nat.add_le_add hchild hphysical)))
  unfold Sound atMost
  rw [Nat.add_assoc _ _ δ₃, Nat.add_assoc]
  refine Nat.le_trans (hits.split _ ?_) (Nat.add_le_add missed failures)
  intro w ok
  by_cases fail : late w ∨ child w ∨ physical w
  · exact .inr fail
  simp only [not_or] at fail
  obtain ⟨l,c,p⟩ := fail
  refine .inl ⟨⟨ok.1,l,c⟩,?_⟩
  rw [← same w l]
  exact Classical.byContradiction fun none =>
    safe w ok.1 l c p (fun b hb => none ⟨b,hb⟩) ok.2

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
  period_sound histories (List.finRange 4) (fun w => pair w.2) 2 (fun _ => pair_rate)
    one actual prohibited M late child physical δ₁ δ₂ δ₃ early checked safe hlate hchild hphysical

end Verity.Accounting
