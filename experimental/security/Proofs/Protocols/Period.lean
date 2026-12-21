import security.Proofs.Protocols.SPOT

namespace Verity.Accounting
open Security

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
  have fixed : (fun w : {w // ¬late w} => w.val.1) ⟶[∞,0] (fun w => M w.val) :=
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

end Verity.Accounting
