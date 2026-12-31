module

import all Init.Data.Nat.Power2.Basic
public import Proofs.Constructions.FlockTyped.InnerLaw
public import Proofs.Constructions.FlockTyped.DeployedForms
public import Proofs.Constructions.FlockTyped.DeployedOpeningResidual

/-! The deployed inner check's rows against the typed ones: the triple's rows (`triple_deployed`), the batched row
(`batchRows_deployed`), and its coefficients against Y (`padDot_deployed`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine
open _root_.Flock (F128)

/-- The pads' code has 2^`innerDepth` columns. -/
theorem innerDepth_pow (k : ℕ) : (k + innerPadding).nextPowerOfTwo * 2 ^ 3 = 2 ^ innerDepth k := by
  obtain ⟨j, hj⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (k + innerPadding)
  rw [innerDepth, hj, Nat.log2_two_pow, pow_add]

section rows
variable {S : Constraints}

/-- A form's coefficients against Y, on both sides. -/
theorem padDot_deployed {x : _root_.Flock.Zk.Lin} {a : Affine F128 (padCount S)} (h : FormIs x a) (y : Array F128) :
    padDot a.coeff y.toList = _root_.Flock.dot x.a y := by
  refine read.injective ?_
  rw [show read (_root_.Flock.dot x.a y) = fOf (_root_.Flock.dot x.a y) from rfl, fOf_dot _ _ _ h.size, padDot,
    foldr_finRange, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_mul, ← h.coeff, toList_getD]
  rfl

/-- **The deployed batched row is the typed one.** -/
theorem batchRows_deployed {cons : Array (String × _root_.Flock.Zk.Lin)}
    {rs : List (Equation (Affine F128 (padCount S)))}
    (rows : RowsAre cons rs) (γ : Array F128) (size : γ.size = rs.length) :
    FormIs (_root_.Flock.Zk.Lin.combo γ (cons.map (·.2)) (padCount S)) (batchRows rs γ.toList) := by
  have count : cons.size = rs.length := by simpa using rows.length_eq
  have row : ∀ i : Fin rs.length, FormIs (cons.map (·.2))[i.val]! (rs[i].1 + rs[i].2) := fun i => by
    have hi : i.val < cons.size := by rw [count]; exact i.isLt
    rw [getElem!_pos _ _ (by simpa using hi), Array.getElem_map]
    exact rows.get (by simpa using hi) i.isLt
  have c := FormIs.combo (k := padCount S) size (by simpa using count) row
  refine ⟨c.const.trans ?_, c.size, fun i => (c.coeff i).trans ?_⟩
  · refine Eq.trans ?_ ((batchRows_part (fun a : Affine F128 (padCount S) => a.const) (fun _ _ => rfl) (fun _ _ => rfl)
      rs γ.toList 0 (by simpa using size)).trans (zero_add _)).symm
    simp only [toList_getD]
  · refine Eq.trans ?_ ((batchRows_part (fun a : Affine F128 (padCount S) => a.coeff i) (fun _ _ => rfl)
      (fun _ _ => rfl) rs γ.toList 0 (by simpa using size)).trans (zero_add _)).symm
    simp only [toList_getD]

/-- The triple's forms' constants, and their coefficients at pad i. -/
theorem tripleRows_forms {E : Type} [Add E] [Mul E] [Zero E] [OfNat E 1] (ε ρ σ : E) (i : Fin (padCount S)) :
    let at_ := fun s : Slot S => if i = s.index then (1 : E) else 0
    ((tripleRows (S := S) ε ρ σ).map fun e => (e.1 + e.2).const) =
        [0 * ε + 0 + ρ, 0 + 0 + σ, 0 * ε + 0 + 0 * σ + 0 * ρ + ρ * σ] ∧
      ((tripleRows (S := S) ε ρ σ).map fun e => (e.1 + e.2).coeff i) =
        [at_ .a * ε + at_ .x + 0, at_ .b + at_ .y + 0, at_ .product * ε + at_ .w + at_ .x * σ + at_ .y * ρ + 0] :=
  ⟨rfl, rfl⟩

/-- **The deployed triple is the typed one's rows.** -/
theorem triple_deployed (ε ρ σ : F128) :
    RowsAre (_root_.Flock.Zk.triple (layoutOf S) ε ρ σ) (tripleRows (S := S) ε ρ σ) := by
  have zero := reads_zero (padCount S)
  have inj : ∀ s s' : Slot S, s.index = s'.index ↔ s = s' := fun s s' => Slot.index_injective.eq_iff
  have forms := tripleRows_forms (S := S) ε ρ σ
  have consts := (forms (Slot.a : Slot S).index).1
  unfold _root_.Flock.Zk.triple
  dsimp only
  rw [layoutOf_len, layout_a, layout_b, layout_product, layout_x, layout_y, layout_w]
  unfold tripleRows at forms consts ⊢
  simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at forms consts
  have r₀ := reads_set (reads_set zero (Slot.a : Slot S).index ε) (Slot.x : Slot S).index 1
  have r₁ := reads_set (reads_set zero (Slot.b : Slot S).index 1) (Slot.y : Slot S).index 1
  have r₂ := reads_set (reads_set (reads_set (reads_set zero (Slot.product : Slot S).index ε) (Slot.w : Slot S).index 1)
    (Slot.x : Slot S).index σ) (Slot.y : Slot S).index ρ
  refine .cons ⟨?_, ?_, fun i => ?_⟩ (.cons ⟨?_, ?_, fun i => ?_⟩ (.cons ⟨?_, ?_, fun i => ?_⟩ .nil)) <;> dsimp only
  · rw [consts.1]; simp
  · exact r₀.1
  · rw [r₀.2, (forms i).2.1]
    by_cases h₁ : i = (Slot.a : Slot S).index
    · subst h₁; simp [inj]
    · simp [h₁]
  · rw [consts.2.1]; simp
  · exact r₁.1
  · rw [r₁.2, (forms i).2.2.1]
    by_cases h₁ : i = (Slot.b : Slot S).index
    · subst h₁; simp [inj]
    · simp [h₁]
  · rw [consts.2.2]; simp
  · exact r₂.1
  · rw [r₂.2, (forms i).2.2.2]
    by_cases h₁ : i = (Slot.product : Slot S).index
    · subst h₁; simp [inj]
    by_cases h₂ : i = (Slot.w : Slot S).index
    · subst h₂; simp [inj]
    by_cases h₃ : i = (Slot.x : Slot S).index
    · subst h₃; simp [inj]
    simp [h₁, h₂, h₃]

end rows

end Constructions.FlockTyped.Deployed
