module

public import verity.circuits.Evaluation
public import security.Proofs.Training.Task
public import security.Proofs.Accounting.Compute.Block

@[expose] public section

set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {d g b : Nat} {I O J : Type} {Op : Nat → Type}
  {eval : ∀ {n}, Op n → Bits n → Bool} {E : Data d → Prop}
  {z : Data d → I → Bool} {y : Data d → O → Bool}

/-- Each free bit is determined by a fixed half of the labels.
    Arbitrary reuse and preprocessing within that half are free. -/
def separate (E : Data d → Prop) (z : Data d → I → Bool) :=
  ∃ owner : I → Bool, ∀ i u v, E u → E v →
    side (owner i) u = side (owner i) v → z u i = z v i

private theorem lookup {A : Type} {x y : A → Bool} {l : List A}
    (h : x ∘ l.get = y ∘ l.get) {i : A} (mem : i ∈ l) : x i = y i := by
  obtain ⟨j,_,rfl⟩ := List.mem_iff_get.mp mem
  exact congrFun h j

/-- A d-bit linear model is exported by the deadline. Partition its outputs
    into direct reads of the right half and everything else. Given the right
    labels we only need the latter outputs. Given the left labels we only
    need the former outputs, the computed gates and the credited bits. Use the
    shorter description. Repeated gates cost one bit even with fanout. -/
theorem work {mixed : Data d → J → Bool} (cap : possibilities E mixed (2^b))
    (small : (fun w => Sum.elim (z w) (mixed w)) ⟶[eval, E, g] y)
    (split : separate E z) (readout : Fin d → O) :
    hits (worlds d) (fun w => E w ∧ learned w (predict (y w ∘ readout))) ≤
      2^d * 2^((d+g+b)/2) := by
  obtain ⟨q,cost,feed,read,ok⟩ := small
  obtain ⟨owner,localBit⟩ := split
  let who := Sum.elim owner (fun _ : J => true)
  let τ := fun w => q.evaluate eval (Sum.elim (z w) (mixed w) ∘ feed)
  let out := read ∘ readout
  let raw := fun i => !(q.computed (out i)) && !(who (feed (out i)))
  let right := (List.finRange d).filter raw
  let rest := (List.finRange d).filter fun i => !raw i
  let good := fun w => E w ∧ learned w (predict (y w ∘ readout))
  have decoded (w) (h : good w) : weights w = τ w ∘ out := by
    rw [linear h.2,← ok w h.1]
    rfl
  have byWire (u v) (hu : good u) (hv : good v) (i : Fin d)
      (input : q.computed (out i) = false)
      (same : side (who (feed (out i))) u = side (who (feed (out i))) v)
      (needed : who (feed (out i)) = true → mixed u = mixed v) :
      τ u (out i) = τ v (out i) := by
    unfold τ
    rw [q.evaluate_input eval _ _ input,q.evaluate_input eval _ _ input]
    simp only [Function.comp_apply]
    cases h : feed (out i) with
    | inl j => rw [h] at same; exact localBit _ u v hu.1 hv.1 same
    | inr j => rw [h] at needed; exact congrFun (needed rfl) j
  have sum : right.length + rest.length = d := by
    have partition (l : List (Fin d)) :
        (l.filter raw).length + (l.filter fun i => !raw i).length = l.length := by
      induction l with
      | nil => rfl
      | cons i l ih => cases e : raw i <;> simp [e] <;> omega
    simpa [right,rest] using partition (List.finRange d)
  by_cases short : rest.length ≤ (d+g+b)/2
  · apply Nat.le_trans _ (Nat.mul_le_mul_left (2^d) (Nat.pow_le_pow_right (by decide : 0 < 2) short))
    apply ((bits good (side false)).pair (bits good (fun w => (τ w ∘ out) ∘ rest.get))).count _
      (unique d)
    intro u v hu hv eq
    obtain ⟨same,other⟩ := Prod.mk.inj eq
    apply recover same
    rw [decoded u hu,decoded v hv]
    funext i
    cases e : raw i with
    | false => exact lookup other (by simp [rest,e])
    | true =>
      simp [raw] at e
      exact byWire u v hu hv i e.1 (e.2.symm ▸ same) (by simp [e.2])
  · have le : right.length + q.computedGates.length + b ≤ (d+g+b)/2 := by omega
    apply Nat.le_trans _ (Nat.mul_le_mul_left (2^d) (Nat.pow_le_pow_right (by decide : 0 < 2) le))
    rw [Nat.pow_add,Nat.pow_add]
    apply ((bits good (side true)).pair
      (((bits good (fun w => (τ w ∘ out) ∘ right.get)).pair
       (bits good (fun w => τ w ∘ q.computedGates.get))).pair
       (cap.restrict (fun _ h => h.1)))).count _ (unique d)
    intro u v hu hv eq
    obtain ⟨same,extra⟩ := Prod.mk.inj eq
    obtain ⟨other,known⟩ := Prod.mk.inj extra
    obtain ⟨rawEq,computedEq⟩ := Prod.mk.inj other
    apply recover same
    rw [decoded u hu,decoded v hv]
    funext i
    cases e : q.computed (out i) with
    | true => exact lookup computedEq (List.mem_filter.mpr ⟨List.mem_finRange _,e⟩)
    | false =>
      cases h : who (feed (out i)) with
      | true => exact byWire u v hu hv i e (h.symm ▸ same) (fun _ => known)
      | false => exact lookup rawEq (by simp [right,raw,h,e])

end Verity.Learning
