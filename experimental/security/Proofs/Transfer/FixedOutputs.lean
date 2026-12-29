import security.Proofs.Transfer.Sources
import security.Proofs.Transfer.Bound

/-! For fixed task data, any vector that is predictable on the
    successful challenges can be supplied by literals there. Count
    its distinct computed sources, regardless of their other uses. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {A R I J Y D : Type} {rs : List R} {xs : List A}
    {L K α δ den : Nat} {C : CircuitDescription BitOp}
    {feed : C.Gate → I} {pin : J → C.Gate}

/-- Keep the challenge problem and the private task separate. If
    checking the report forces L gates, at most the remaining gates
    can directly supply a vector fixed on that same family of draws. -/
theorem predictable_outputs {X : R → I → Bool}
    (lit : Bool → I) (literal : ∀ r b, X r (lit b) = b)
    {check : R → (J → Bool) → Prop}
    (hard : Task.Hard rs (fun y => ∃ g < L, X ⟶[BitOp.eval,fun _ => True,g] y)
      check α den)
    {E : R → Prop} (often : α * rs.length < den * hits rs E)
    (passed : ∀ r, E r → check r (trace C feed X r ∘ pin))
    (read : Y → C.Gate) (value : Y → Bool)
    (fixed : ∀ r, E r → trace C feed X r ∘ read = value) :
    L + (used C read).length ≤ C.computedGates.length := by
  letI : Nonempty I := ⟨lit false⟩
  obtain ⟨B,cost,f,p,agree⟩ := splice C feed read X (fun _ => value) E fixed pin
  let wire := Sum.elim (id : I → I) (lit ∘ value)
  let y r := trace B (wire ∘ f) X r ∘ p
  have same r (hr : E r) : y r = trace C feed X r ∘ pin := by
    have h : X r ∘ wire = Sum.elim (X r) value := by
      funext i
      cases i with
      | inl => rfl
      | inr j => exact literal r (value j)
    exact (congrArg (fun a => B.evaluate BitOp.eval (a ∘ f) ∘ p) h).trans (agree r hr)
  have lower : L ≤ B.computedGates.length := by
    apply Nat.le_of_not_gt
    intro small
    have bound := hard y ⟨_,small,B,Nat.le_refl _,_,p,fun _ _ => rfl⟩
    exact Nat.not_le_of_gt often (Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono rs
      (fun r hr => by change check r (y r); rw [same r hr]; exact passed r hr))) bound)
  have le : (used C read).length ≤ C.computedGates.length := List.length_filter_le _ _
  omega

/-- Vary challenges at one task input, then vary task inputs at
    one challenge. The very same output pins are counted both times.
    The task may share every input with the declared computation. -/
theorem joint_by_outputs {X : A × R → I → Bool} {data : A → D → Bool}
    (lit : Bool → I) (literal : ∀ w b, X w (lit b) = b)
    (layout : ∀ r, ∃ f : I → D, ∀ x, X (x,r) = data x ∘ f)
    {check : A → R → (J → Bool) → Prop}
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => X (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) α den)
    {Q : A → Y → Bool} (need : SourceBound xs data Q K δ den)
    (room : C.computedGates.length < L + K)
    (feed : C.Gate → I) (pin : J → C.Gate) (read : Y → C.Gate) :
    let ok := fun w => check w.1 w.2 (trace C feed X w ∘ pin)
    den * hits (pairs xs rs) (fun w => ok w ∧ trace C feed X w ∘ read = Q w.1) ≤
      max α δ * (pairs xs rs).length := by
  intro ok
  let E := fun w => ok w ∧ trace C feed X w ∘ read = Q w.1
  by_cases few : (used C read).length < K
  · rw [swap]
    have cols := bound_rows rs xs (fun p => E p.swap) (fun _ => True) den
        (δ * xs.length) (by
      intro r _
      obtain ⟨f,law⟩ := layout r
      rw [ite_true]
      apply need _ C (f ∘ feed) read _ few
      intro x h
      have yes := h.2
      change C.evaluate BitOp.eval (X (x,r) ∘ feed) ∘ read = Q x at yes
      rw [law] at yes
      exact yes)
    exact Nat.le_trans cols (by
      simpa [hits,Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc] using
        Nat.mul_le_mul_right (pairs xs rs).length (Nat.le_max_right α δ))
  have rows := bound_rows xs rs E (fun _ => True) den (α * rs.length) (by
    intro x _
    rw [ite_true]
    apply Nat.le_of_not_gt
    intro often
    have count := predictable_outputs (feed := feed) (pin := pin) lit
      (fun r => literal (x,r)) (hard x) often (fun _ h => h.1) read (Q x) (fun _ h => h.2)
    omega)
  exact Nat.le_trans rows (by
    simpa [hits,Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc] using
      Nat.mul_le_mul_right (pairs xs rs).length (Nat.le_max_left α δ))

end Verity.Transfer
