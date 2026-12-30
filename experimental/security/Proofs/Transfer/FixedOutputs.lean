module

public import security.Proofs.Transfer.Subsets

/-! Vary the challenges with the task input held fixed. Then vary
    the task input with the challenges held fixed. Relate the two
    costs by counting the same actual output gates. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical

variable {A R I J Y D : Type} {rs : List R} {xs : List A}
    {L K α δ den : Nat} {C : CircuitDescription BitOp}
    {feed : C.Gate → I} {pin : J → C.Gate}

/-- Reproducing a fixed vector takes no gates if both literals
    are available, even when the vector is large. -/
theorem fixed_vector {X : R → I → Bool} {E : R → Prop} {Z : R → Y → Bool}
    (lit : Bool → I) (literal : ∀ r b, X r (lit b) = b)
    (value : Y → Bool) (fixed : ∀ r, E r → Z r = value) :
    X ⟶[BitOp.eval,E,0,0] Z := by
  apply (Complexity.no_message _ _).mpr
  let B : CircuitDescription BitOp :=
    { size := 2, gate := fun _ => .input, outputCount := 0, output := Fin.elim0 }
  refine ⟨B,by simp [B,CircuitDescription.computedGates,CircuitDescription.computed,List.finRange],
    fun i => lit (i.val == 1),fun j => if value j then 1 else 0,?_⟩
  intro r hr
  rw [fixed r hr]
  funext j
  simp only [Function.comp_apply]
  rw [B.evaluate_input _ _ _ (by rfl)]
  simp only [Function.comp_apply,literal]
  cases h : value j <;> rfl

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
  exact subset_transfer hard often passed read (fixed_vector lit literal value fixed)

/-- If joint success is frequent under independent draws, we can
    hold either input fixed and retain that frequency. The two
    resulting families need not intersect. -/
theorem two_axes {E : A × R → Prop}
    (often : max α δ * (pairs xs rs).length < den * hits (pairs xs rs) E) :
    (∃ x, α*rs.length < den*hits rs (fun r => E (x,r))) ∧
    (∃ r, δ*xs.length < den*hits xs (fun x => E (x,r))) := by
  have row {U B : Type} (us : List U) (bs : List B) (P : U × B → Prop)
      (n : Nat) (freq : n * (pairs us bs).length < den * hits (pairs us bs) P) :
      ∃ u, n*bs.length < den*hits bs (fun b => P (u,b)) := by
    apply byContradiction
    intro no
    have le := bound_rows us bs P (fun _ => True) den (n*bs.length)
      (fun u _ => by rw [ite_true]; exact Nat.le_of_not_gt fun h => no ⟨u,h⟩)
    exact Nat.not_le_of_gt freq (by simpa [hits,Nat.mul_left_comm] using le)
  have low n (le : n ≤ max α δ) :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (pairs xs rs).length le) often
  refine ⟨row xs rs E _ (low _ (Nat.le_max_left _ _)),?_⟩
  have column := low _ (Nat.le_max_right _ _)
  rw [swap,pairs_length,Nat.mul_comm xs.length] at column
  exact row rs xs (fun p => E p.swap) _ (by rwa [pairs_length])

/-- Vary challenges at one task input, then vary task inputs at
    one challenge. The very same output pins are counted both times.
    The task may share every input with the declared computation. -/
theorem joint_by_subset {g k : Nat} {X : A × R → I → Bool} {data : A → D → Bool}
    (layout : ∀ r, ∃ f : I → D, ∀ x, X (x,r) = data x ∘ f)
    {check : A → R → (J → Bool) → Prop}
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => X (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) α den)
    {Q : A → R → (Y → Bool) → Prop}
    (need : ∀ r, Task.Hard xs (fun y => ∃ (B : CircuitDescription BitOp)
      (f : B.Gate → D) (p : Y → B.Gate), (used B p).length < K ∧
      ∀ x, trace B f data x ∘ p = y x) (fun x => Q x r) δ den)
    (simple : ∀ x E (y : R → Y → Bool), (∀ r, E r → Q x r (y r)) →
      (fun r => X (x,r)) ⟶[BitOp.eval,E,g,k] y)
    (room : C.computedGates.length + (g+k) < L + K)
    (feed : C.Gate → I) (pin : J → C.Gate) (read : Y → C.Gate) :
    let ok := fun w => check w.1 w.2 (trace C feed X w ∘ pin)
    den * hits (pairs xs rs) (fun w => ok w ∧ Q w.1 w.2 (trace C feed X w ∘ read)) ≤
      max α δ * (pairs xs rs).length := by
  intro ok
  let E := fun w => ok w ∧ Q w.1 w.2 (trace C feed X w ∘ read)
  apply Nat.le_of_not_gt
  intro frequent
  obtain ⟨⟨x,row⟩,⟨r,col⟩⟩ := two_axes (E := E) frequent
  have count := subset_transfer (feed := feed) (pin := pin) (hard x) row
    (fun _ h => h.1) read (simple x _ _ (fun _ h => h.2))
  obtain ⟨f,law⟩ := layout r
  apply Nat.not_le_of_gt col
  apply Nat.le_trans (Nat.mul_le_mul_left den (hits.mono xs (fun _ h => h.2)))
  refine need r (fun x => trace C feed X (x,r) ∘ read) ⟨C,f ∘ feed,read,by omega,?_⟩
  intro z
  dsimp only [trace]
  rw [law]
  rfl

/-- A deterministic task needs no additional gates or bits once the
    task input is fixed. Its answer can be used as a literal vector. -/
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
  apply joint_by_subset (g := 0) (k := 0) (K := K)
    (Q := fun x _ y => y = Q x) layout hard _ _ room feed pin read
  · rintro r y ⟨B,f,p,few,eq⟩
    exact need _ B f p (fun x h => (eq x).trans h) few
  intro x E y fixed
  exact fixed_vector lit (fun r => literal (x,r)) (Q x) fixed

end Verity.Transfer
