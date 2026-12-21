import security.Definitions.Complexity
import verity.Circuit.Query
namespace Verity.Complexity
open CircuitDescription PoUW
variable {Op : Nat → Type} {Run I J L O : Type} {c r k a p n m : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  {X : Run → I → Bool} {Y : Run → J → Bool} {Z : Run → L → Bool}

private theorem route (h : fits eval E X Y c) (f : I → L)
    (wiring : ∀ w, E w → Z w ∘ f = X w) : fits eval E Z Y c := by
  obtain ⟨d,b,g,o,h⟩ := h
  refine ⟨d,b,f ∘ g,o,fun w hw => ?_⟩
  change d.evaluate eval ((Z w ∘ f) ∘ g) ∘ o = Y w
  rw [wiring w hw]
  exact h w hw

theorem project (h : Possible eval E X Y c k) (f : L → J) :
    Possible eval E X (fun w => Y w ∘ f) c k := by
  obtain ⟨μ,d,b,g,o,h⟩ := h
  exact ⟨μ,d,b,g,o ∘ f,fun w hw => congrArg (· ∘ f) (h w hw)⟩

theorem relax (h : Possible eval E X Y c k) (hc : c ≤ r) (hk : k ≤ a) :
    Possible eval E X Y r a := by
  obtain ⟨μ,d,b,g,o,h⟩ := h
  let msg (w : Run) (i : Fin a) := if t : i.val < k then μ w ⟨i.val,t⟩ else false
  refine ⟨msg,d,Nat.le_trans b hc,Sum.map id (Fin.castLE hk) ∘ g,o,?_⟩
  intro w hw
  have eq : joint X msg w ∘ Sum.map id (Fin.castLE hk) = joint X μ w := by
    funext i
    cases i with
    | inl _ => rfl
    | inr j => simp [joint,msg,j.isLt]
  change d.evaluate eval ((joint X msg w ∘ Sum.map id (Fin.castLE hk)) ∘ g) ∘ o = Y w
  rw [eq]
  exact h w hw

/-- A dependency consumes no further bits exactly when an ordinary
    circuit on the available values suffices. -/
theorem no_message : Possible eval E X Y c 0 ↔ fits eval E X Y c := by
  constructor
  · rintro ⟨μ,h⟩
    refine route eval E h (Sum.elim id Fin.elim0) ?_
    intro w _
    funext i
    cases i with
    | inl _ => rfl
    | inr j => exact Fin.elim0 j
  · intro h
    exact ⟨fun _ => Fin.elim0,route eval E h Sum.inl (fun _ _ => rfl)⟩

/-- A raw finite tuple is always a possible message. -/
theorem raw (X : Run → I → Bool) (Y : Run → Fin n → Bool) (c : Nat) :
    Possible eval E X Y c n := by
  let inputs : CircuitDescription Op :=
    ⟨n,fun _ => .input,0,Fin.elim0,.empty⟩
  refine ⟨Y,inputs,?_,Sum.inr,id,?_⟩
  · have empty : gates inputs = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro g h
      have active := (List.mem_filter.mp h).2
      exact Bool.false_ne_true active
    simp [empty]
  · intro w _
    funext i
    exact inputs.evaluate_input eval _ i (by rfl)

private theorem least {P : Nat → Prop} {b : Nat} (h : P b) :
    ∃ k, P k ∧ ∀ j, P j → k ≤ j := by
  classical
  induction b using Nat.strongRecOn with
  | ind b ih =>
    by_cases l : ∃ j, j < b ∧ P j
    · obtain ⟨j,lt,pj⟩ := l
      exact ih j lt pj
    · exact ⟨b,h,fun j pj => Nat.le_of_not_lt fun lt => l ⟨j,lt,pj⟩⟩

variable {S : Run → Fin n → Bool} {U : Run → Fin m → Bool}

theorem optimal :
    Possible eval E X S c (K eval E X S c) ∧ Requires eval E X S c (K eval E X S c) :=
  Classical.epsilon_spec (least (raw eval E X S c))

theorem K_le : K eval E X S c ≤ k ↔ Possible eval E X S c k :=
  ⟨fun h => relax eval E (optimal eval E).1 (Nat.le_refl _) h,(optimal eval E).2 k⟩

theorem K_zero : K eval E X S c = 0 ↔ fits eval E X S c := by
  rw [← Nat.le_zero, K_le, no_message]

theorem K_gates (h : c ≤ r) : K eval E X S r ≤ K eval E X S c :=
  (K_le eval E).mpr (relax eval E (optimal eval E).1 h (Nat.le_refl _))

/-- A single decoder still works when the input family shrinks. -/
theorem restrict {F : Run → Prop} (sub : ∀ w, F w → E w)
    (h : X ⟶[eval, E, c, k] Y) : X ⟶[eval, F, c, k] Y := by
  obtain ⟨msg,q,size,feed,read,ok⟩ := h
  exact ⟨msg,q,size,feed,read,fun w hw => ok w (sub w hw)⟩

/-- With free constants, fitting just one run costs nothing. -/
theorem singleton (w : Run) (X : Run → I → Bool) (S : Run → Bits n) :
    K eval (· = w) (withConstants X) S c = 0 := by
  apply (K_zero eval _).mpr
  let q : CircuitDescription Op := { size := 2, gate := fun _ => .input, outputCount := 0, output := Fin.elim0 }
  refine ⟨q,by simp [q,gates,CircuitDescription.computed,List.finRange],
    (fun i => Sum.inl (i.val == 1)),(fun j => if S w j then 1 else 0),?_⟩
  intro u eq
  subst u
  funext j
  simp only [Function.comp_apply]
  rw [q.evaluate_input eval _ _ (by rfl)]
  cases h : S w j <;> rfl

/-- Forget the gate budget while retaining the very same run family. -/
theorem unbounded (ok : X ⟶[eval, E, c, 0] Y) :
    (fun w : {w // E w} => X w.val) ⟶[∞,0] (fun w => Y w.val) := by
  obtain ⟨d,_,feed,read,h⟩ := (no_message eval E).mp ok
  intro u v same
  change X u.val = X v.val at same
  exact (h _ u.property).symm.trans (by rw [same]; exact h _ v.property)

end Verity.Complexity
