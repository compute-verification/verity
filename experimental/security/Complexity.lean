import Circuit

/-! The two budgets are additional input bits and computed gates.
    Possible takes the gate budget first. K is the minimum bit
    budget on that slice. One circuit serves the whole family E. -/
set_option autoImplicit false
namespace Verity
open CircuitDescription

def PoUW.gates {Op : Nat → Type} (C : CircuitDescription Op) :=
  (List.finRange C.size).filter C.computed

open PoUW
section
variable {Op : Nat → Type} {Run Index Output : Type}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)

/-- Conditional circuit complexity on a set of runs. The circuit, its input
    wires and the choice of outputs are fixed throughout the set. Each
    input wire carries a named bit available under the comparison model. -/
def fits (E : Run → Prop) (available : Run → Index → Bool) (y : Run → Output → Bool)
    (budget : Nat) : Prop :=
  ∃ q : CircuitDescription Op, (gates q).length ≤ budget ∧
    ∃ (feed : q.Gate → Index) (read : Output → q.Gate),
      ∀ w, E w → evaluate q eval (available w ∘ feed) ∘ read = y w

end

namespace Complexity
def joint {W I J : Type} (x : W → I → Bool) (r : W → J → Bool) (w : W) :=
  Sum.elim (x w) (r w)

variable {Op : Nat → Type} {Run I J L O : Type} {c r k a p n m : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  {X : Run → I → Bool} {Y : Run → J → Bool} {Z : Run → L → Bool}

/-- Extra bits can be arbitrary functions of the run. Only the decoder
    gets a gate budget here. The block theorem charges actual imports. -/
def Possible (X : Run → I → Bool) (Y : Run → J → Bool) (work bits : Nat) : Prop :=
  ∃ message : Run → Fin bits → Bool, fits eval E (joint X message) Y work

def Requires (X : Run → I → Bool) (Y : Run → J → Bool) (work price : Nat) : Prop :=
  ∀ bits, Possible eval E X Y work bits → price ≤ bits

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
    ⟨n,fun _ => .input,0,Fin.elim0,fun _ => none⟩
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

/-- Exact price in bits. Use Possible for tuples with arbitrary index types. -/
noncomputable def K (X : Run → I → Bool) (Y : Run → Fin n → Bool) (c : Nat) : Nat :=
  Classical.choose (least (raw eval E X Y c))

variable {S : Run → Fin n → Bool} {U : Run → Fin m → Bool}

theorem optimal :
    Possible eval E X S c (K eval E X S c) ∧ Requires eval E X S c (K eval E X S c) :=
  Classical.choose_spec (least (raw eval E X S c))

theorem K_le : K eval E X S c ≤ k ↔ Possible eval E X S c k :=
  ⟨fun h => relax eval E (optimal eval E).1 (Nat.le_refl _) h,(optimal eval E).2 k⟩

theorem K_zero : K eval E X S c = 0 ↔ fits eval E X S c := by
  rw [← Nat.le_zero, K_le, no_message]

theorem K_gates (h : c ≤ r) : K eval E X S r ≤ K eval E X S c :=
  (K_le eval E).mpr (relax eval E (optimal eval E).1 h (Nat.le_refl _))

end Complexity
end Verity
