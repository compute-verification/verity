import verity.circuits.Evaluation
import security.Definitions.Complexity
import verity.circuits.Query
namespace Verity.Complexity
open CircuitDescription
variable {Op : Nat → Type} {Run I J L O : Type} {c r k a p n m : Nat}
  (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (E : Run → Prop)
  {X : Run → I → Bool} {Y : Run → J → Bool} {Z : Run → L → Bool}

private theorem route (h : X ⟶[eval, E, c] Y) (f : I → L)
    (wiring : ∀ w, E w → Z w ∘ f = X w) : Z ⟶[eval, E, c] Y := by
  obtain ⟨d,b,g,o,h⟩ := h
  refine ⟨d,b,f ∘ g,o,fun w hw => ?_⟩
  change d.evaluate eval ((Z w ∘ f) ∘ g) ∘ o = Y w
  rw [wiring w hw]
  exact h w hw

theorem project (h : X ⟶[eval, E, c, k] Y) (f : L → J) :
    X ⟶[eval, E, c, k] (fun w => Y w ∘ f) := by
  obtain ⟨μ,d,b,g,o,h⟩ := h
  exact ⟨μ,d,b,g,o ∘ f,fun w hw => congrArg (· ∘ f) (h w hw)⟩

theorem relax (h : X ⟶[eval, E, c, k] Y) (hc : c ≤ r) (hk : k ≤ a) :
    X ⟶[eval, E, r, a] Y := by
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
theorem no_message : X ⟶[eval, E, c, 0] Y ↔ X ⟶[eval, E, c] Y := by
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
    X ⟶[eval, E, c, n] Y := by
  let inputs : CircuitDescription Op :=
    ⟨n,fun _ => .input,0,Fin.elim0,.empty⟩
  refine ⟨Y,inputs,?_,Sum.inr,id,?_⟩
  · have empty : inputs.computedGates = [] := by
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

theorem minimum_none {p : Nat → Prop} : minimum p = none ↔ ∀ b, ¬ p b := by
  simp [minimum]

theorem minimum_some {p : Nat → Prop} {b : Nat} :
    minimum p = some b ↔ p b ∧ ∀ j, p j → b ≤ j := by
  constructor
  · intro h
    unfold minimum at h
    split at h
    · rename_i possible
      obtain ⟨_,feasible⟩ := possible
      cases Option.some.inj h
      exact Classical.epsilon_spec (least feasible)
    · contradiction
  · rintro ⟨ok,low⟩
    have best := Classical.epsilon_spec (least ok)
    exact (ite_eq_left (show ∃ j, p j from ⟨b,ok⟩)).trans
      (congrArg some (Nat.le_antisymm (best.2 b ok) (low _ best.1)))

theorem minimum_le {p : Nat → Prop} {b : Nat} (h : p b) :
    ∃ j, minimum p = some j ∧ j ≤ b := by
  cases eq : minimum p with
  | none => exact (minimum_none.mp eq _ h).elim
  | some j => exact ⟨j,rfl,(minimum_some.mp eq).2 _ h⟩

variable {S : Run → Fin n → Bool} {U : Run → Fin m → Bool}

theorem optimal :
    X ⟶[eval, E, c, (K eval E X S c)] S ∧ Requires eval E X S c (K eval E X S c) :=
  Classical.epsilon_spec (least (raw eval E X S c))

theorem K_le : K eval E X S c ≤ k ↔ X ⟶[eval, E, c, k] S :=
  ⟨fun h => relax eval E (optimal eval E).1 (Nat.le_refl _) h,(optimal eval E).2 k⟩

theorem impossible_iff : (X ↛[eval, E, c, k] S) ↔ k < K eval E X S c := by
  rw [← K_le, Nat.not_le]

theorem K_zero : K eval E X S c = 0 ↔ X ⟶[eval, E, c] S := by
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
  refine ⟨q,by simp [q,CircuitDescription.computedGates,CircuitDescription.computed,List.finRange],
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

section
variable (d e : CircuitDescription Op) (pin : e.Gate → Option d.Gate)

/-- Bypass input slots wired to earlier outputs, including repeated uses. -/
private def wire (j : e.Gate) : Fin (d.size + e.size) :=
  if e.computed j then j.natAdd d.size else
    match pin j with
    | some i => i.castAdd e.size
    | none => j.natAdd d.size

private def shift (j : e.Gate) : Verity.Gate Op (d.size+j.val) :=
  match e.gate j with
  | .input => .input
  | .apply op src => .apply op fun t =>
    let u := (src t).castLE (Nat.le_of_lt j.isLt)
    ⟨(wire d e pin u).val,by
      have lt : u.val < j.val := (src t).isLt
      unfold wire
      split
      · exact Nat.add_lt_add_left lt _
      · split
        · rename_i i _
          exact Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)
        · exact Nat.add_lt_add_left lt _⟩

private def splice : CircuitDescription Op where
  size := d.size + e.size
  gate := Fin.addCases (motive := fun i => Verity.Gate Op i.val) d.gate (shift d e pin)
  outputCount := 0
  output := Fin.elim0

private theorem cost :
    ((splice d e pin).computedGates).length ≤ d.computedGates.length + e.computedGates.length := by
  let both := d.computedGates.map (Fin.castAdd e.size) ++ e.computedGates.map (Fin.natAdd d.size)
  have sub : (splice d e pin).computedGates ⊆ both := by
    intro i hi
    have h := (List.mem_filter.mp hi).2
    change Fin (d.size + e.size) at i
    induction i using Fin.addCases with
    | left i =>
      apply List.mem_append_left
      apply List.mem_map_of_mem
      exact List.mem_filter.mpr ⟨List.mem_finRange _, by cases eq : d.gate i <;> simp [computed,splice,eq] at h ⊢⟩
    | right j =>
      apply List.mem_append_right
      apply List.mem_map_of_mem
      refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
      cases eq : e.gate j <;> simp [computed,splice,shift,eq] at h ⊢
  have nd : ((splice d e pin).computedGates).Nodup := (List.nodup_finRange _).filter _
  have h := List.Nodup.length_le_of_subset nd sub
  exact Nat.le_trans h (by change both.length ≤ _; simp [both])

private theorem left_eval (x : d.Trace) (y : e.Trace) :
    (splice d e pin).evaluate eval (Fin.addCases x y) ∘ Fin.castAdd e.size =
      d.evaluate eval x := by
  symm
  apply d.evaluate_eq
  · intro i
    have h := (splice d e pin).evaluate_correct eval (Fin.addCases x y) (i.castAdd e.size)
    cases eq : d.gate i <;> simp [correctAt,splice,eq] at h ⊢
    exact h
  · intro i hi
    have h := (splice d e pin).evaluate_input eval (Fin.addCases x y) (i.castAdd e.size)
    cases eq : d.gate i <;> simp [computed,eq,splice] at hi h ⊢
    exact h.symm

private theorem right_eval (x : d.Trace) (y z : e.Trace)
    (inputs : ∀ j, z j = ((pin j).map (d.evaluate eval x)).getD (y j)) :
    (splice d e pin).evaluate eval (Fin.addCases x y) ∘ wire d e pin =
      e.evaluate eval z := by
  symm
  apply e.evaluate_eq
  · intro j
    have h := (splice d e pin).evaluate_correct eval (Fin.addCases x y) (j.natAdd d.size)
    cases eq : e.gate j <;> simp [correctAt,splice,shift,eq] at h ⊢
    rw [show wire d e pin j = j.natAdd d.size by simp [wire,computed,eq]]
    exact h
  · intro j hj
    erw [inputs, Function.comp_apply, wire, ite_eq_right (by simp [hj])]
    cases hp : pin j with
    | some i => exact (congrFun (left_eval eval d e pin x y) i).symm
    | none =>
      have h := (splice d e pin).evaluate_input eval (Fin.addCases x y) (j.natAdd d.size)
      cases eq : e.gate j <;> simp [computed,eq,splice,shift] at hj h ⊢
      exact h.symm
end

/-- One fixed circuit for both stages. The advice strings occupy disjoint
    slots. Each use of an intermediate bit reads the same first-stage gate. -/
theorem compose {u b : Nat}
    (first : X ⟶[eval, E, c, k] Y) (second : Y ⟶[eval, E, u, b] Z) :
    X ⟶[eval, E, c+u, k+b] Z := by
  obtain ⟨s,d,hd,f,r,h⟩ := first
  obtain ⟨t,e,he,g,o,l⟩ := second
  let pin (j : e.Gate) := Sum.elim (some ∘ r) (fun _ => none) (g j)
  let msg (w : Run) : Bits (k+b) := Fin.addCases (s w) (t w)
  let left := Sum.map (id : I → I) (Fin.castAdd b) ∘ f
  let right (j : e.Gate) : I ⊕ Fin (k+b) :=
    Sum.elim (left ∘ r) (Sum.inr ∘ Fin.natAdd k) (g j)
  refine ⟨msg,splice d e pin,Nat.le_trans (cost d e pin) (Nat.add_le_add hd he),
    Fin.addCases left right,wire d e pin ∘ o,?_⟩
  intro w hw
  let y := joint X msg w ∘ right
  have feeds : joint X msg w ∘ Fin.addCases left right =
      (Fin.addCases (joint X s w ∘ f) y : Fin (d.size+e.size) → Bool) := by
    funext i
    induction i using Fin.addCases with
    | left i =>
      simp only [Function.comp_apply,Fin.addCases_left,left]
      cases eq : f i <;> simp [joint,msg]
    | right j => simp [y]
  erw [feeds]
  have input : ∀ j, (joint Y t w ∘ g) j =
      ((pin j).map (d.evaluate eval (joint X s w ∘ f))).getD (y j) := by
    intro j
    simp only [Function.comp_apply,pin]
    cases eq : g j with
    | inl a => exact (congrFun (h w hw) a).symm
    | inr a => simp [y,right,eq,joint,msg]
  exact (congrArg (· ∘ o) (right_eval eval d e pin _ _ _ input)).trans (l w hw)

theorem compose_direct {u : Nat}
    (first : X ⟶[eval, E, c] Y) (second : Y ⟶[eval, E, u] Z) :
    X ⟶[eval, E, c+u] Z :=
  (no_message eval E).mp (compose eval E
    ((no_message eval E).mpr first) ((no_message eval E).mpr second))

end Verity.Complexity
