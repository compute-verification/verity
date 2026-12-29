import evidence.Constructions.Flows.Carry

/-! How many steps an evaluation runs, read off the graph alone: at most
    `workOf` whatever the inputs, also when it is refused, and exactly that
    when it is accepted and both arms of each conditional have one length. -/
set_option autoImplicit false
namespace Verity.Local

private def charge {Op : Nat → Type _} {W : Nat → Type → Type} {A B} :
    Instruction Op W A B → Nat
  | .action _ => 1
  | .compute _ => 0

/-- The steps of a graph, a conditional counted by its longer arm. -/
def workOf {Op : Nat → Type _} {W : Nat → Type → Type} {I O : Type} : Dataflow (Instruction Op W) I O → Nat
  | .ret _ => 0
  | .letOp op _ rest => charge op + workOf rest
  | .cond _ t e rest => max (workOf t) (workOf e) + workOf rest
  | .loop (n := n) body _ rest => ((List.finRange n).map fun i => workOf (body i)).sum + workOf rest

/-- Both arms of every conditional have the same number of steps. -/
def Even {Op : Nat → Type _} {W : Nat → Type → Type} {I O : Type} : Dataflow (Instruction Op W) I O → Prop
  | .ret _ => True
  | .letOp _ _ rest => Even rest
  | .cond _ t e rest => (workOf t = workOf e ∧ Even t ∧ Even e) ∧ Even rest
  | .loop body _ rest => (∀ i, Even (body i)) ∧ Even rest

section Laws
variable {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type}

theorem work_rewire (p : Dataflow (Instruction Op W) I O) (f : I → J) : workOf (p.rewire f) = workOf p := by
  induction p generalizing J <;> simp_all [Dataflow.rewire,workOf]

theorem work_comp (p : Dataflow (Instruction Op W) I J) (q : Dataflow (Instruction Op W) J O) : workOf (q.comp p) = workOf p + workOf q := by
  induction p <;> simp_all [Dataflow.comp,workOf,work_rewire,Nat.add_assoc]

theorem work_comp_withInput (p : Dataflow (Instruction Op W) I J) (q : Dataflow (Instruction Op W) (I ⊕ J) O) : workOf (q.comp p.withInput) = workOf p + workOf q := by
  rw [Dataflow.comp_withInput]
  induction p generalizing O <;> simp_all [Dataflow.Internal.splice,workOf,work_rewire,Nat.add_assoc]

variable {K S X Y R : Type} {ty : K → Type} [DecidableEq I]

omit [DecidableEq I] in
theorem work_ret (refs : O → I) : workOf (Dataflow.ret refs : Flow ty I O) = 0 := rfl

theorem work_bind {n : Nat} (w : I) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) :
    workOf (Flow.bind w s args rest) = 1 + workOf rest := by
  simp [Flow.bind,workOf,charge,work_rewire]

omit [DecidableEq I] in
theorem work_sub (p : Flow ty J R) (reads : J → I) (out : I → Option R) (rest : Flow ty I O) :
    workOf (Flow.sub p reads out rest) = workOf p + workOf rest := by
  simp [Flow.sub,work_comp_withInput,work_rewire]

theorem work_choose (w test : I) (yes no : Flow ty I Unit) (rest : Flow ty I O) :
    workOf (Flow.choose w test yes no rest) = max (workOf yes) (workOf no) + workOf rest := by
  simp [Flow.choose,workOf,work_comp,work_rewire]

theorem work_rounds {n : Nat} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) :
    workOf (Flow.rounds body reads carry back rest) =
      ((List.finRange n).map fun i => workOf (body i)).sum + workOf rest := by
  simp [Flow.rounds,Flow.loop,workOf,work_comp,work_rewire]

/-- A loop whose bodies all have the same work. -/
theorem work_same {n : Nat} (f : Fin n → Nat) (k : Nat) (same : ∀ i, f i = k) : ((List.finRange n).map f).sum = n*k := by
  simp [show f = fun _ => k from funext same,List.map_const']

omit [DecidableEq I] in
theorem even_rewire {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type} (p : Dataflow (Instruction Op W) I O) (f : I → J) :
    Even (p.rewire f) ↔ Even p := by
  induction p generalizing J <;> simp_all [Dataflow.rewire,Even,work_rewire]

theorem even_comp {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type} (p : Dataflow (Instruction Op W) I J)
    (q : Dataflow (Instruction Op W) J O) : Even (q.comp p) ↔ Even p ∧ Even q := by
  induction p <;> simp_all [Dataflow.comp,Even,even_rewire,and_assoc]

theorem even_comp_withInput {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type} (p : Dataflow (Instruction Op W) I J)
    (q : Dataflow (Instruction Op W) (I ⊕ J) O) : Even (q.comp p.withInput) ↔ Even p ∧ Even q := by
  rw [Dataflow.comp_withInput]
  induction p generalizing O <;> simp_all [Dataflow.Internal.splice,Even,even_rewire,and_assoc]

omit [DecidableEq I] in
theorem even_ret (refs : O → I) : Even (Dataflow.ret refs : Flow ty I O) ↔ True := Iff.rfl

theorem even_bind {n : Nat} (w : I) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) :
    Even (Flow.bind w s args rest) ↔ Even rest := by
  simp [Flow.bind,Even,even_rewire]

omit [DecidableEq I] in
theorem even_sub (p : Flow ty J R) (reads : J → I) (out : I → Option R) (rest : Flow ty I O) :
    Even (Flow.sub p reads out rest) ↔ Even p ∧ Even rest := by
  simp [Flow.sub,even_comp_withInput,even_rewire]

theorem even_choose (w test : I) (yes no : Flow ty I Unit) (rest : Flow ty I O) :
    Even (Flow.choose w test yes no rest) ↔ (workOf yes = workOf no ∧ Even yes ∧ Even no) ∧ Even rest := by
  simp [Flow.choose,Even,even_comp,even_rewire,work_comp,workOf]

theorem even_loop {n : Nat} (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y)) (args : Dataflow.Batch S n X → I)
    (out : I → Option (Dataflow.Batch S n Y)) (rest : Flow ty I O) :
    Even (Flow.loop body args out rest) ↔ (∀ i, Even (body i)) ∧ Even rest := by
  simp [Flow.loop,Even,even_rewire]

theorem even_rounds {n : Nat} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) :
    Even (Flow.rounds body reads carry back rest) ↔ (∀ i, Even (body i)) ∧ Even rest := by
  simp [Flow.rounds,even_loop,even_comp,even_rewire,even_ret]

theorem work_loop {n : Nat} (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y)) (args : Dataflow.Batch S n X → I)
    (out : I → Option (Dataflow.Batch S n Y)) (rest : Flow ty I O) :
    workOf (Flow.loop body args out rest) = ((List.finRange n).map fun i => workOf (body i)).sum + workOf rest := by
  simp [Flow.loop,workOf,work_rewire]
theorem work_item (p : Flow ty X Y) : workOf (Flow.item p) = workOf p := by
  simp [Flow.item,work_comp,work_rewire,workOf]

theorem even_item (p : Flow ty X Y) : Even (Flow.item p) ↔ Even p := by
  simp [Flow.item,even_comp,even_rewire,even_ret]

end Laws

section Runs
variable {K : Type} {ty : K → Type}

/-- Refusals and a count that a refusal keeps. -/
abbrev Tally := ExceptT String (StateM Nat)

/-- `Flow.eval` with one tick a step run. -/
def Flow.tally {I O : Type} (truth : Val ty → Option Bool) (p : Flow ty I O) (x : I → Val ty) : Tally (O → Val ty) :=
  p.foldActions (m := Tally) (fun s a => fun n => (s.run a,n+1)) (fun h => h.elim)
    (fun _ b yes no => match truth b with
      | some true => yes ()
      | some false => no ()
      | none => throw "wire kind") x

/-- x is y, run in w steps at most, and in w exactly if it is accepted and `even`. -/
def Costs {α : Type} (x : Tally α) (y : Except String α) (w : Nat) (even : Prop) : Prop :=
  ∀ n, (x n).1 = y ∧ (x n).2 ≤ n + w ∧ (even → ∀ a, y = .ok a → (x n).2 = n + w)

theorem Costs.bind {α β : Type} {x : Tally α} {y : Except String α} {f : α → Tally β} {g : α → Except String β}
    {w w' : Nat} {e e' : Prop} (h : Costs x y w e) (k : ∀ a, Costs (f a) (g a) w' e') :
    Costs (x >>= f) (y >>= g) (w+w') (e ∧ e') := by
  intro n
  obtain ⟨h₁,h₂,h₃⟩ := h n
  have run : (x >>= f) n = match x n with
    | (.ok a,k) => f a k
    | (.error e,k) => (.error e,k) := by
    simp only [Bind.bind,ExceptT.bind,ExceptT.mk,StateT.bind]
    rcases x n with ⟨r,k⟩
    cases r <;> rfl
  rw [run]
  generalize x n = r at h₁ h₂ h₃
  obtain ⟨r,m⟩ := r
  dsimp only at h₁ h₂ h₃
  subst h₁
  cases r with
  | error e => exact ⟨rfl,by dsimp only; omega,fun _ _ h => nomatch h⟩
  | ok a =>
    obtain ⟨k₁,k₂,k₃⟩ := k a m
    refine ⟨k₁,by dsimp only; omega,fun even b h => ?_⟩
    have := h₃ even.1 a rfl
    have := k₃ even.2 b h
    dsimp only
    omega

theorem Costs.pure {α : Type} (a : α) : Costs (pure a) (.ok a) 0 True :=
  fun _ => ⟨rfl,Nat.le_refl _,fun _ _ _ => rfl⟩

theorem Costs.loosen {α : Type} {x : Tally α} {y : Except String α} {w w' : Nat} {e e' : Prop} (h : Costs x y w e)
    (le : w ≤ w') (exact_ : e' → e ∧ w = w') : Costs x y w' e' := by
  intro n
  obtain ⟨h₁,h₂,h₃⟩ := h n
  refine ⟨h₁,by omega,fun even a ok => ?_⟩
  have := h₃ (exact_ even).1 a ok
  have := (exact_ even).2
  omega

theorem iterate_costs {S X Y V : Type} {n : Nat} (f : Fin n → (S ⊕ X → V) → Tally (S ⊕ Y → V))
    (g : Fin n → (S ⊕ X → V) → Except String (S ⊕ Y → V)) (w : Fin n → Nat) (e : Fin n → Prop)
    (each : ∀ i x, Costs (f i x) (g i x) (w i) (e i)) (x : Dataflow.Batch S n X → V) :
    Costs (Dataflow.iterateM f x) (Dataflow.iterateM g x) ((List.finRange n).map w).sum (∀ i, e i) := by
  induction n with
  | zero => exact (Costs.pure _).loosen (by simp) fun _ => ⟨trivial,by simp⟩
  | succ n ih =>
    simp only [Dataflow.iterateM]
    refine ((each 0 _).bind fun first => (ih _ _ _ _ (fun i x => each i.succ x) _).bind fun tail => Costs.pure _).loosen ?_ ?_
    · simp [List.finRange_succ,Function.comp_def]
    · intro even
      exact ⟨⟨even 0,fun i => even i.succ,trivial⟩,by simp [List.finRange_succ,Function.comp_def]⟩

/-- An evaluation runs `workOf` steps at most, refused or not, and exactly
    that many when it is accepted and its conditionals are even. -/
theorem tally_costs {I O : Type} (truth : Val ty → Option Bool) (p : Flow ty I O) (x : I → Val ty) :
    Costs (Flow.tally truth p x) (Flow.eval truth p x) (workOf p) (Even p) := by
  unfold Flow.tally Flow.eval
  induction p with
  | ret refs => exact Costs.pure _
  | letOp op args rest ih =>
    cases op with
    | compute h => exact h.elim
    | action s =>
      simp only [Dataflow.foldActions_action,workOf,charge,Even]
      have one : Costs (fun n => (s.run (x ∘ args),n+1) : Tally _) (s.run (x ∘ args)) 1 True :=
        fun _ => ⟨rfl,Nat.le_refl _,fun _ _ _ => rfl⟩
      exact (one.bind fun _ => ih _).loosen (Nat.le_refl _) fun h => ⟨⟨trivial,h⟩,rfl⟩
  | cond b t e rest iht ihe ih =>
    simp only [Dataflow.foldActions_cond,workOf,Even]
    refine Costs.bind (?_ : Costs _ _ _ (workOf t = workOf e ∧ Even t ∧ Even e)) fun _ => ih _
    rcases truth (x b) with _ | _ | _
    · exact fun _ => ⟨rfl,Nat.le_add_right _ _,fun _ _ h => nomatch h⟩
    · exact (ihe _).loosen (Nat.le_max_right _ _) fun h => ⟨h.2.2,by omega⟩
    · exact (iht _).loosen (Nat.le_max_left _ _) fun h => ⟨h.2.1,by omega⟩
  | loop body args rest ihb ih =>
    simp only [Dataflow.foldActions_loop,workOf,Even]
    exact (iterate_costs _ _ _ _ (fun i x => ihb i x) _).bind fun _ => ih _
end Runs
end Verity.Local
