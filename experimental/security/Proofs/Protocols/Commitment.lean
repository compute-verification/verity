module

public import security.Definitions.Protocols.Commitment
public import security.Definitions.Composition
public import security.Proofs.Correspondence
public import security.Proofs.Finite

@[expose] public section

set_option autoImplicit false
namespace Verity.Commitment

/-- All checks that open the same statement can use a single private
    declaration. Only the shared data x must agree. A claim may quantify
    its own additional witnesses. At least one check must open d. -/
theorem Binding.shared {D X I : Type} {opens : D → X → Prop} (binding : Binding opens)
    (d : D) (checks : List I) (nonempty : checks ≠ []) (claim : I → X → Prop) :
    (∀ i ∈ checks, ∃ x, opens d x ∧ claim i x) ↔
      ∃ x, opens d x ∧ ∀ i ∈ checks, claim i x := by
  constructor
  · intro each
    obtain ⟨i,hi⟩ := List.exists_mem_of_ne_nil checks nonempty
    obtain ⟨x,hx,_⟩ := each i hi
    refine ⟨x,hx,?_⟩
    intro j hj
    obtain ⟨y,hy,holds⟩ := each j hj
    exact binding d y x hy hx ▸ holds
  · rintro ⟨x,hx,all⟩ i hi
    exact ⟨x,hx,all i hi⟩

/-- To justify a public statement, consider every private declaration
    it can open to. Each check may have established its opening separately. -/
theorem Binding.sufficient_iff {C D X I : Type} {opens : D → X → Prop}
    (binding : Binding opens) (d : D) (checks : List I) (nonempty : checks ≠ [])
    (feasible target : C → Prop) (claim : I → C → X → Prop) :
    Security.SufficientFor feasible target
      (fun c msg => ∀ i ∈ checks, ∃ x, opens msg x ∧ claim i c x) d ↔
    ∀ c x, feasible c → opens d x → (∀ i ∈ checks, claim i c x) → target c := by
  constructor
  · intro h c x fits hx all
    exact h c fits fun i hi => ⟨x,hx,all i hi⟩
  · intro h c fits each
    obtain ⟨x,hx,all⟩ := (binding.shared d checks nonempty (fun i => claim i c)).mp each
    exact h c x fits hx all

/-- One partial assignment for all uses of the same key. A key includes
    the commitment and its interpretation. Only in-scope openings count.
    This function need not be efficient or available to the verifier. -/
theorem Binding.assignment {M X : Type} {opens : M → X → Prop} (binding : Binding opens) :
    ∃ read : M → Option X, ∀ m x, read m = some x ↔ opens m x := by
  classical
  refine ⟨fun m => if h : ∃ x, opens m x then some h.choose else none, ?_⟩
  intro m x
  dsimp only
  split
  · rename_i h
    exact ⟨fun e => Option.some.inj e ▸ h.choose_spec,
      fun ok => congrArg some (binding m _ _ h.choose_spec ok)⟩
  · rename_i h
    exact ⟨by simp, fun ok => (h ⟨x,ok⟩).elim⟩

/-- Count as if the opening had been fixed at the prefix named by key.
    A witness may arrive later. An abort need not have any opening. -/
theorem Binding.count {K X W : Type} {opens : K → X → Prop} (binding : Binding opens)
    (runs : List W) (key : W → K) (event : W → X → Prop) {k : Nat}
    (bound : ∀ read : K → X, hits runs (fun w => event w (read (key w))) ≤ k) :
    hits runs (fun w => ∃ x, opens (key w) x ∧ event w x) ≤ k := by
  obtain ⟨read, spec⟩ := binding.assignment
  by_cases h : Nonempty X
  · let f := fun i => (read i).getD (Classical.choice h)
    refine Nat.le_trans (hits.mono runs ?_) (bound f)
    rintro w ⟨x,hx,yes⟩
    simp only [f, (spec _ _).mpr hx, Option.getD_some]
    exact yes
  · have empty (w : W) : ¬∃ x, opens (key w) x ∧ event w x := fun ex => h ⟨ex.choose⟩
    simp [hits,empty]

/-- One public message d precedes all the coins in runs. Transfer a bound
    for every fixed declaration x to the public experiment. -/
theorem Binding.declaration {D X W : Type} {opens : D → X → Prop}
    (binding : Binding opens) (d : D) (runs : List W) (one exception : W → Prop)
    (check goal : X → W → Prop) {k : Nat}
    (verified : ∀ w ∈ runs, one w → ¬exception w → ∃ x, opens d x ∧ check x w)
    (fixed : ∀ x, hits runs (fun w => check x w ∧ ¬goal x w) ≤ k) :
    hits runs (fun w => one w ∧ ¬∃ x, opens d x ∧ goal x w) ≤ k + hits runs exception := by
  have rare := binding.count runs (fun _ => d) (fun w x => check x w ∧ ¬goal x w)
    (fun read => fixed (read d))
  rw [hits.restrict runs (fun w => one w ∧ _)]
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add rare (Nat.le_refl _))
  rintro w ⟨mem,fail⟩
  by_cases err : exception w
  · exact .inr err
  obtain ⟨x,hx,ok⟩ := verified w mem fail.1 err
  exact .inl ⟨x,hx,ok,fun good => fail.2 ⟨x,hx,good⟩⟩

/-- A checked opening locates the value given production of the same
    receipt. The selected input bits exclude private randomness. Binding
    concerns those bits alone, within the fixed domain and slot. -/
theorem Produced.opening {Op : Nat → Type} {C : CircuitDescription Op}
    {I J O : Type} {S : C.Gate → Prop} {src : I → Option C.Gate} {out : O → C.Gate}
    {commit : (I → Bool) → O → Bool} {τ : C.Trace} {x : I → Bool}
    {receipt : O → Bool} {opens : (O → Bool) → (J → Bool) → Prop} {value : J → Bool}
    (seen : Produced C S src out commit τ x receipt) (pick : J → I)
    (binding : Binding opens) (valid : opens (commit x) (x ∘ pick))
    (checked : opens receipt value) : Materialized τ value (src ∘ pick) := by
  rw [binding receipt _ _ checked (by rw [seen.2.2.2]; exact valid : opens receipt (x ∘ pick))]
  exact seen.2.1.project pick

/-- Account for inputs and receipts together. To add work credits use
    Matches.computed and Matches.work on this one family of functions. -/
theorem correspondence {Op : Nat → Type} {C : CircuitDescription Op}
    {I O W : Type} {S : C.Gate → Prop} {src : I → Option C.Gate} {out : O → C.Gate}
    {commit : (I → Bool) → O → Bool} {τ : W → C.Trace} {x : W → I → Bool}
    {receipt : W → O → Bool} {E : W → Prop} (nonempty : ∃ w, E w)
    (seen : ∀ w, E w → Produced C S src out commit (τ w) (x w) (receipt w)) :
    Matches E τ (fun w => Sum.elim (x w) (commit (x w)))
      (fun g => S g ∨ C.enters S g) (fun _ => True) := by
  obtain ⟨w,hw⟩ := nonempty
  intro i _
  cases i with
  | inl i =>
    obtain ⟨g,h,eq⟩ := match_inputs (seen w hw).1 ⟨w,hw⟩
      (fun u hu => (seen u hu).2.1) i trivial
    exact ⟨g,.inr h,eq⟩
  | inr j =>
    refine ⟨out j,.inl ((seen w hw).2.2.1 j).1,fun u hu => ?_⟩
    exact ((seen u hu).2.2.1 j).2.trans (congrFun (seen u hu).2.2.2 j)
end Verity.Commitment
