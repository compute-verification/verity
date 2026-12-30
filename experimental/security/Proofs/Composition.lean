module

public import security.Definitions.Composition
public import security.Definitions.Goals
public import security.Proofs.Finite

/-! Specialize each protocol to the arguments it actually consumes.
    Only this conjunction refers to all of them at once. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
variable {Run C D I : Type} {runs : List Run} {one : Run → Prop}
  {actual : Run → C} {prohibited : C → Prop} {δ η : Nat}

/-- A shared input has one meaning, regardless of how many children use it. -/
theorem Proves.at_input {S : Type}
    {req : Option S} {R : S → Prop} {one : Prop} {s : S}
    (h : Proves req R one) (read : req = some s) (yes : one) : R s := by
  obtain ⟨_,eq,ok⟩ := h yes
  cases Option.some.inj (eq.symm.trans read)
  exact ok

/-- The exact set condition on the policy. A verifier may implement a
    stricter check. Usefulness needs a supported choice for each workload. -/
theorem sufficient_iff (feasible target : C → Prop)
    (claims : C → D → Prop) (allowed : D → Prop) :
    (∀ c, feasible c → (∃ d, allowed d ∧ claims c d) → target c) ↔
    ∀ d, allowed d → SufficientFor feasible target claims d := by
  constructor
  · rintro h d ok c fits holds
    exact h c fits ⟨d,ok,holds⟩
  · rintro h c fits ⟨d,ok,holds⟩
    exact h d ok c fits holds

/-- Exclusion transfers the same error bound to 𝒞₋ without conditioning
    on a positive verdict or changing the distribution of runs. -/
theorem Sound.excludes {feasible target : C → Prop}
    (bound : Sound one actual (fun c => ¬target c) (fun event => hits runs event ≤ δ))
    (fits : ∀ w, feasible (actual w))
    (exclude : ∀ c, feasible c → target c → ¬prohibited c) :
    Sound one actual prohibited (fun event => hits runs event ≤ δ) := by
  refine Nat.le_trans (hits.mono runs ?_) bound
  exact fun w h => ⟨h.1,fun ok => exclude _ (fits w) ok h.2⟩

/-- All claims hold on the same run except for the sum of their
    exceptions. In an application use claim i w = Rᵢ (actual w) (statement w)
    with the same statement for every i. No independence is needed. -/
theorem joint (runs : List Run) (one : Run → Prop) (checks : List I)
    (claim : I → Run → Prop) (error : I → Nat)
    (miss : ∀ i ∈ checks, hits runs (fun w => one w ∧ ¬claim i w) ≤ error i) :
    hits runs (fun w => one w ∧ ¬∀ i ∈ checks, claim i w) ≤ (checks.map error).sum := by
  apply Nat.le_trans _ (hits.union runs checks (fun i w => one w ∧ ¬claim i w) error miss)
  apply hits.mono
  intro w h
  exact Classical.byContradiction fun all => h.2 fun i mem =>
    Classical.byContradiction fun fail => all ⟨i,mem,h.1,fail⟩

/-- Use covered w = R (actual w) (statement w). A separate argument bounds the overlap
    with 𝒞₋. Both counts use the original experiment, even if the
    actual circuit or the declaration depends on the inputs. -/
theorem sound {covered : Run → Prop}
    (establish : hits runs (fun w => one w ∧ ¬covered w) ≤ δ)
    (overlap : hits runs (fun w =>
      one w ∧ covered w ∧ prohibited (actual w)) ≤ η) :
    Sound one actual prohibited (fun event => hits runs event ≤ δ + η) := by
  refine Nat.le_trans (hits.split runs ?_) (Nat.add_le_add establish overlap)
  intro w h
  by_cases ok : covered w
  · exact .inr ⟨h.1,ok,h.2⟩
  · exact .inl ⟨h.1,ok⟩

/-- If the computation falls outside the target, at least one check
    returned 1 on a false claim about this very computation and message. -/
theorem composition (runs : List Run) (checks : List I)
    (one : I → Run → C → D → Prop) (claim : I → C → D → Prop) (error : I → Nat)
    (allowed : D → Prop) (feasible target : C → Prop) :
    Composition runs checks one claim error allowed feasible target := by
  intro sufficient small
  refine Nat.le_trans (hits.mono runs ?_) (hits.union runs checks _ error small)
  rintro w ⟨c,d,fits,ok,all,outside⟩
  apply Classical.byContradiction
  intro clean
  apply outside
  apply sufficient d ok c fits
  intro i mem
  exact Classical.byContradiction fun no => clean ⟨i,mem,c,d,all i mem,no⟩

end Verity.Security
