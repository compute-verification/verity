import security.Definitions.Composition
import security.Definitions.Goals
import security.Proofs.Finite

/-! Specialize each protocol to the arguments it actually consumes.
    Only this conjunction refers to all of them at once. -/
set_option autoImplicit false
namespace Verity.Security
variable {Run C D I : Type} {runs : List Run} {one : Run → Prop}
  {actual : Run → C} {prohibited : C → Prop} {δ η : Nat}

/-- The exact set condition on the policy. A verifier may implement a
    stricter check. Usefulness needs a supported choice for each workload. -/
theorem sufficient_iff {E : Type} (feasible target : C → Prop)
    (publish : E → D) (claims : C → E → Prop) (allowed : D → Prop) :
    (∀ c, feasible c → enforced (fun x e => allowed (publish e) ∧ claims x e) c → target c) ↔
    ∀ d, allowed d → SufficientFor feasible target publish claims d := by
  constructor
  · rintro h d ok c e fits rfl holds
    exact h c fits ⟨e,ok,holds⟩
  · rintro h c fits ⟨e,ok,holds⟩
    exact h _ ok c e fits rfl holds

/-- All claims hold on the same run except for the sum of their
    exceptions. In an application use claim i w = Rᵢ (actual w) (evidence w)
    with the same evidence for every i. No independence is needed. -/
theorem joint (runs : List Run) (one : Run → Prop) (checks : List I)
    (claim : I → Run → Prop) (error : I → Nat)
    (miss : ∀ i ∈ checks, hits runs (fun w => one w ∧ ¬claim i w) ≤ error i) :
    hits runs (fun w => one w ∧ ¬∀ i ∈ checks, claim i w) ≤ (checks.map error).sum := by
  apply Nat.le_trans _ (hits.union runs checks (fun i w => one w ∧ ¬claim i w) error miss)
  apply hits.mono
  intro w h
  exact Classical.byContradiction fun all => h.2 fun i mem =>
    Classical.byContradiction fun fail => all ⟨i,mem,h.1,fail⟩

/-- Use covered w = R (actual w) (evidence w). A separate argument bounds the overlap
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

/-- Rule out the prohibited set on 𝓗 ∩ 𝓔. Apply joint to account for
    each error separately, then supply a single conjunction R here.
    Both the unrolling and the explanation may vary across runs. -/
theorem compose (runs : List Run) (one : Run → Prop) (actual : Run → C)
    (explain : Run → D) (R : C → D → Prop) (hardware prohibited : C → Prop)
    (feasible : ∀ w, hardware (actual w))
    (miss : hits runs (fun w => one w ∧ ¬R (actual w) (explain w)) ≤ δ)
    (exclude : ∀ c, hardware c → enforced R c → ¬prohibited c) :
    Sound one actual prohibited (fun event => hits runs event ≤ δ) := by
  apply Nat.le_trans _ miss
  apply hits.mono
  exact fun w h => ⟨h.1,fun all => exclude _ (feasible w) ⟨explain w,all⟩ h.2⟩

theorem composition (runs : List Run) (one : Run → Prop) (actual : Run → C)
    (explain : Run → D) (checks : List I) (claim : I → C → D → Prop)
    (error : I → Nat) (hardware prohibited : C → Prop) :
    Composition runs one actual explain checks claim error hardware prohibited := by
  intro feasible miss exclude
  exact compose runs one actual explain (fun c e => ∀ i ∈ checks, claim i c e)
    hardware prohibited feasible (joint runs one checks (fun i w =>
      claim i (actual w) (explain w)) error miss) exclude

end Verity.Security
