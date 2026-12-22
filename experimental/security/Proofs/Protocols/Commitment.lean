import security.Definitions.Protocols.Commitment
import security.Proofs.Correspondence

set_option autoImplicit false
namespace Verity.Commitment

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
