import security.Proofs.Protocols.Commitment

/-! From a located source to a computed one, and from an opening to the
    bits an actual block read. Each needs a premise the verdict cannot give. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type}

/-- Split the input gates of C into two sides, for example those delivered
    before a challenge and those delivered from it on. A selected bit that
    changes while either side is held fixed is no copy of an input. -/
theorem Matches.computed_of_sides {C : CircuitDescription Op} {W I : Type} {E : W → Prop}
    {τ : W → C.Trace} {v : W → I → Bool} {selected : I → Prop}
    (h : Matches E τ v (fun _ => True) selected) (early : C.Gate → Prop)
    (later : ∀ i, selected i → ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧
      ∀ g, C.computed g = false → early g → τ a g = τ b g)
    (earlier : ∀ i, selected i → ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧
      ∀ g, C.computed g = false → ¬early g → τ a g = τ b g) :
    Matches E τ v (fun g => C.computed g = true) selected := by
  apply h.computed
  intro i hi g input
  have pick : ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧ τ a g = τ b g := by
    by_cases side : early g
    · obtain ⟨a,b,ha,hb,ne,same⟩ := later i hi
      exact ⟨a,b,ha,hb,ne,same g input side⟩
    · obtain ⟨a,b,ha,hb,ne,same⟩ := earlier i hi
      exact ⟨a,b,ha,hb,ne,same g input side⟩
  obtain ⟨a,b,ha,hb,ne,same⟩ := pick
  by_cases eq : τ a g = v a i
  · exact ⟨b,hb,fun at_b => ne (eq.symm.trans (same.trans at_b))⟩
  · exact ⟨a,ha,eq⟩

/-- The verifier's opening names the bits that entered the actual block.
    Binding compares two openings. That the produced input is itself an
    opening is a property of the commitment function. -/
theorem Commitment.Produced.opened {I O : Type} {C : CircuitDescription Op}
    {S : C.Gate → Prop} {src : I → Option C.Gate} {out : O → C.Gate}
    {commit : (I → Bool) → O → Bool} {τ : C.Trace} {x u : I → Bool} {receipt : O → Bool}
    {opens : (O → Bool) → (I → Bool) → Prop} (binding : Binding opens)
    (correct : ∀ x, opens (commit x) x)
    (made : Produced C S src out commit τ x receipt) (seen : opens receipt u) :
    Produced C S src out commit τ u receipt := by
  have eq : x = u := binding receipt x u (made.2.2.2 ▸ correct x) seen
  exact eq ▸ made

end Verity
