import security.Definitions.Protocols.Sampled

/-! What SPOT over a base argument preserves. -/
set_option autoImplicit false
namespace Verity.Security.Sampled
variable {X W C₁ S₁ C₂ S₂ J Statement Witness P V Coins T Tape Tape₁ Tape₂ : Type}

private theorem mem_zip_map {A B : Type} (f : A → B) (l : List A) (p : A × B) :
    p ∈ l.zip (l.map f) ↔ ∃ a ∈ l, p = (a, f a) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons, ih]
    constructor
    · rintro (rfl | ⟨c, hc, rfl⟩)
      · exact ⟨a, .inl rfl, rfl⟩
      · exact ⟨c, .inr hc, rfl⟩
    · rintro ⟨c, rfl | hc, rfl⟩
      · exact .inl rfl
      · exact .inr ⟨c, hc, rfl⟩

/-- SPOT accepts a run exactly when the base verifier accepts each
    selected statement from the base prover fixed for it. -/
theorem accepts_run (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : P → V → Statement → T)
    (ok : Statement → T → Prop) (p : Prover C₁ S₁ C₂ S₂ J P) (v : S₁ × S₂ × V) (x : X) :
    accepts d ok x (run d base p v x) ↔ ∀ j ∈ d.selected x v.1 v.2.1,
      ok (d.statement x p.first v.1 (p.second v.1) v.2.1 j)
        (base (p.base v.1 v.2.1 j) v.2.2 (d.statement x p.first v.1 (p.second v.1) v.2.1 j)) := by
  simp only [accepts, run, List.length_map, true_and, mem_zip_map]
  exact ⟨fun h j hj => h _ ⟨j, hj, rfl⟩, fun h _ ⟨j, hj, eq⟩ => eq ▸ h j hj⟩

end Verity.Security.Sampled
