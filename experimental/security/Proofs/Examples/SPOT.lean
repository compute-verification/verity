import security.Definitions.Protocols.SPOT
import security.Proofs.Examples.Boolean

namespace Verity.Example.SPOT
open Binary Security

-- x ↦ x XOR x ↦ 0. Only the last bit is a circuit output.
private abbrev d : CircuitDescription Op where
  size := 3
  gate
    | ⟨0,_⟩ => .input
    | ⟨1,_⟩ => .apply .add (fun _ => 0)
    | ⟨2,_⟩ => .apply .add (fun _ => 1)
  outputCount := 1
  output _ := 2

private def block (lastOnly : Bool) (g : Fin 3) := lastOnly = false ∨ g = 2
private def io (g : Fin 3) := some (g == 1)

/-- The two overlapping blocks pass separately. The middle bit is internal
    to the whole circuit, but is a claimed input of the last operation. -/
theorem overlap :
    (∀ b, LocallyCorrect d eval io (block b)) ∧
    ¬Sampled id (fun b t => ∀ g, d.boundary (block b) g → io g = some (t g))
      (fun b t => ∀ g, block b g → d.correctAt eval t g) := by
  constructor
  · rintro (_|_)
    · refine ⟨fun _ => false,?_,?_⟩
      · intro g edge
        by_cases h : g = (1 : Fin 3)
        · subst g
          rcases edge with (⟨_,h⟩ | ⟨h,_⟩) | ⟨_,⟨i,h⟩ | ⟨k,h,_⟩⟩
          · exact absurd h (by decide)
          · exact absurd (.inl rfl) h
          · exact absurd h (by change (2 : Fin 3) ≠ 1; decide)
          · exact absurd (.inl rfl) h
        · change some ((_ : Fin 3) == 1) = some false
          exact congrArg some (beq_eq_false_iff_ne.mpr h)
      · intro g _
        match g with
        | ⟨0,_⟩ => trivial
        | ⟨1,_⟩ | ⟨2,_⟩ => rfl
    · refine ⟨fun g => g == (1 : Fin 3), fun _ _ => rfl, ?_⟩
      rintro g (h|rfl)
      · contradiction
      · rfl
  · rintro ⟨t,h⟩
    have a := (h false).2 (1 : Fin 3) (.inl rfl)
    have b := (h true).1 (1 : Fin 3)
      (.inl (.inr ⟨by unfold block; decide, (2 : Fin 3), .inr rfl, by change (1 : Fin 3) ∈ [1,1]; decide⟩))
    change t (1 : Fin 3) = (t (0 : Fin 3) ^^ t (0 : Fin 3)) at a
    change some true = some (t (1 : Fin 3)) at b
    cases e : t (0 : Fin 3) <;> simp [e] at a <;> simp [a] at b

end Verity.Example.SPOT
