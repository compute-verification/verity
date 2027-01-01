module

/-! Determination and factorization through the image of a function. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
variable {Ω H X Y : Type}

/-- On the given domain, equal values of f imply equal values of g. -/
def Determines (f : Ω → H) (g : Ω → X) : Prop :=
  ∀ ⦃u v⦄, f u = f v → g u = g v

theorem Determines.refl (f : Ω → H) : Determines f f := fun _ _ h => h

variable {past : Ω → H} {x : Ω → X} {y : Ω → Y}

theorem Determines.trans (a : Determines past x) (b : Determines x y) : Determines past y :=
  fun _ _ same => b (a same)

/-- Exact information sufficiency for deterministic decisions. This says
    nothing about cost, statistical approximation or the probability of
    the prefixes. The reverse direction uses an unrestricted equality test. -/
theorem Determines.iff_decisions {V : Type} (summary : Ω → H) (view : Ω → V) :
    Determines summary view ↔
      ∀ decideBit : Ω → Bool, Determines view decideBit → Determines summary decideBit := by
  constructor
  · exact fun h _ hd => h.trans hd
  · classical
    intro h u v eq
    let d := fun w => decide (view w = view u)
    have hd : Determines view d := by
      intro i j same
      simp only [d, same]
    have e : d u = d v := h d hd eq
    simpa [d, eq_comm] using e

theorem Determines.map (a : Determines past x) (f : X → Y) : Determines past (fun w => f (x w)) :=
  fun _ _ same => congrArg f (a same)

/-- On the image the factor exists uniquely, even for empty types. -/
theorem determines_iff_factor (f : Ω → H) (g : Ω → X) :
    Determines f g ↔
      ∃ h : {a // ∃ w, f w = a} → X,
        (∀ w, g w = h ⟨f w, w, rfl⟩) ∧
        ∀ k, (∀ w, g w = k ⟨f w, w, rfl⟩) → k = h := by
  constructor
  · intro fixed
    let h := fun a : {a // ∃ w, f w = a} => g a.property.choose
    have eq (w) : g w = h ⟨f w, w, rfl⟩ :=
      fixed (show ∃ t, f t = f w from ⟨w,rfl⟩).choose_spec.symm
    refine ⟨h,eq,?_⟩
    intro k hk
    funext a
    rcases a with ⟨_,w,rfl⟩
    exact (hk w).symm.trans (eq w)
  · rintro ⟨h,eq,_⟩ u v same
    exact (eq u).trans ((congrArg h (Subtype.ext same)).trans (eq v).symm)

/-- Extending the factor outside the image requires a default value. -/
theorem Determines.factor [Nonempty X] (a : Determines past x) :
    ∃ f : H → X, ∀ w, x w = f (past w) := by
  classical
  obtain ⟨h,eq,_⟩ := (determines_iff_factor _ _).mp a
  refine ⟨fun b => if e : ∃ w, past w = b then h ⟨b,e⟩ else Classical.choice ‹Nonempty X›, ?_⟩
  intro w
  have e : ∃ t, past t = past w := ⟨w,rfl⟩
  simp only [dite_eq_left e]
  exact eq w

end Verity
