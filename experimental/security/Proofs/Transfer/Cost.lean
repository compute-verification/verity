module

public import security.Definitions.Cost
public import security.Proofs.Transfer.Marginal

/-! Compare gate minima on the same family of inputs. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Program
variable {W I Y Z : Type} {X : W → I → Bool} {f : W → Y → Bool} {g : W → Z → Bool}
  {E : W → Prop} {F G J D B : Nat}

theorem Size.minimum (run : Size X f F E) : ∃ n, MinSize X f n E := by
  induction F using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : ∃ m, m < n ∧ Size X f m E
    · obtain ⟨m,lt,hm⟩ := h
      exact ih m lt hm
    exact ⟨n,run,fun a ok => Nat.le_of_not_lt fun lt => h ⟨a,lt,ok⟩⟩

theorem MinSize.unique (a : MinSize X f F E) (b : MinSize X f G E) : F = G :=
  Nat.le_antisymm (a.least _ b.fits) (b.least _ a.fits)

theorem MinSize.joint_bounds (hf : MinSize X f F E) (hg : MinSize X g G E)
    (hj : MinSize X (Complexity.joint f g) J E) :
    F ≤ J ∧ G ≤ J ∧ J ≤ F + G := by
  obtain ⟨C,l,a,p,ok⟩ := hj.fits
  exact ⟨hf.least _ ⟨C,l,a,p ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)⟩,
    hg.least _ ⟨C,l,a,p ∘ Sum.inr,fun w hw => congrArg (· ∘ Sum.inr) (ok w hw)⟩,
    hj.least _ (Complexity.together BitOp.eval E hf.fits hg.fits)⟩

/-- Supplying f as input can cost more than exploiting its intermediates. -/
theorem LimitedReuse.marginal_bounds [Nonempty I] {Δ A : Nat}
    (reuse : LimitedReuse X f Δ) (hf : MinSize X f F E)
    (hj : MinSize X (Complexity.joint f g) J E)
    (given : MinSize (Complexity.joint X f) g A E) :
    marginal F J ≤ A ∧ A ≤ marginal F J + Δ := by
  have := hj.least _ (follow hf.fits given.fits)
  obtain ⟨a,b,le,first,last⟩ := reuse hj.fits
  have := hf.least _ first
  have := given.least _ last
  unfold marginal
  omega

theorem decomposition (le : F ≤ J) (budget : 0 < B) (ref : 0 < D) (pos : 0 < G) :
    (J : Rat) = declaredFraction D B * B * relativeCost F D +
      (1 - shareability F G J) * G := by
  have cancel (a n : Nat) (h : 0 < n) : (a : Rat) / n * n = a :=
    Rat.div_mul_cancel (by have := Rat.natCast_pos.mpr h; grind)
  unfold declaredFraction relativeCost shareability marginal
  rw [cancel D B budget, Rat.mul_comm (D : Rat), cancel F D ref]
  have eq : (F : Rat) + ((J-F : Nat) : Rat) = J := by
    rw [← Rat.natCast_add, Nat.add_sub_of_le le]
  have := cancel (J-F) G pos
  grind

/-- If the joint computation fits, the target's unshared work
fits in the remaining budget. Cross multiplication includes αβ = 1. -/
theorem MinSize.budget (hf : MinSize X f F E) (hg : MinSize X g G E)
    (hj : MinSize X (Complexity.joint f g) J E) (fits : Size X (Complexity.joint f g) B E)
    (budget : 0 < B) (ref : 0 < D) (pos : 0 < G) :
    (1 - shareability F G J) * G ≤ (1 - declaredFraction D B * relativeCost F D) * B := by
  have eq := decomposition (hf.joint_bounds hg hj).1 budget ref pos
  have le := Rat.natCast_le_natCast.mpr (hj.least _ fits)
  grind

theorem MinSize.ratios (hf : MinSize X f F E) (hg : MinSize X g G E)
    (hj : MinSize X (Complexity.joint f g) J E) (pos : 0 < G) :
    0 ≤ shareability F G J ∧ shareability F G J ≤ 1 ∧ 1 ≤ multiplier G J := by
  obtain ⟨_,le,hi⟩ := hf.joint_bounds hg hj
  have p := Rat.natCast_pos.mpr pos
  have a := Rat.natCast_le_natCast.mpr le
  have b := Rat.natCast_le_natCast.mpr (show marginal F J ≤ G by unfold marginal; omega)
  have c := Rat.natCast_le_natCast.mpr (Nat.zero_le (marginal F J))
  have d := Rat.lt_div_iff (a:=(1:Rat)) (b:=(marginal F J : Rat)) p
  have e := Rat.div_lt_iff (c:=(0:Rat)) (a:=(marginal F J : Rat)) p
  have h := Rat.div_lt_iff (c:=(1:Rat)) (a:=(J:Rat)) p
  unfold shareability multiplier
  grind

/-- Convert integer certificates to strict ratio bounds. D can be a
conservative upper bound on the reference size. -/
theorem ratio_bounds {L T U : Nat} {β γ ρ : Rat}
    (ref : 0 < D) (pos : 0 < G) (low : L ≤ F) (high : F ≤ D)
    (target : G ≤ U) (joint : T ≤ J)
    (y : γ ≤ 1) (r : 0 ≤ ρ)
    (b₀ : β * D < L) (y₀ : (1-γ) * U < (T : Rat) - D) (r₀ : ρ * U < T) :
    β < relativeCost F D ∧ shareability F G J < γ ∧ ρ < multiplier G J := by
  have h := Rat.natCast_pos.mpr pos
  have a := Rat.natCast_le_natCast.mpr low
  have b := Rat.natCast_le_natCast.mpr target
  have c := Rat.natCast_le_natCast.mpr joint
  have d := Rat.natCast_le_natCast.mpr (show T ≤ D + marginal F J by unfold marginal; omega)
  rw [Rat.natCast_add] at d
  refine ⟨(Rat.lt_div_iff (Rat.natCast_pos.mpr ref)).mpr ?_, ?_, (Rat.lt_div_iff h).mpr ?_⟩
  · grind
  · have := Rat.mul_le_mul_of_nonneg_right b (show 0 ≤ 1-γ by grind)
    have : 1-γ < (marginal F J : Rat) / G := (Rat.lt_div_iff h).mpr (by grind)
    unfold shareability
    grind
  · have := Rat.mul_le_mul_of_nonneg_right b r
    grind

end Verity.Transfer
