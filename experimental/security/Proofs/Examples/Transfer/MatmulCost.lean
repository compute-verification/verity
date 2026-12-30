module

public import security.Proofs.Examples.Transfer.RowJoint
public import security.Proofs.Transfer.Cost

/-! Exact computation on every operand and challenge. The sampled
acceptance bound lives separately in RowJoint. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical SPOT
open EdgeProducts (X Draw)

abbrev declared (key : Key) := answer (label grid) (Raw.port key)
def target (key : Key) (w : Draw V inputBits) := Raw.target key w.1

-- Exact success contradicts even a one-half upper bound.
abbrev floorF := (cells - 2*4*88*(tags*side))*(terms*5)
abbrev floorJ := floorF + (extra - 4*(11*1-1)*side)

private theorem too_many {A : Type} {xs : List A} {E : A → Prop}
    (pos : 0 < xs.length) (all : ∀ w, E w)
    (le : 2^1 * hits xs E ≤ 1 * xs.length) : False := by
  have eq : hits xs E = xs.length :=
    List.countP_eq_length.mpr fun w _ => decide_eq_true (all w)
  rw [eq] at le
  omega

private theorem exact_near (key : Key) (w : Draw V inputBits) :
    near (output (label grid) (Raw.port key)) 0 w.1 w.2
      (output (label grid) (Raw.port key) w) := by
  simp [near,wrong]

theorem exact_lower (key : Key) (inj : Function.Injective key) {F n : Nat}
    (hf : Size X (declared key) F)
    (hj : Size X (Complexity.joint (declared key) (target key)) n) :
    floorF ≤ F ∧ floorJ ≤ n := by
  obtain ⟨_,xs,rs,data,coins,_⟩ := feasible
  have hp := List.length_pos_of_mem (coins.full (fun _ => false))
  have hard := challenge_hard (a:=1) (d:=88) (e:=0) (keep:=cells - 2*4*88*(tags*side))
    (output (label grid) (Raw.port key)) (tests (labels grid) (Raw.port key))
    (by decide) coins (by decide) (by decide)
  constructor
  · apply Nat.le_of_not_lt
    intro lt
    obtain ⟨C,l,feed,p,ok⟩ := hf
    let x : Bits inputBits := fun _ => false
    exact too_many hp (fun z => exact_near key (x,z))
      (hard x (fun z => output (label grid) (Raw.port key) (x,z))
        ⟨F,lt,C,l,feed,p ∘ Sum.inl,fun z _ => congrArg (· ∘ Sum.inl) (ok (x,z) trivial)⟩)
  · apply Nat.le_of_not_lt
    intro lt
    obtain ⟨C,l,feed,p,ok⟩ := hj
    have main := joint_by_outputs (C:=C) (X := @X V inputBits) (Sum.inl ∘ Sum.inr)
      (fun _ _ => rfl) layout hard (Raw.sources (a:=1) key data inj (by decide))
      (Nat.lt_of_le_of_lt l lt) feed (p ∘ Sum.inl ∘ Sum.inl) (p ∘ Sum.inr)
    rw [Nat.max_self] at main
    refine too_many ?_ ?_ main
    · rw [pairs_length]
      exact Nat.mul_pos (List.length_pos_of_mem (data.full (fun _ => false))) hp
    intro w
    have eq : trace C feed X w ∘ (p ∘ Sum.inl ∘ Sum.inl) =
        output (label grid) (Raw.port key) w :=
      congrArg (· ∘ (Sum.inl ∘ Sum.inl)) (ok w trivial)
    refine ⟨?_, congrArg (· ∘ Sum.inr) (ok w trivial)⟩
    change near _ 0 w.1 w.2 (trace C feed X w ∘ (p ∘ Sum.inl ∘ Sum.inl))
    rw [eq]
    exact exact_near key w

/-- The target is every unmasked scalar NAND on the same operands.
The honest gate cap gives a conservative denominator for β. -/
theorem exact_ratios (key : Key) (inj : Function.Injective key) :
    ∃ F G n, MinSize X (declared key) F ∧ MinSize X (target key) G ∧
      MinSize X (Complexity.joint (declared key) (target key)) n ∧
      0 < G ∧ 9739/10000 < relativeCost F cap ∧
      shareability F G n < 1338/10000 ∧ 5999/1000 < multiplier G n := by
  have f : Size X (declared key) cap := honest _ _
  have g : Size X (target key) extra := unmasked key
  have j : Size X (Complexity.joint (declared key) (target key)) (cap+extra) := both key
  obtain ⟨F,hf⟩ := f.minimum
  obtain ⟨G,hg⟩ := g.minimum
  obtain ⟨n,hj⟩ := j.minimum
  obtain ⟨lf,lj⟩ := exact_lower key inj hf.fits hj.fits
  have upper := hf.least _ f
  have small := (hf.joint_bounds hg hj).2.2
  have gap : cap < floorJ := by decide
  have pos : 0 < G := by omega
  exact ⟨F,G,n,hf,hg,hj,pos,ratio_bounds (by decide) pos lf upper (hg.least _ g) lj
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)⟩

end Verity.Transfer.LongDot.Shared.Example
