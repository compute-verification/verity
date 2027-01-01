module

public import Proofs.Constructions.FlockTyped.ZkHeadline
public import Proofs.Constructions.FlockTyped.MaskRanked

/-! Link 6 (`rank_at`): where the mask slot's rank test passes, the masked claims' weights reach every vector of their
values over GF(2) combinations of the slot's words (`Table.Rank`): the rank test is the span (`maskRanked_iff`), and a
sum of weights in characteristic 2 is a GF(2) combination. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

section rank
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

local notation "𝒯" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

omit [Extension F] [DecidableEq F] in
/-- Apply the mask to precisely the points tested so far. -/
def combine (cs : List (MaskedCoins F S)) : (Fin (maskWords S sl) → ZMod 2) →+
    (Fin (cs.flatMap (·.maskPoints pinned)).length → F) where
  toFun u k := ∑ x : Fin (maskWords S sl), maskWeights pinned cs ((sl.words S).getD x.val 0) k *
    FlockSoundness.ZK.Table.castF (F := F) (u x)
  map_zero' := funext fun _ => Finset.sum_eq_zero fun _ _ =>
    (congrArg (_ * ·) (map_zero (FlockSoundness.ZK.Table.castF (F := F)))).trans (mul_zero _)
  map_add' u u' := funext fun _ => by
    rw [Pi.add_apply, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun x _ =>
      (congrArg (_ * ·) (map_add FlockSoundness.ZK.Table.castF (u x) (u' x))).trans (mul_add _ _ _)

omit [Extension F] in
theorem combine_surjective (pf : PackingFacts packing) (cs : List (MaskedCoins F S))
    (ranked : maskRanked packing pinned S sl cs = true) :
    Function.Surjective (combine pinned S sl cs) := by
  classical
  have top := (maskRanked_iff packing pf pinned S sl cs).1 ranked
  let φ := combine pinned S sl cs
  have sub : AddSubgroup.closure {v | ∃ x ∈ sl.words S, maskWeights pinned cs x = v} ≤ φ.range := by
    rw [AddSubgroup.closure_le]
    rintro _ ⟨x, hx, rfl⟩
    obtain ⟨i, rfl⟩ := List.mem_iff_get.1 hx
    refine ⟨Pi.single i 1, funext fun k => ?_⟩
    show ∑ x : Fin (maskWords S sl), _ * FlockSoundness.ZK.Table.castF (F := F)
      ((Pi.single i (1 : ZMod 2) : Fin (maskWords S sl) → ZMod 2) x) = _
    simp only [Pi.single_apply, apply_ite, map_one, map_zero, mul_one, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte]
    show maskWeights pinned cs ((sl.words S).getD i.val 0) k = _
    rw [List.getD_eq_getElem _ _ i.isLt]
    rfl
  intro v
  obtain ⟨u, hu⟩ := sub (top ▸ AddSubgroup.mem_top v)
  exact ⟨u, hu⟩

omit [Extension F] [DecidableEq F] in
/-- Solve for just the released claims. A refusal in the second repetition
needs no rank assumption on the second pair of points. -/
theorem rank_prefix (pf : PackingFacts packing) (t : Fin 3)
    (ranked : maskRanked packing pinned S sl ([c.first, c.second].take t.val) = true)
    (v : Fin 4 → F) :
    ∃ u : Fin (maskWords S sl) → ZMod 2, ∀ k : Fin 4, k.val < 2 * t.val →
      (∑ x : Fin (maskWords S sl), eqAt (((c.rep (maskedClaim S k).1).maskPoints pinned).getD
        (maskedClaim S k).2.val fun _ => 0) ((sl.words S).getD x.val 0) *
        FlockSoundness.ZK.Table.castF (F := F) (u x)) = v k := by
  classical
  let cs := [c.first, c.second].take t.val
  have len : (cs.flatMap (·.maskPoints pinned)).length = 2 * t.val := by
    fin_cases t <;> simp [cs, MaskedCoins.maskPoints]
  have pt (k : Fin 4) (hk : k.val < 2 * t.val) :
      (cs.flatMap (·.maskPoints pinned))[k.val]'(by rw [len]; exact hk) =
        ((c.rep (maskedClaim S k).1).maskPoints pinned).getD (maskedClaim S k).2.val fun _ => 0 := by
    fin_cases t <;> fin_cases k <;>
      simp [cs, MaskedCoins.maskPoints, maskedClaim, MaskedSessionCoins.rep] at hk ⊢
  obtain ⟨u, hu⟩ := combine_surjective pinned packing S sl pf cs ranked
    (fun i => v ⟨i.val, by have := i.isLt; have := t.isLt; omega⟩)
  refine ⟨u, fun k hk => ?_⟩
  rw [← pt k hk]
  exact congrFun hu ⟨k.val, by rw [len]; exact hk⟩

omit [DecidableEq F] in
theorem rank_at_table (pf : PackingFacts packing) (ranked : maskRanked packing pinned S sl [c.first, c.second] = true) :
    (𝒯).Rank := by
  intro v
  obtain ⟨u, hu⟩ := rank_prefix pinned packing S sl c pf 2 ranked v
  exact ⟨u, funext fun k => hu k k.isLt⟩

end rank

section link
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

omit [DecidableEq F] [Fintype F] in
/-- **Link 6 holds**, at a packing with its facts. -/
theorem rank_at (pf : PackingFacts packing) :
    RankAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot :=
  fun M s c _ _ ranked => rank_at_table lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    (constraints s) (slot s) c M pf ranked

end link

end Constructions.FlockTyped
