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

omit [Field F] [CharP F 2] [Extension F] [DecidableEq F] in
theorem maskPoints_flat : ([c.first, c.second].flatMap (·.maskPoints pinned)).length = 4 := by
  simp [MaskedCoins.maskPoints]

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- The masked claim i's point is the i-th of both repetitions' mask points. -/
theorem maskPoints_flat_get (i : Fin 4) :
    ([c.first, c.second].flatMap (·.maskPoints pinned))[i.val]'(by rw [maskPoints_flat]; exact i.isLt) =
      ((c.rep (maskedClaim S i).1).maskPoints pinned).getD (maskedClaim S i).2.val fun _ => 0 := by
  fin_cases i <;> simp [MaskedCoins.maskPoints, maskedClaim, MaskedSessionCoins.rep]

omit [Extension F] [DecidableEq F] in
/-- The masked claims' values of a GF(2) combination of the slot's words: the table's (`tableAt`) `eqw` against it. -/
def combine : (Fin (maskWords S sl) → ZMod 2) →+ (Fin 4 → F) where
  toFun u k := ∑ x : Fin (maskWords S sl), eqAt (((c.rep (maskedClaim S k).1).maskPoints pinned).getD
    (maskedClaim S k).2.val fun _ => 0) ((sl.words S).getD x.val 0) * FlockSoundness.ZK.Table.castF (F := F) (u x)
  map_zero' := funext fun _ => Finset.sum_eq_zero fun _ _ =>
    (congrArg (_ * ·) (map_zero (FlockSoundness.ZK.Table.castF (F := F)))).trans (mul_zero _)
  map_add' u u' := funext fun _ => by
    rw [Pi.add_apply, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun x _ =>
      (congrArg (_ * ·) (map_add FlockSoundness.ZK.Table.castF (u x) (u' x))).trans (mul_add _ _ _)

omit [DecidableEq F] in
/-- Where the rank test passes, the masked claims' weights reach every vector of their values, at a packing with its
    facts. -/
theorem rank_at_table (pf : PackingFacts packing) (ranked : maskRanked packing pinned S sl [c.first, c.second] = true) :
    (𝒯).Rank := by
  classical
  have span := (maskRanked_iff packing pf pinned S sl [c.first, c.second]).1 ranked
  have hL := maskPoints_flat pinned S c
  let e : (Fin ([c.first, c.second].flatMap (·.maskPoints pinned)).length → F) →+ (Fin 4 → F) :=
    { toFun := fun v k => v (Fin.cast hL.symm k)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have bij : Function.Bijective e := by
    constructor
    · intro v w h
      funext i
      exact congrFun h (Fin.cast hL i)
    · intro T
      exact ⟨fun i => T (Fin.cast hL i), rfl⟩
  have top := (closure_map_bijective e bij _).2 span
  let φ := combine pinned S sl c
  have sub : AddSubgroup.closure (e '' {v | ∃ x ∈ sl.words S, maskWeights pinned [c.first, c.second] x = v}) ≤
      φ.range := by
    rw [AddSubgroup.closure_le]
    rintro _ ⟨_, ⟨x, hx, rfl⟩, rfl⟩
    obtain ⟨i, rfl⟩ := List.mem_iff_get.1 hx
    refine ⟨Pi.single i 1, funext fun k => ?_⟩
    show ∑ x : Fin (maskWords S sl), _ * FlockSoundness.ZK.Table.castF (F := F)
      ((Pi.single i (1 : ZMod 2) : Fin (maskWords S sl) → ZMod 2) x) = _
    simp only [Pi.single_apply, apply_ite, map_one, map_zero, mul_one, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte]
    show eqAt _ ((sl.words S).getD i.val 0) = eqAt _ _
    rw [List.getD_eq_getElem _ _ i.isLt, ← maskPoints_flat_get pinned S c k]
    rfl
  intro v
  obtain ⟨u, hu⟩ := sub (top ▸ AddSubgroup.mem_top v)
  exact ⟨u, hu⟩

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
