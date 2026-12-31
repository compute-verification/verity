module

public import Proofs.Constructions.FlockTyped.MaskedLevelCount
public import Proofs.Constructions.FlockTyped.OpeningLanePool
public import Proofs.Constructions.FlockTyped.OpeningSuffixPool

/-! Error rates per level on the actual draws of the masked verifier. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

private theorem earlier_cap {F : Type} [OfNat F 0] (l : ℕ) (a b : HiddenCoins F)
    (pair : a.pair = b.pair) (point : a.opening.point = b.opening.point)
    (batch : a.opening.batch = b.opening.batch)
    (prior : a.opening.folds.take l = b.opening.folds.take l) (j : ℕ) (lt : j < l) :
    sameCapPrefix j a b := by
  refine ⟨point, batch, pair, ?_, ?_⟩
  · simpa only [List.take_take, Nat.min_eq_left lt.le, Nat.min_eq_right lt.le] using
      congrArg (List.take j) prior
  · have same : a.opening.folds[j]? = b.opening.folds[j]? := by
      simpa only [List.getElem?_take_of_lt lt] using congrArg (fun xs => xs[j]?) prior
    simp only [foldCoinsAt, List.getD_eq_getElem?_getD, same]

variable {F Digest : Type} [Field F] [Extension F] [CharP F 2] [DecidableEq F] [DecidableEq Digest]
  (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (rad L : ℕ → ℕ)
  {Op : Nat → Type} {Blind : Type} {w : Nat}
  (D : CircuitDescription Op) (commit : Commitment Blind w)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
  (σ : Strategy) (d : MaskedSessionResponse Digest F (constraints s))
  (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
  (elements : List F) (second : Bool) (root : List (Entry Digest))
  (later : Bool × Fin (levelsAt (constraints s).m - 1) →
    MaskedSessionCoins F (constraints s) → List (Entry Digest))
  (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
  (large : 22 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
  (lists : ListSize packing ω (constraints s) rad L)
  (l : ℕ) (pos : 0 < l)

include shape fixed large small lists pos in
/-- A lane error in either chosen repetition, including the terminal lanes. -/
theorem masked_lane_bound [IsDomain (Wide F)] (hl : l ≤ lastIndex (constraints s).m)
    (nodup : (wides elements).Nodup) (loss : ℕ → ℕ)
    (fold : LanesFold packing ω (constraints s) rad
      (fun j => seqs (wides elements) (levelOf (constraints s).m j).lanes) loss) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let n := (levelOf S.m l).lanes
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun P A => P l ∧ ¬ A l) second c m (maskedPools root later c second)) *
        (seqs (wides elements) n).length ≤
      cs.length * (loss l + L l * (n * (2 * (wides elements).length ^ (n - 1)))) := by
  intro S cs n run
  refine masked_level_count coin bits digest width lagrange skip pinned packing ω padding node leaf
    saltBits low rad D commit constraints s σ d shape elements second root later fixed _ _ _ l
    (fun c t => laneCoins S c l = t)
    (fun a b => a.point = b.point ∧ a.batch = b.batch ∧ a.folds.take l = b.folds.take l)
    (opening_lane_blocks elements S l pos hl) ?_ ?_
  · exact fun a b pair h => earlier_cap l a b pair h.1 h.2.1 h.2.2
  intro ι cap basis pool c r o fit shaped same pools order err
  refine (hits.mono _ ?_).trans (hidden_lane_pool coin bits digest width packing ω low padding node leaf
    saltBits S (if second then 1 else 0) cap basis large small (wides elements) nodup rad L l pos hl lists
    loss fold pool c r o fit shaped ?_ pools order (fun x => (err x).1) (fun x => (err x).2.1))
  · rintro t ⟨x, eq⟩
    exact ⟨x, eq, (err x).2.2⟩
  · intro x y
    obtain ⟨pair, pt, batch, folds⟩ := same x y
    exact ⟨pt, batch, pair, folds⟩

include shape fixed large small lists pos in
/-- A recovery between levels, counted across the complete session. -/
theorem masked_suffix_bound (hl : l < lastIndex (constraints s).m)
    (nodup : elements.Nodup)
    (uniform : ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun P A => A l ∧ ¬ P (l + 1)) second c m (maskedPools root later c second)) *
        (suffixDraws elements S l).length ≤ cs.length * suffixBound elements S rad l (L (l + 1)) := by
  intro S cs run
  refine masked_level_count coin bits digest width lagrange skip pinned packing ω padding node leaf
    saltBits low rad D commit constraints s σ d shape elements second root later fixed _ (suffixDraws elements S l)
    _ (l + 1) (fun c t => (foldCoinsAt c l).samples = t.1 ∧
      (foldCoinsAt c l).query = toQueryCoins (slotCount S l) (alphaCount S l) t.2)
    (fun a b => openingPrefix l a = openingPrefix l b)
    (opening_suffix_blocks elements S l large small pos hl) ?_ ?_
  · intro a b pair eq j hj
    simp only [openingPrefix, Prod.mk.injEq] at eq
    obtain ⟨pt, batch, folds, rounds⟩ := eq
    by_cases last : j = l
    · subst j
      exact ⟨pt, batch, pair, folds, rounds⟩
    exact earlier_cap l a b pair pt batch folds j (by omega)
  intro ι cap basis pool c r o fit shaped same pools order err
  refine (hits.mono _ ?_).trans (hidden_suffix_pool coin bits digest width packing ω low padding node leaf
    saltBits S (if second then 1 else 0) cap basis large small elements nodup rad L l pos hl lists
    uniform pool c r o fit shaped ?_ pools order (fun x => (err x).1) (fun x => (err x).2.1))
  · rintro t ⟨x, sm, q⟩
    exact ⟨x, sm, q, (err x).2.2⟩
  · intro x y
    obtain ⟨pair, eq⟩ := same x y
    simp only [openingPrefix, Prod.mk.injEq] at eq
    exact ⟨eq.1, eq.2.1, pair, eq.2.2⟩

end Constructions.FlockTyped
