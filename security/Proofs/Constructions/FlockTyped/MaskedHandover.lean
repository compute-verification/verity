module

public import Proofs.Constructions.FlockTyped.MaskedLevelCount
public import Proofs.Constructions.FlockTyped.OpeningHandoverBound

/-! Count the transition from the blinded claim to level one on live sessions. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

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

include shape fixed large small lists in
/-- The first cap fixes the next word. Only the root pool and this
cap's pool need to be common to the continuations. -/
theorem masked_handover_bound (nodup : elements.Nodup)
    (uniform : ∀ t ≤ (hiddenLevel0 (constraints s).m).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun P A => A 0 ∧ ¬ P 1) second c m (maskedPools root later c second)) *
        (handoverDraws elements S.m).length ≤ cs.length * handoverBound elements S.m (rad 0) (L 1) := by
  intro S cs run
  refine masked_level_count coin bits digest width lagrange skip pinned packing ω padding node leaf
    saltBits low rad D commit constraints s σ d shape elements second root later fixed _ (handoverDraws elements S.m)
    _ 1 (fun c t => (foldCoinsAt c 0).samples = t.1 ∧
      (foldCoinsAt c 0).query = toQueryCoins (hiddenSlots S.m) (hiddenAlpha S.m) t.2)
    (fun a b => openingPrefix 0 a = openingPrefix 0 b)
    (handover_blocks elements S large small) ?_ ?_
  · intro a b pair eq j hj
    have : j = 0 := by omega
    subst j
    simp only [openingPrefix, Prod.mk.injEq] at eq
    exact ⟨eq.1, eq.2.1, pair, eq.2.2⟩
  intro ι cap basis pool c r o fit shaped same pools order err
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨ref, _⟩
  let word := fun x => hiddenWord node leaf saltBits S cap (r x) (pool x)
  have samePrefix (x y) : sameCapPrefix 0 (c x) (c y) := by
    obtain ⟨pair, eq⟩ := same x y
    simp only [openingPrefix, Prod.mk.injEq] at eq
    exact ⟨eq.1, eq.2.1, pair, eq.2.2⟩
  have n := levelsAt_ge S.m
  have zero (x) : word x 0 = word ref 0 :=
    hiddenWord_fixed node leaf saltBits S cap _ _ _ _ 0 rfl 0 le_rfl (pools x ref 0 (by omega))
  have one (x) : word x 1 = word ref 1 := by
    have eq := hidden_cap_order coin bits digest width _ _ _ _ (fit x) (fit ref) (shaped x) (shaped ref)
      (order x ref) 0 (by have := levelsAt_ge (constraints s).m; omega) (samePrefix x ref)
    simp only [word, hiddenWord, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, pools x ref 1 le_rfl]
    simp only [List.getD_eq_getElem?_getD] at eq
    rw [eq]
  refine (hits.mono _ ?_).trans (handover_bound packing ω low padding S (if second then 1 else 0)
    coin bits digest width large small elements nodup rad L lists uniform basis (word ref)
    c r o fit shaped samePrefix order ?_ ?_)
  · rintro t ⟨x, sm, q⟩
    refine ⟨x, sm, q, ?_⟩
    unfold HiddenDoomed
    rw [← one x]
    exact (err x).2.2.2
  · intro x
    rw [← zero x]
    have h := hidden_rows_recovered ω packing.pack low padding node leaf saltBits S
      (if second then 1 else 0) cap basis (r x) (c x) (o x) (pool x) (err x).1 (err x).2.1 0
      (by rw [hiddenSchedule_length]; omega)
    rw [ite_eq_left (show 0 < (hiddenSchedule S.m).length - 1 by rw [hiddenSchedule_length]; omega)] at h
    exact h
  · intro x
    unfold HandoverMatches
    rw [← zero x]
    exact (err x).2.2.1

end Constructions.FlockTyped
