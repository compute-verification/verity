module

public import Proofs.Constructions.FlockTyped.MaskedRowBound
import security.Proofs.Transfer.Finite

/-! Add the extractor's shared first word to the later comparison words. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type}

/-- Select the pool used by the verifier at a level. Only the root
pool uses the independent reruns supplied to the extractor. -/
def maskedPools {S : Constraints} (root : List (Entry Digest))
    (later : Bool × Fin (levelsAt S.m - 1) → MaskedSessionCoins F S → List (Entry Digest))
    (c : MaskedSessionCoins F S) (second : Bool) : ℕ → List (Entry Digest)
  | 0 => root
  | l + 1 => if h : l < levelsAt S.m - 1 then later (second, ⟨l, h⟩) c else []

theorem fit_maskedSession [Add F] [Mul F] [OfNat F 0] [OfNat F 1] {S : Constraints}
    {elements : List F} {c : MaskedSessionCoins F S} (h : c ∈ everyMaskedSession elements S) : c.Fit := by
  simp only [everyMaskedSession, List.mem_flatMap, List.mem_map] at h
  obtain ⟨_, _, _, ha, _, hb, rfl⟩ := h
  exact ⟨fit_maskedDraws ha, fit_maskedDraws hb⟩

/-- Apply the later bound once, on the fresh session. The root adds
a single missing-position term and a single collision experiment
across both repetitions. -/
theorem masked_with_root [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [DecidableEq Digest]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (σ : Strategy) (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (low : F → ℕ) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (elements : List F) (n : ℕ) (pos : 0 < n)
    (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F (constraints s) → List (Entry Digest)) (error : ℝ) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let sch := hiddenSchedule S.m
    let lv := fun l => sch.getD l noLevel
    let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let answers := fun c => maskedEntries low c (run c)
    let rows := fun second c => laterEntries low second c (run c)
    let seeds := seqs cs n
    let trials := Transfer.pairs cs seeds
    let root := fun seed : List (MaskedSessionCoins F S) => seed.flatMap answers
    (hits cs (fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
      rowDisagrees node leaf saltBits (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
        (i.2.val + 1) (later i c) (rows i.1 c)) : ℝ) ≤ error * cs.length →
    (hits trials (fun t => ∃ second, ∃ l < sch.length,
      rowDisagrees node leaf saltBits (lv l) (size l) l
        (maskedPools (root t.2) later t.1 second l) (rows second t.1)) : ℝ) ≤
      (error + ((2 ^ (lv 0).d : ℕ) : ℝ) / (Real.exp 1 * n)) * trials.length +
        hits trials (fun t => (findRowCollision node leaf saltBits (lv 0) (size 0) 0
          (root t.2) (answers t.1)).isSome) := by
  intro S cs sch lv size run answers rows seeds trials root
  let late := fun c => ∃ i : Bool × Fin (levelsAt S.m - 1),
    rowDisagrees node leaf saltBits (lv (i.2.val + 1)) (2 ^ (lv (i.2.val + 1)).lanes)
      (i.2.val + 1) (later i c) (rows i.1 c)
  intro bound
  have lost := hits_masked_lost coin bits digest width D commit constraints s σ d shape low node leaf
    saltBits cs (fun _ h => fit_maskedSession h) n pos
  let miss := fun t : MaskedSessionCoins F S × List (MaskedSessionCoins F S) =>
    ∃ e ∈ answers t.1, e.level = 0 ∧
      opens node leaf saltBits e.cap (lv 0).cap (lv 0).d (size 0) e.pos e.row e.salt e.path = true ∧
      savedRow node leaf saltBits e.cap (lv 0) (size 0) (root t.2) e.pos = none
  let clash := fun t : MaskedSessionCoins F S × List (MaskedSessionCoins F S) =>
    (findRowCollision node leaf saltBits (lv 0) (size 0) 0 (root t.2) (answers t.1)).isSome = true
  have rest : (hits trials (fun t => late t.1) : ℝ) ≤ error * trials.length := by
    unfold trials
    rw [Transfer.pairs_length, Transfer.pairs, hits.columns]
    change ((seeds.map fun _ => hits cs late).sum : ℝ) ≤ _
    rw [sum_const, Nat.cast_mul, Nat.cast_mul,
      mul_comm (seeds.length : ℝ), ← mul_assoc]
    exact mul_le_mul_of_nonneg_right bound (by positivity)
  rw [add_mul]
  refine le_trans ?_ (add_le_add (add_le_add rest lost) (le_refl (hits trials clash : ℝ)))
  rw [← Nat.cast_add, ← Nat.cast_add]
  apply Nat.cast_le.mpr
  refine (hits.split trials (b := fun t => late t.1 ∨ miss t) (c := clash) ?_).trans
    (Nat.add_le_add_right (hits.split trials (b := fun t => late t.1) (c := miss) (fun _ h => h)) _)
  rintro t ⟨second, l, hl, bad⟩
  cases l with
  | succ l =>
    rw [show sch.length = levelsAt S.m from length_hiddenSchedule S.m] at hl
    change l + 1 < levelsAt (constraints s).m at hl
    have h : l < levelsAt (constraints s).m - 1 := by omega
    refine .inl (.inl ⟨(second, ⟨l, h⟩), ?_⟩)
    simpa only [maskedPools, dite_eq_left h, size, Nat.succ_ne_zero, ↓reduceIte, Nat.add_zero] using bad
  | zero =>
    obtain ⟨e, mem, zero, ok, ne⟩ := bad
    have member : e ∈ answers t.1 := by
      unfold rows laterEntries at mem
      unfold answers maskedEntries
      cases h : run t.1 with
      | none => rw [h] at mem; exact mem
      | some r =>
        rw [h] at mem
        cases second
        · exact List.mem_append.mpr (.inl mem)
        · exact List.mem_append.mpr (.inr mem)
    by_cases found : savedRow node leaf saltBits e.cap (lv 0) (size 0) (root t.2) e.pos = none
    · exact .inl (.inr ⟨e, member, zero, ok, found⟩)
    · refine .inr ((findRowCollision_iff node leaf saltBits (lv 0) (size 0) 0 _ _).mpr
        ⟨e, member, zero, fun eq => ne ?_⟩)
      exact recoveredWord_eq node leaf saltBits e.cap (lv 0) (size 0) (root t.2) e ok found eq

end Constructions.FlockTyped
