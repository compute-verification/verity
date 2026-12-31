module

public import Proofs.Constructions.FlockTyped.MaskedRadius
public import Proofs.Constructions.FlockTyped.MaskedFrontCount
import security.Proofs.Finite
import security.Proofs.Transfer.Finite

/-! Count the three errors that use the same root and candidate list. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

noncomputable def maskedEarlyCost (S : Constraints) (elements : List F128) (N : ℕ) :=
  let lv := hiddenLevel0 S.m
  let limit := (modelLevel lv).padListBound lv.tPad
  let cost := ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog)) ^ 2
  N * startCost elements lv / (startDraws elements S).length +
    (N * (limit * frontBound S elements.length) / (frontCoinDraws elements S).length +
     N * (limit * cost) / (draws (draws elements (24 + S.blocksLog)) 2).length)

theorem masked_early_count {Digest : Type} {S : Constraints}
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (elements : List F128) (uniq : elements.Nodup) (many : 0 < elements.length)
    (padding : F128) (second : Bool)
    (pads : LinkPoints F128 S → MaskedCoins F128 S → Fin (padCount S) → F128)
    (word : List Digest → ℕ → List Word)
    (σ : Strategy) (d : MaskedSessionResponse Digest F128 S)
    (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (run : MaskedSessionCoins F128 S → Option (MaskedSessionResponse Digest F128 S))
    (read : ∀ c m, run c = some m → (maskedSessionPhase coin bits digest width S).sent d σ c = m) :
    let cs := everyMaskedSession elements S
    let tables := fun cap => maskedTables S padding (if second then 1 else 0) (word cap)
    hits cs (fun c => ∃ m, run c = some m ∧
      (SessionStartError padding (maskedRadius S) second pads word c m ∨
       SessionFrontError lagrange skip pinned packing second pads tables c m ∨
       LinkAny S (tables m.root) (link S c.points))) ≤ maskedEarlyCost S elements cs.length := by
  intro cs tables
  let lv := hiddenLevel0 S.m
  let limit := (modelLevel lv).padListBound lv.tPad
  obtain ⟨hd, cols, hy, hk, hr, count, pos, dims⟩ := hidden_dims S.m large small
  have room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d := by
    have hp := Nat.pow_le_pow_right (n := 2) (by decide) cols
    rw [pow_succ] at hp
    unfold lv
    omega
  have few : ∀ root, (tables root).length ≤ limit := fun root =>
    maskedTables_length S padding _ (word root) hd room
  have initial := masked_start_count coin bits digest width hd cols hy hk hr (maskedRadius S)
    (within_maskedRadius S large small) count pos (by omega) dims elements uniq padding second pads
    word σ d shape run read
  have front := masked_front_count lagrange skip pinned packing second pads tables elements uniq
    (by omega) fixed pinned_independent skipPoints skipW skipO skipV skipPolynomials packing_facts
    limit few coin bits digest width σ d run read
  have linked := masked_link_count elements uniq tables limit few coin bits digest width σ d run read
  have a : 0 < (startDraws elements S).length := by
    simp only [startDraws, Transfer.pairs_length, length_draws, length_wides]
    positivity
  have b : 0 < (frontCoinDraws elements S).length := by
    simp only [frontCoinDraws, Transfer.pairs_length, length_draws]
    positivity
  have e : 0 < (draws (draws elements (24 + S.blocksLog)) 2).length := by
    simp only [length_draws]
    positivity
  refine (hits.split cs (b := fun c => ∃ m, run c = some m ∧
    SessionStartError padding (maskedRadius S) second pads word c m)
    (c := fun c => ∃ m, run c = some m ∧
      (SessionFrontError lagrange skip pinned packing second pads tables c m ∨
       LinkAny S (tables m.root) (link S c.points))) ?_).trans
    (Nat.add_le_add ((Nat.le_div_iff_mul_le a).mpr initial) ?_)
  · rintro c ⟨m, h, err | err⟩
    · exact .inl ⟨m, h, err⟩
    · exact .inr ⟨m, h, err⟩
  refine (hits.split cs (b := fun c => ∃ m, run c = some m ∧
    SessionFrontError lagrange skip pinned packing second pads tables c m)
    (c := fun c => ∃ m, run c = some m ∧ LinkAny S (tables m.root) (link S c.points)) ?_).trans
    (Nat.add_le_add ((Nat.le_div_iff_mul_le b).mpr front) ((Nat.le_div_iff_mul_le e).mpr linked))
  rintro c ⟨m, h, err | err⟩
  · exact .inl ⟨m, h, err⟩
  · exact .inr ⟨m, h, err⟩

end Constructions.FlockTyped.Deployed
