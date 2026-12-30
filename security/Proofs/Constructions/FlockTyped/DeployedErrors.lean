import Proofs.Constructions.FlockTyped.DeployedOpeningSound
import Proofs.Constructions.FlockTyped.SoundBounds

/-! The deployed errors are small: at the deployed draws, `(errors S).bound` over the link points, the repetitions'
coins and any seeds is at most a 2^-200 fraction of the tuples drawn (`Numbers`, `errors_small_of`), given each block's
count of the opening and the front's count at most a fixed fraction of its draws. The number of link points and
of the repetitions' coins are counted here (`length_linkPoints`, `length_runCoins`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## The counts the deployed theorem draws over -/

theorem length_repetitionProduct {E : Type} [Field E] (elements : List E) (S : Constraints) :
    (repetitionProduct elements S (zeroOpeningCoins S.m) (frontCoinDraws elements S)).length =
      frontCount S elements.length * ((openingSlots S).map (drawnCount S elements.length)).prod := by
  rw [repetitionProduct, List.length_map, length_pairs, length_frontCoinDraws, openingProduct,
    length_blocksProduct, List.map_map]
  congr 2
  exact List.map_congr_left fun k _ => length_drawn elements S k

theorem length_openingProduct {E : Type} [Field E] (elements : List E) (S : Constraints) :
    (openingProduct elements S (zeroOpeningCoins S.m)).length =
      ((openingSlots S).map (drawnCount S elements.length)).prod := by
  rw [openingProduct, length_blocksProduct, List.map_map]
  congr 1
  exact List.map_congr_left fun k _ => length_drawn elements S k

/-- The repetitions' coins but for block k, times block k's draws, are all the repetitions' coins. -/
theorem outerCount_mul (S : Constraints) (n : Nat) (k : OpeningSlot) (hk : k ∈ openingSlots S) :
    outerCount S n k * drawnCount S n k = frontCount S n * ((openingSlots S).map (drawnCount S n)).prod := by
  rw [outerCount, mul_assoc, mul_comm (List.prod _), List.prod_map_erase _ hk]

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}

/-- The link points the deployed theorem draws: `draws (draws coinList (24 + b)) 2`. -/
theorem length_linkPoints (b : Nat) :
    (draws (draws coinList (24 + b)) 2).length = ((2 ^ 128) ^ (24 + b)) ^ 2 := by
  rw [length_draws, length_draws, coinList_length]

/-- The repetitions' coins the deployed theorem draws (`runCoins` from `coinList`). -/
theorem length_runCoins (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) :
    (runCoins D commit constraints s coinList).length =
      frontCount (constraints s) (2 ^ 128) *
        ((openingSlots (constraints s)).map (drawnCount (constraints s) (2 ^ 128))).prod := by
  rw [runCoins, length_repetitionProduct, coinList_length]

/-! ## The bound's arithmetic -/

theorem listAt_zero (S : Constraints) : listAt S 0 = 200 := by
  have : 0 < levelsAt S.m := by unfold levelsAt; split_ifs <;> omega
  simp [listAt, levelOf, schedule, List.getD_eq_getElem?_getD, this, levelAt, modelLevel,
    FlockSoundness.Accounting.Level.listBound]

theorem lastIndex_le (m : Nat) : lastIndex m ≤ 6 := by
  have := levelsAt_le m
  rw [lastIndex, length_schedule]; omega

theorem sum_range_le (N B t : Nat) (f : Nat → Nat) (h : ∀ l < N, f l * t ≤ B) :
    ((List.range N).map f).sum * t ≤ N * B := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, add_mul,
      Nat.succ_mul]
    exact Nat.add_le_add (ih fun l hl => h l (by omega)) (h N (by omega))

/-- A block's count at a choice of the rest, times the choices of the rest, against all the repetitions' coins. -/
theorem block_le (S : Constraints) (n : Nat) (k : OpeningSlot) (hk : k ∈ openingSlots S) (x t : Nat)
    (h : x * t ≤ drawnCount S n k) :
    outerCount S n k * x * t ≤ frontCount S n * ((openingSlots S).map (drawnCount S n)).prod := by
  rw [← outerCount_mul S n k hk, mul_assoc]
  exact Nat.mul_le_mul_left _ h

theorem laneSlot_mem (S : Constraints) (l : Nat) : laneSlot S l ∈ openingSlots S := by
  unfold laneSlot
  split_ifs with h
  · simp only [openingSlots, List.mem_append, List.mem_flatMap, List.mem_range, List.mem_cons]
    exact Or.inl (Or.inr ⟨l, h, Or.inl rfl⟩)
  · simp [openingSlots]

theorem drawnCount_laneSlot (S : Constraints) (n l : Nat) (hl : l ≤ lastIndex S.m) :
    drawnCount S n (laneSlot S l) = (n * n) ^ (levelOf S.m l).lanes := by
  unfold laneSlot
  split_ifs with h
  · rfl
  · rw [show l = lastIndex S.m by omega]; rfl

theorem sum4_le (a b c d R li : Nat) (ha : a * 2 ^ 120 ≤ R) (hb : b * 2 ^ 120 ≤ (li + 1) * R)
    (hc : c * 2 ^ 120 ≤ li * ((2 ^ 9 + 2 ^ 17) * R)) (hd : d * 2 ^ 120 ≤ 2 ^ 17 * R) (hli : li ≤ 6) :
    (a + b + c + d + 0) * 2 ^ 120 ≤ (8 + 6 * 2 ^ 9 + 7 * 2 ^ 17) * R := by
  nlinarith

/-- The opening's count against the repetitions' coins, given each block's. -/
theorem opening_le (S : Constraints)
    (batch : listAt S 0 * 2 ^ 120 ≤ 2 ^ 128)
    (lanes : ∀ l ≤ lastIndex S.m, (lanesBound S l + listAt S l * ((levelOf S.m l).lanes *
      (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)))) * 2 ^ 180 ≤
        (2 ^ 128 * 2 ^ 128) ^ (levelOf S.m l).lanes)
    (samples : ∀ l < lastIndex S.m, samplesBound S.m (listAt S) (2 ^ 128) l * 2 ^ 111 ≤
      (2 ^ 128) ^ (2 * (levelOf S.m (l + 1)).cols + 10))
    (queries : ∀ l < lastIndex S.m, queriesBound S (radAt S) (2 ^ 128) (listAt S (l + 1)) l * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S l + alphaCount S l + 1))
    (last : queriesBound S (radAt S) (2 ^ 128) 1 (lastIndex S.m) * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1)) :
    openingBound S (2 ^ 128) (radAt S) (listAt S) (lanesBound S) * 2 ^ 120 ≤
      (8 + 6 * 2 ^ 9 + 7 * 2 ^ 17) * (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) := by
  set Rr := frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod
  have up : ∀ x a b : Nat, x * 2 ^ a ≤ Rr → b ≤ a → x * 2 ^ b ≤ Rr := fun x a b h hab =>
    (Nat.mul_le_mul_left x (Nat.pow_le_pow_right (by norm_num) hab)).trans h
  have hA := block_le S (2 ^ 128) .batch (by simp [openingSlots]) _ _ batch
  have hB := sum_range_le (lastIndex S.m + 1) Rr (2 ^ 120)
    (fun l => outerCount S (2 ^ 128) (laneSlot S l) * lanesBound S l +
      outerCount S (2 ^ 128) (laneSlot S l) * (listAt S l * ((levelOf S.m l).lanes *
        (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1))))) fun l hl => by
    rw [← mul_add]
    exact up _ 180 120 (block_le S _ _ (laneSlot_mem S l) _ _
      ((drawnCount_laneSlot S _ l (by omega)).symm ▸ lanes l (by omega))) (by norm_num)
  have hC := sum_range_le (lastIndex S.m) ((2 ^ 9 + 2 ^ 17) * Rr) (2 ^ 120)
    (fun l => outerCount S (2 ^ 128) (.samples l) * samplesBound S.m (listAt S) (2 ^ 128) l +
      outerCount S (2 ^ 128) (.query l) * queriesBound S (radAt S) (2 ^ 128) (listAt S (l + 1)) l) fun l hl => by
    have hs : outerCount S (2 ^ 128) (.samples l) * samplesBound S.m (listAt S) (2 ^ 128) l * 2 ^ 111 ≤ Rr := by
      refine block_le S _ (.samples l) ?_ _ _ ?_
      · simp only [openingSlots, List.mem_append, List.mem_flatMap, List.mem_range, List.mem_cons]
        exact Or.inl (Or.inr ⟨l, hl, Or.inr (Or.inl rfl)⟩)
      · have e : drawnCount S (2 ^ 128) (.samples l) = (2 ^ 128) ^ (2 * (levelOf S.m (l + 1)).cols + 10) := by
          simp only [drawnCount]; ring
        rw [e]; exact samples l hl
    have hq : outerCount S (2 ^ 128) (.query l) * queriesBound S (radAt S) (2 ^ 128) (listAt S (l + 1)) l *
        2 ^ 103 ≤ Rr := by
      refine block_le S _ (.query l) ?_ _ _ (queries l hl)
      simp only [openingSlots, List.mem_append, List.mem_flatMap, List.mem_range, List.mem_cons]
      exact Or.inl (Or.inr ⟨l, hl, Or.inr (Or.inr (Or.inl rfl))⟩)
    rw [add_mul, add_mul]
    have e1 : (2 : Nat) ^ 120 = 2 ^ 111 * 2 ^ 9 := by norm_num
    have e2 : (2 : Nat) ^ 120 = 2 ^ 103 * 2 ^ 17 := by norm_num
    refine Nat.add_le_add ?_ ?_
    · rw [e1, ← mul_assoc, mul_comm (2 ^ 9)]; exact Nat.mul_le_mul_right _ hs
    · rw [e2, ← mul_assoc, mul_comm (2 ^ 17)]; exact Nat.mul_le_mul_right _ hq
  have hD : outerCount S (2 ^ 128) .lastQuery * queriesBound S (radAt S) (2 ^ 128) 1 (lastIndex S.m) * 2 ^ 120 ≤
      2 ^ 17 * Rr := by
    have h := block_le S (2 ^ 128) .lastQuery (by simp [openingSlots]) _ _ last
    rw [show (2 : Nat) ^ 120 = 2 ^ 103 * 2 ^ 17 by norm_num, ← mul_assoc, mul_comm (2 ^ 17)]
    exact Nat.mul_le_mul_right _ h
  unfold openingBound
  exact sum4_le _ _ _ _ _ _ hA hB hC hD (lastIndex_le S.m)

/-- The bound against the tuples, in the counts' own terms. -/
theorem bound_le (list link L Rr zc oc K : Nat) (hl : list * link * 2 ^ 205 ≤ L)
    (hx : (list * (zc + 0 + 0) + oc) * 2 ^ 120 ≤ 946184 * Rr) :
    (list * link * Rr ^ 2 + (list * (zc + 0 + 0) + oc) ^ 2 * L) * K * 2 ^ 200 ≤ L * Rr ^ 2 * K := by
  set x := list * (zc + 0 + 0) + oc
  set a := list * link
  set y := x * 2 ^ 100
  have hy : y * 33 ≤ 32 * Rr := by
    have h : y * 33 * 2 ^ 20 ≤ 32 * Rr * 2 ^ 20 := by
      have e : y * 33 * 2 ^ 20 = x * 2 ^ 120 * 33 := by simp only [y]; ring
      rw [e]
      have := Nat.mul_le_mul_right 33 hx
      calc x * 2 ^ 120 * 33 ≤ 946184 * Rr * 33 := this
        _ ≤ 32 * Rr * 2 ^ 20 := by nlinarith
    exact Nat.le_of_mul_le_mul_right h (by norm_num)
  have hy2 : y ^ 2 * 1089 ≤ 1024 * Rr ^ 2 := by
    have := Nat.pow_le_pow_left hy 2
    nlinarith
  have key : (a * Rr ^ 2 + x ^ 2 * L) * 2 ^ 200 * 34848 ≤ 34848 * (L * Rr ^ 2) := by
    have e : (a * Rr ^ 2 + x ^ 2 * L) * 2 ^ 200 * 34848 = a * 2 ^ 205 * (1089 * Rr ^ 2) + y ^ 2 * 1089 * (32 * L) := by
      simp only [y]; ring
    rw [e]
    have h1 : a * 2 ^ 205 * (1089 * Rr ^ 2) ≤ L * (1089 * Rr ^ 2) := Nat.mul_le_mul_right _ hl
    have h2 : y ^ 2 * 1089 * (32 * L) ≤ 1024 * Rr ^ 2 * (32 * L) := Nat.mul_le_mul_right _ hy2
    nlinarith
  have k2 : (a * Rr ^ 2 + x ^ 2 * L) * 2 ^ 200 ≤ L * Rr ^ 2 :=
    Nat.le_of_mul_le_mul_right (by rw [mul_comm 34848 (L * Rr ^ 2)] at key; exact key) (by norm_num : 0 < 34848)
  calc (a * Rr ^ 2 + x ^ 2 * L) * K * 2 ^ 200 = (a * Rr ^ 2 + x ^ 2 * L) * 2 ^ 200 * K := by ring
    _ ≤ L * Rr ^ 2 * K := Nat.mul_le_mul_right _ k2

/-- The link's count at the deployed draws, at 200 tables listed, against the link points. -/
theorem link_le (b : Nat) (hb : b ≤ 29) :
    200 * ((24 + b) * (2 ^ 128) ^ (23 + b)) ^ 2 * 2 ^ 205 ≤ ((2 ^ 128) ^ (24 + b)) ^ 2 := by
  have h : 200 * (24 + b) ^ 2 * 2 ^ 205 ≤ (2 ^ 128) ^ 2 :=
    calc 200 * (24 + b) ^ 2 * 2 ^ 205 ≤ 200 * 53 ^ 2 * 2 ^ 205 := by gcongr; omega
      _ ≤ (2 ^ 128) ^ 2 := by norm_num
  have e : ((2 : Nat) ^ 128) ^ (24 + b) = 2 ^ 128 * (2 ^ 128) ^ (23 + b) := by
    rw [show 24 + b = (23 + b) + 1 by omega, pow_succ']
  calc 200 * ((24 + b) * (2 ^ 128) ^ (23 + b)) ^ 2 * 2 ^ 205
      = 200 * (24 + b) ^ 2 * 2 ^ 205 * ((2 ^ 128) ^ (23 + b)) ^ 2 := by ring
    _ ≤ (2 ^ 128) ^ 2 * ((2 ^ 128) ^ (23 + b)) ^ 2 := Nat.mul_le_mul_right _ h
    _ = ((2 ^ 128) ^ (24 + b)) ^ 2 := by rw [e]; ring

/-- **The deployed errors are at most a 2^-200 fraction of the tuples** (`Numbers`), over the link points
    `((2^128)^(24+b))^2` (`length_linkPoints`), the repetitions' coins `frontCount · Π drawnCount`
    (`length_runCoins`) and any number K of seeds, given the inequalities below, each still to be proved:
    `front`, the front's count at most a 2^-113 fraction of its draws; of the opening's blocks at a choice of the rest,
    `batch` at most 2^-120 of its draws, `lanes` 2^-180, `samples` 2^-111, `queries` and `last` 2^-103.
    The link's part is proved. -/
theorem errors_small_of (S : Constraints) (small : S.m ≤ 35)
    (front : frontBound S (2 ^ 128) * 2 ^ 113 ≤ frontCount S (2 ^ 128))
    (batch : listAt S 0 * 2 ^ 120 ≤ 2 ^ 128)
    (lanes : ∀ l ≤ lastIndex S.m, (lanesBound S l + listAt S l * ((levelOf S.m l).lanes *
      (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)))) * 2 ^ 180 ≤
        (2 ^ 128 * 2 ^ 128) ^ (levelOf S.m l).lanes)
    (samples : ∀ l < lastIndex S.m, samplesBound S.m (listAt S) (2 ^ 128) l * 2 ^ 111 ≤
      (2 ^ 128) ^ (2 * (levelOf S.m (l + 1)).cols + 10))
    (queries : ∀ l < lastIndex S.m, queriesBound S (radAt S) (2 ^ 128) (listAt S (l + 1)) l * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S l + alphaCount S l + 1))
    (last : queriesBound S (radAt S) (2 ^ 128) 1 (lastIndex S.m) * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1)) (K : Nat) :
    Numbers (errors S) (((2 ^ 128) ^ (24 + S.blocksLog)) ^ 2)
      (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) K (listAt S 0) := by
  have hb : S.blocksLog ≤ 29 := by have := S.six; rw [Constraints.m] at small; omega
  have hO := opening_le S batch lanes samples queries last
  have hZ : listAt S 0 * (frontBound S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) * 2 ^ 120 ≤ 25600 * (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) := by
    rw [listAt_zero]
    have := Nat.mul_le_mul_right ((openingSlots S).map (drawnCount S (2 ^ 128))).prod front
    have e : 200 * (frontBound S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) * 2 ^ 120 = 25600 * (frontBound S (2 ^ 128) * 2 ^ 113 * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) := by ring
    rw [e]
    exact Nat.mul_le_mul_left _ this
  have nat : (errors S).bound (((2 ^ 128) ^ (24 + S.blocksLog)) ^ 2) (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) K (listAt S 0) *
      2 ^ 200 ≤ ((2 ^ 128) ^ (24 + S.blocksLog)) ^ 2 * (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) ^ 2 * K := by
    unfold Errors.bound
    simp only [errors]
    rw [length_openingProduct, coinList_length]
    refine bound_le _ _ _ _ _ _ K (by rw [listAt_zero]; exact link_le _ hb) ?_
    rw [add_zero, add_zero, add_mul]
    have := Nat.add_le_add hZ hO
    linarith
  unfold Numbers
  rw [show (2 : ℝ) ^ (-200 : ℤ) = 1 / 2 ^ 200 by norm_num, one_div_mul_eq_div, le_div_iff₀ (by positivity)]
  exact_mod_cast nat

end Constructions.FlockTyped.Deployed
