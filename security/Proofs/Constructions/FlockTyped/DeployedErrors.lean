import Proofs.Constructions.FlockTyped.DeployedOpeningSound
import Proofs.Constructions.FlockTyped.SoundBounds
import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound

/-! The deployed errors are small: at the deployed draws, `(errors S).bound` over the link points, the repetitions'
coins and any seeds is at most a 2^-200 fraction of the tuples drawn (`Numbers`): from each block's share of its draws
(`errors_small_of`), each share proved (`front_share`, `batch_share`, `lanes_share`, `samples_share`,
`queries_share_at`), so at m from 22 to 35 and regions at most 2^10 (`errors_small`, and at a circuit statement
`conversation_sound_deployed_small`). The number of link points and
of the repetitions' coins are counted here (`length_linkPoints`, `length_runCoins`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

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
      (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)))) * 2 ^ 150 ≤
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
    exact up _ 150 120 (block_le S _ _ (laneSlot_mem S l) _ _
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
    (`length_runCoins`) and any number K of seeds, given: `front`, the front's count at most a 2^-113 fraction of its
    draws; of the opening's blocks at a choice of the rest, `batch` at most 2^-120 of its draws, `lanes` 2^-150,
    `samples` 2^-111, `queries` and `last` 2^-103. Each is proved below at 22 ≤ m ≤ 35 (`errors_small`). -/
theorem errors_small_of (S : Constraints) (small : S.m ≤ 35)
    (front : frontBound S (2 ^ 128) * 2 ^ 113 ≤ frontCount S (2 ^ 128))
    (batch : listAt S 0 * 2 ^ 120 ≤ 2 ^ 128)
    (lanes : ∀ l ≤ lastIndex S.m, (lanesBound S l + listAt S l * ((levelOf S.m l).lanes *
      (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)))) * 2 ^ 150 ≤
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

/-! ## The blocks' shares -/

theorem levelOf_prop (P : Level → Prop) (m l : Nat) (h0 : P noLevel) (h : ∀ j < levelsAt m, P (levelAt m j)) :
    P (levelOf m l) := by
  by_cases hl : l < levelsAt m
  · rw [levelOf, schedule_getD m l hl]; exact h l hl
  · rw [levelOf, List.getD_eq_default _ _ (by rw [length_schedule]; omega)]; exact h0

theorem levelOf_rate_le (m l : Nat) : (levelOf m l).rate ≤ 7 :=
  levelOf_prop (fun lv => lv.rate ≤ 7) m l (by simp) fun j hj => by
    have := levelsAt_le m; simp only [levelAt]; split_ifs <;> omega

theorem levelOf_cols_le (m l : Nat) : (levelOf m l).cols ≤ m :=
  levelOf_prop (fun lv => lv.cols ≤ m) m l (by simp) fun j _ => by simp only [levelAt]; omega

theorem listAt_le (S : Constraints) (l : Nat) : listAt S l ≤ 12800 := by
  have := levelOf_rate_le S.m l
  simp only [listAt, modelLevel, FlockSoundness.Accounting.Level.listBound]
  calc 100 * 2 ^ (levelOf S.m l).rate ≤ 100 * 2 ^ 7 := by gcongr
    _ = 12800 := by norm_num

/-- **batch**: level 0's list against the batching coin's draws. -/
theorem batch_share (S : Constraints) : listAt S 0 * 2 ^ 120 ≤ 2 ^ 128 := by
  rw [listAt_zero]; norm_num

theorem samples_ratio (e L L' q : Nat)
    (h : ((L + L') * (2 * e) + L' * L' * ((q + 1) * (q + 1))) * 2 ^ 111 ≤ e * e) :
    ((L + L') * (2 * e ^ (2 * (q + 1) + 1)) + L' * L' * ((q + 1) * e ^ q * (e * ((q + 1) * e ^ q * e)))) *
      2 ^ 111 ≤ e ^ (2 * (q + 1) + 2) := by
  have e1 : ((L + L') * (2 * e ^ (2 * (q + 1) + 1)) + L' * L' * ((q + 1) * e ^ q * (e * ((q + 1) * e ^ q * e)))) *
      2 ^ 111 = (e ^ q * e ^ q * (e * e)) * (((L + L') * (2 * e) + L' * L' * ((q + 1) * (q + 1))) * 2 ^ 111) := by
    ring
  have e2 : e ^ (2 * (q + 1) + 2) = (e ^ q * e ^ q * (e * e)) * (e * e) := by ring
  rw [e1, e2]
  exact Nat.mul_le_mul_left _ h

/-- **samples**: level l's samples count against their draws. -/
theorem samples_share (S : Constraints) (small : S.m ≤ 35) (l : Nat) :
    samplesBound S.m (listAt S) (2 ^ 128) l * 2 ^ 111 ≤ (2 ^ 128) ^ (2 * (levelOf S.m (l + 1)).cols + 10) := by
  have hc := levelOf_cols_le S.m (l + 1)
  have hL := listAt_le S l
  have hL' := listAt_le S (l + 1)
  unfold samplesBound
  generalize (levelOf S.m (l + 1)).cols = c at hc ⊢
  rw [show c + 4 = (c + 3) + 1 by omega, show 2 * c + 10 = 2 * ((c + 3) + 1) + 2 by omega]
  dsimp only
  rw [show c + 3 + 1 - 1 = c + 3 by omega]
  refine samples_ratio _ _ _ _ ?_
  have hq : (c + 3 + 1) * (c + 3 + 1) ≤ 39 * 39 := Nat.mul_le_mul (by omega) (by omega)
  calc ((listAt S l + listAt S (l + 1)) * (2 * 2 ^ 128) + listAt S (l + 1) * listAt S (l + 1) *
        ((c + 3 + 1) * (c + 3 + 1))) * 2 ^ 111
      ≤ ((12800 + 12800) * (2 * 2 ^ 128) + 12800 * 12800 * (39 * 39)) * 2 ^ 111 := by gcongr
    _ ≤ 2 ^ 128 * 2 ^ 128 := by norm_num

theorem mcaUp_le (lv : FlockSoundness.Accounting.Level) (hr : lv.logInvRate ≤ 7) (hc : lv.logCols ≤ 35) :
    FlockSoundness.Accounting.mcaUp lv ≤ 2 ^ 97 := by
  unfold FlockSoundness.Accounting.mcaUp
  have h1 : (2 : ℚ) ^ (3 * lv.logInvRate + 2 + lv.logCols) ≤ 2 ^ 58 :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have h2 : (2 : ℚ) ^ (lv.logInvRate + 1) ≤ 2 ^ 8 := pow_le_pow_right₀ (by norm_num) (by omega)
  nlinarith

/-- **lanes**: level l's lane coins' count against their draws. -/
theorem lanes_share (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (l : Nat) (hl : l ≤ lastIndex S.m) :
    (lanesBound S l + listAt S l * ((levelOf S.m l).lanes *
      (2 * (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)))) * 2 ^ 150 ≤
        (2 ^ 128 * 2 ^ 128) ^ (levelOf S.m l).lanes := by
  have ok := (levels_good S.m h1 h2 l hl).1
  have hm := FlockSoundness.Accounting.mcaA_bounds _ ok.2.1 ok.2.2
  have hu := mcaUp_le (modelLevel (levelOf S.m l)) ok.2.1 (by simp only [modelLevel]; have := levelOf_cols_le S.m l; omega)
  have hF : ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ ≤ 2 ^ 97 := by
    refine Nat.floor_le_of_le (hm.2.trans ?_)
    exact_mod_cast hu
  have hk : (levelOf S.m l).lanes ≤ 6 :=
    levelOf_prop (fun lv => lv.lanes ≤ 6) S.m l (by simp) fun j _ => by
      simp only [levelAt, firstLanes]; split_ifs <;> omega
  have hk1 : 1 ≤ (levelOf S.m l).lanes := by
    have h3 : 3 ≤ levelsAt S.m := by unfold levelsAt; split_ifs <;> omega
    have hlt : l < levelsAt S.m := by
      have := hl; rw [lastIndex, length_schedule] at this; omega
    have := lanesAt_pos S.m l
    rwa [levelOf, schedule_getD S.m l hlt]
  have hL := listAt_le S l
  unfold lanesBound
  generalize (levelOf S.m l).lanes = k at hk hk1 ⊢
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  rw [Nat.add_sub_cancel]
  have h64 : 2 ^ (j + 1) - 1 ≤ 64 := by
    have : 2 ^ (j + 1) ≤ 2 ^ 6 := Nat.pow_le_pow_right (by norm_num) hk
    omega
  have e : ((2 ^ (j + 1) - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ * (2 ^ 128 * 2 ^ 128) ^ j +
      listAt S l * ((j + 1) * (2 * (2 ^ 128 * 2 ^ 128) ^ j))) * 2 ^ 150 =
      (2 ^ 128 * 2 ^ 128) ^ j * (((2 ^ (j + 1) - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ +
        listAt S l * ((j + 1) * 2)) * 2 ^ 150) := by ring
  rw [e, pow_succ ((2 : Nat) ^ 128 * 2 ^ 128) j]
  refine Nat.mul_le_mul_left _ ?_
  calc ((2 ^ (j + 1) - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ + listAt S l * ((j + 1) * 2)) * 2 ^ 150
      ≤ (64 * 2 ^ 97 + 12800 * (7 * 2)) * 2 ^ 150 := by gcongr; omega
    _ ≤ 2 ^ 128 * 2 ^ 128 := by norm_num

/-- The front's count is its coefficients' sum times its draws, over q: each event's degree at one coin. -/
theorem frontBound_mul (S : Constraints) (q : Nat) (h1 : 22 ≤ S.m) (hc : 1 ≤ S.claims) :
    frontBound S q * q = (2 * (S.m - 13) + 127 + 2 * (S.m - 6) + S.blocksLog + 1 + 2 * (S.kLog - 6) + 63 +
      7 * S.claims + 1) * frontCount S q := by
  have six := S.six
  have hm : S.m = S.blocksLog + S.kLog := rfl
  have r1 : q ^ (S.m - 13) = q ^ (S.m - 14) * q := by rw [← pow_succ]; congr 1; omega
  have r5 : (q ^ 7) ^ S.claims = (q ^ 7) ^ (S.claims - 1) * q ^ 7 := by rw [← pow_succ]; congr 1; omega
  have r6 : q ^ S.claims = q ^ (S.claims - 1) * q := by rw [← pow_succ]; congr 1; omega
  unfold frontBound frontCount
  simp only [r1, r5, r6]
  rcases Nat.eq_zero_or_pos S.blocksLog with hb | hb <;> rcases Nat.eq_zero_or_pos (S.kLog - 6) with hj | hj
  · omega
  · have r2 : q ^ (S.m - 6) = q ^ (S.kLog - 6 - 1) * q := by rw [← pow_succ]; congr 1; omega
    have r3 : q ^ (S.m - 6 - 1) = q ^ (S.kLog - 6 - 1) := by congr 1; omega
    have r7 : q ^ (S.kLog - 6) = q ^ (S.kLog - 6 - 1) * q := by rw [← pow_succ]; congr 1; omega
    simp only [r2, r3, r7, hb]
    ring
  · have r2 : q ^ (S.m - 6) = q ^ (S.blocksLog - 1) * q := by rw [← pow_succ]; congr 1; omega
    have r3 : q ^ (S.m - 6 - 1) = q ^ (S.blocksLog - 1) := by congr 1; omega
    simp only [r2, r3, hj, pow_zero, zero_mul, Nat.zero_sub, mul_zero]
    ring
  · have r2 : q ^ (S.m - 6) = q ^ (S.blocksLog - 1) * q ^ (S.kLog - 6 - 1) * q * q := by
      rw [← pow_add, ← pow_succ, ← pow_succ]; congr 1; omega
    have r3 : q ^ (S.m - 6 - 1) = q ^ (S.blocksLog - 1) * q ^ (S.kLog - 6 - 1) * q := by
      rw [← pow_add, ← pow_succ]; congr 1; omega
    have r7 : q ^ (S.kLog - 6) = q ^ (S.kLog - 6 - 1) * q := by rw [← pow_succ]; congr 1; omega
    simp only [r2, r3, r7]
    ring

/-- **front**: the front's count against its draws, at regions at most 2^10. -/
theorem front_share (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (regions : S.regions.length ≤ 2 ^ 10) :
    frontBound S (2 ^ 128) * 2 ^ 113 ≤ frontCount S (2 ^ 128) := by
  have six := S.six
  have hm : S.m = S.blocksLog + S.kLog := rfl
  have hc : S.claims = 2 + 2 * S.regions.length := rfl
  have e := frontBound_mul S (2 ^ 128) h1 (by omega)
  have hC : (2 * (S.m - 13) + 127 + 2 * (S.m - 6) + S.blocksLog + 1 + 2 * (S.kLog - 6) + 63 + 7 * S.claims + 1) *
      2 ^ 113 ≤ 2 ^ 128 := by
    have : 2 * (S.m - 13) + 127 + 2 * (S.m - 6) + S.blocksLog + 1 + 2 * (S.kLog - 6) + 63 + 7 * S.claims + 1 ≤
      2 ^ 15 := by omega
    calc _ ≤ 2 ^ 15 * 2 ^ 113 := Nat.mul_le_mul_right _ this
      _ = 2 ^ 128 := by norm_num
  have key : frontBound S (2 ^ 128) * 2 ^ 113 * 2 ^ 128 ≤ frontCount S (2 ^ 128) * 2 ^ 128 := by
    calc frontBound S (2 ^ 128) * 2 ^ 113 * 2 ^ 128 = frontBound S (2 ^ 128) * 2 ^ 128 * 2 ^ 113 := by ring
      _ = (2 * (S.m - 13) + 127 + 2 * (S.m - 6) + S.blocksLog + 1 + 2 * (S.kLog - 6) + 63 + 7 * S.claims + 1) *
          2 ^ 113 * frontCount S (2 ^ 128) := by rw [e]; ring
      _ ≤ 2 ^ 128 * frontCount S (2 ^ 128) := Nat.mul_le_mul_right _ hC
      _ = frontCount S (2 ^ 128) * 2 ^ 128 := by ring
  exact Nat.le_of_mul_le_mul_right key (by positivity)

/-- Each level's queries' term, rationally, against 2^-103: by `decide` over the fourteen m. -/
theorem queryUp_check : ∀ m < 36, 22 ≤ m → ∀ l < 7, l ≤ lastIndex m →
    FlockSoundness.Accounting.queryUp (modelLevel (levelOf m l)) * 2 ^ 103 * 2048 ≤ 2047 := by
  decide +kernel

theorem alpha_check : ∀ m < 36, ∀ l < 7, Nat.log2 ((levelOf m l).queries - 1) + 1 ≤ 9 := by
  decide +kernel

/-- The positions the deployed radius leaves out, against the model's `√ρ + η`. -/
theorem outside_radAt (S : Constraints) (l : Nat) :
    (((2 ^ (levelOf S.m l).d - (radAt S l + 1) : ℕ)) : ℝ) ≤
      (2 : ℝ) ^ (levelOf S.m l).d * (Real.sqrt (modelLevel (levelOf S.m l)).rate + FlockSoundness.Accounting.eta) := by
  have hfl := Nat.lt_floor_add_one ((2 : ℝ) ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius)
  have hrad : (radAt S l : ℝ) = (⌊(2 : ℝ) ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius⌋₊ : ℝ) := rfl
  unfold FlockSoundness.Accounting.Level.radius at hfl hrad
  have hs := Real.sqrt_nonneg (modelLevel (levelOf S.m l)).rate
  have he : (0 : ℝ) ≤ FlockSoundness.Accounting.eta := by unfold FlockSoundness.Accounting.eta; norm_num
  by_cases h : radAt S l + 1 ≤ 2 ^ (levelOf S.m l).d
  · rw [Nat.cast_sub h]
    push_cast
    rw [hrad]
    nlinarith
  · rw [Nat.sub_eq_zero_of_le (by omega)]
    push_cast
    positivity

/-- **queries**: level l's queries' count against their draws, at L ≤ 12800 tables listed. -/
theorem queries_share_at (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (l : Nat) (hl : l ≤ lastIndex S.m)
    (Lt : Nat) (hLt : Lt ≤ 12800) :
    queriesBound S (radAt S) (2 ^ 128) Lt l * 2 ^ 103 ≤ (2 ^ 128) ^ (slotCount S l + alphaCount S l + 1) := by
  have hl7 : l < 7 := by have := lastIndex_le S.m; omega
  have ok := (levels_good S.m h1 h2 l hl).1
  have check := queryUp_check S.m (by omega) h1 l hl7 hl
  have hq := FlockSoundness.Accounting.queryError_le _ ok.2.1
  have hK9 : alphaCount S l ≤ 9 := alpha_check S.m (by omega) l hl7
  have hx := outside_radAt S l
  obtain ⟨K, hK⟩ : ∃ K, alphaCount S l = K + 1 := ⟨_, rfl⟩
  rw [hK] at hK9 ⊢
  unfold queriesBound
  rw [hK, slotCount_eq]
  set Q := (levelOf S.m l).queries
  set d := (levelOf S.m l).d
  set x := 2 ^ d - (radAt S l + 1)
  set u := (FlockSoundness.Accounting.queryUp (modelLevel (levelOf S.m l)) : ℝ)
  have hd : (0 : ℝ) < 2 ^ d := by positivity
  have hT : ((((2 ^ 128 * x) ^ Q / (2 ^ d) ^ Q : ℕ)) : ℝ) ≤ ((2 : ℝ) ^ 128) ^ Q * u := by
    calc ((((2 ^ 128 * x) ^ Q / (2 ^ d) ^ Q : ℕ)) : ℝ) ≤ (((2 ^ 128 * x) ^ Q : ℕ) : ℝ) / (((2 ^ d) ^ Q : ℕ) : ℝ) :=
          Nat.cast_div_le
      _ = ((2 : ℝ) ^ 128) ^ Q * ((x : ℝ) / 2 ^ d) ^ Q := by push_cast; rw [div_pow, mul_pow]; ring
      _ ≤ ((2 : ℝ) ^ 128) ^ Q * (Real.sqrt (modelLevel (levelOf S.m l)).rate +
          FlockSoundness.Accounting.eta) ^ Q := by
        gcongr
        rw [div_le_iff₀ hd]; linarith
      _ ≤ ((2 : ℝ) ^ 128) ^ Q * u := by
        gcongr
        exact hq
  have hu : u * 2 ^ 103 * 2048 ≤ 2047 := by
    have h := (Rat.cast_le (K := ℝ)).mpr check
    push_cast at h
    exact h
  have hu0 : 0 ≤ u := by
    have := FlockSoundness.Accounting.queryError_le _ ok.2.1
    refine le_trans ?_ this
    unfold FlockSoundness.Accounting.Level.queryError FlockSoundness.Accounting.eta
    positivity
  have hLr : (Lt : ℝ) ≤ 12800 := by exact_mod_cast hLt
  have hKr : (K : ℝ) ≤ 8 := by exact_mod_cast (by omega : K ≤ 8)
  set T : ℝ := (((2 ^ 128 * x) ^ Q / (2 ^ d) ^ Q : ℕ) : ℝ) with hTdef
  set N : ℝ := (2 : ℝ) ^ 128 with hN
  suffices H : ((T * N ^ (K + 1) + N ^ Q * ((K + 1 : ℝ) * N ^ (K + 1 - 1))) * N +
      (1 + (Lt : ℝ)) * N ^ (Q + (K + 1))) * 2 ^ 103 ≤ N ^ (Q + (K + 1) + 1) by
    rw [hTdef, hN] at H
    exact_mod_cast H
  rw [Nat.add_sub_cancel]
  have hNp : 0 < N := by positivity
  have hT' : T * N ^ (K + 1) * N ≤ N ^ Q * u * N ^ (K + 1) * N := by gcongr
  have hsmall : (u * N + (K + 1) + (1 + Lt)) * 2 ^ 103 ≤ N := by
    rw [hN]; nlinarith
  calc ((T * N ^ (K + 1) + N ^ Q * ((K + 1 : ℝ) * N ^ K)) * N + (1 + (Lt : ℝ)) * N ^ (Q + (K + 1))) * 2 ^ 103
      ≤ ((N ^ Q * u * N ^ (K + 1) * N + N ^ Q * ((K + 1 : ℝ) * N ^ K) * N) +
        (1 + (Lt : ℝ)) * N ^ (Q + (K + 1))) * 2 ^ 103 := by nlinarith
    _ = (N ^ Q * N ^ K * N) * ((u * N + (K + 1) + (1 + Lt)) * 2 ^ 103) := by ring
    _ ≤ (N ^ Q * N ^ K * N) * N := by gcongr
    _ = N ^ (Q + (K + 1) + 1) := by ring

/-! ## The deployed errors are small -/

/-- **The deployed errors are at most a 2^-200 fraction of the tuples** (`Numbers`), over the link points
    `((2^128)^(24+b))^2`, the repetitions' coins `frontCount · Π drawnCount` and any number K of seeds, for every m
    from 22 to 35. Hypotheses by kind. Of the parameters: `large`, `small`. Of the statement: `regions`. -/
theorem errors_small (S : Constraints) (large : 22 ≤ S.m) (small : S.m ≤ 35) (regions : S.regions.length ≤ 2 ^ 10)
    (K : Nat) :
    Numbers (errors S) (((2 ^ 128) ^ (24 + S.blocksLog)) ^ 2)
      (frontCount S (2 ^ 128) * ((openingSlots S).map (drawnCount S (2 ^ 128))).prod) K (listAt S 0) :=
  errors_small_of S small (front_share S large small regions) (batch_share S)
    (fun l hl => lanes_share S large small l hl) (fun l _ => samples_share S small l)
    (fun l hl => queries_share_at S large small l hl.le _ (listAt_le S _))
    (queries_share_at S large small _ le_rfl 1 (by norm_num)) K

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat) {Digest : Type} [DecidableEq Digest]
  (digest : Codec Digest) (digestBits : Nat) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- **Flock's soundness on its conversation at the deployed parameters, with its error at most a 2^-200 fraction of
    the tuples**: `conversation_sound_exhaustive_deployed`, and its errors' bound over the counts it is stated at (the
    link points, the repetitions' coins and the seeds) is at most 2^-200 of their product (`Numbers`), so the accepted
    tuples off the extracted openings number at most 2^-200 of the tuples plus the separately counted events.
    Hypotheses by kind. Of the parameters: `large`, `small`. Of the statement: `narrow`, `ports`. -/
theorem conversation_sound_deployed_small (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10)
    (seeds : List (List (SessionCoins F128 (Constructions.FlockTyped.constraints C s least)))) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D RowOp.eval commit
      (Constructions.FlockTyped.constraints C · least)
      lagrange skip pinned packing omega node leaf saltBits low s
      (draws (draws coinList (24 + (Constructions.FlockTyped.constraints C s least).blocksLog)) 2)
      (runCoins D commit (Constructions.FlockTyped.constraints C · least) s coinList) seeds (fun _ => True)
      (errors (Constructions.FlockTyped.constraints C s least))
      (listAt (Constructions.FlockTyped.constraints C s least) 0) ∧
    Numbers (errors (Constructions.FlockTyped.constraints C s least))
      (draws (draws coinList (24 + (Constructions.FlockTyped.constraints C s least).blocksLog)) 2).length
      (runCoins D commit (Constructions.FlockTyped.constraints C · least) s coinList).length seeds.length
      (listAt (Constructions.FlockTyped.constraints C s least) 0) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  refine ⟨conversation_sound_exhaustive_deployed C coin numberBits digest digestBits node leaf saltBits s least large
    small narrow seeds, ?_⟩
  rw [length_linkPoints, length_runCoins]
  exact errors_small _ h1 h2 (by simp only [Constructions.FlockTyped.constraints, List.length_map, List.length_finRange]; exact ports) _

/-- The constraints of a circuit statement. -/
local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- **Flock's knowledge soundness in shares at the deployed parameters, for any prover, with no `Prop` still to be
    proved**, at circuit statements: `knowledge_sound_deployed` with its count bound's share 2^-200 of the draws proved
    (`errors_small`). The extractor's running time is not bounded: it searches every table. Hypotheses by kind. Of the
    parameters: `large`, `small` (`least`). Of the statement: `narrow`, `ports`. Of the draws: `some`, at least one
    rerun. -/
theorem knowledge_sound (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (some : 0 < reruns) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := response coin numberBits digest digestBits D commit (circuitOf C · least) s
    let draws := seededDraws points coins (seqs (sessions points coins) reruns)
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned)
        (packing := packing) (ω := omega) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D)
        (commit := commit) (constraints := (circuitOf C · least)) s m t.1) (fun _ => True)
      (fun σ _ event => (hits draws event : ℝ) ≤
        (2 : ℝ) ^ (-200 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
        reruns * (sessions points coins).length ^ (reruns - 1) *
          (hits (Transfer.pairs (sessions points coins) (sessions points coins))
            (fun w => (collide lagrange skip pinned packing omega node leaf saltBits low S false (w.1, respond σ w.1)
              (w.2, respond σ w.2)).isSome) : ℝ) +
        (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) * draws.length +
        (seqs (sessions points coins) reruns).length *
          unboundBound lagrange skip pinned packing omega node leaf saltBits low S (respond σ)
            (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1))) (sessions points coins)) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  refine knowledge_sound_deployed C coin numberBits digest digestBits node leaf saltBits s least large small narrow
    reruns some ?_
  rw [length_linkPoints, length_runCoins]
  exact errors_small _ h1 h2
    (by simp only [Constructions.FlockTyped.constraints, List.length_map, List.length_finRange]; exact ports) _

end Constructions.FlockTyped.Deployed
