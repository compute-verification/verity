module

public import Proofs.Constructions.FlockTyped.OpeningSuffixPrefix
public import Proofs.Constructions.FlockTyped.OpeningHiddenRows

/-! Earlier authenticated rows are fixed by the challenge prefix and
the pools for the already committed words. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} [Field F] [Extension F] [DecidableEq F] [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
  (S : Constraints) (cap : List Digest)

/-- The words read at masked levels, including the four extra words
per row at level zero. -/
def hiddenWord (r : HiddenResponse Digest F F) (pool : ℕ → List (Entry Digest)) (j : ℕ) :=
  let lv := (hiddenSchedule S.m).getD j noLevel
  recoveredWord node leaf saltBits ((cap :: r.folds.map (·.cap)).getD j []) lv
    (2 ^ lv.lanes + if j = 0 then extraLanes else 0) (pool j)

omit [Field F] [Extension F] [DecidableEq F] in
theorem hiddenWord_fixed (u v : HiddenResponse Digest F F) (p q : ℕ → List (Entry Digest))
    (l : ℕ) (folds : u.folds.take l = v.folds.take l) (j : ℕ) (hj : j ≤ l) (same : p j = q j) :
    hiddenWord node leaf saltBits S cap u p j = hiddenWord node leaf saltBits S cap v q j := by
  unfold hiddenWord
  rw [same]
  cases j with
  | zero => rfl
  | succ i =>
    have eq : u.folds[i]? = v.folds[i]? := by
      simpa only [List.getElem?_take_of_lt (show i < l by omega)] using congrArg (fun xs => xs[i]?) folds
    simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_map, eq]

/-- No current challenge is fixed. Agreement on the pools through l
suffices to identify the word at l and the state that enters it. -/
theorem hidden_pool_fixed {ι : Type}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (rep : ℕ) (b : Batched F F S) (pool : ι → ℕ → List (Entry Digest))
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y))
    (bit : ∀ x, (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x)).2.2 = true)
    (l : ℕ) (pos : 0 < l) (hl : l ≤ lastIndex S.m) :
    let sch := hiddenSchedule S.m
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let levels := fun x => checkedLevels low sch cap
      ((r x).folds.modifyHead fun f => { f with rounds := [] }) (c x).opening
    let word := fun x => hiddenWord node leaf saltBits S cap (r x) (pool x)
    let W := fun x => weightAt ω low S b (c x).opening l lv
    let state := fun x => hiddenBefore packing ω low padding S rep (r x) (c x) (o x) l
    (∀ x j, j < sch.length → ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool x j) (entries (levels x) (o x))) →
    ∀ x y, (c x).opening.point = (c y).opening.point → (c x).opening.batch = (c y).opening.batch →
      (c x).pair = (c y).pair → (c x).opening.folds.take l = (c y).opening.folds.take l →
      (∀ j ≤ l, pool x j = pool y j) → word x l = word y l ∧ W x = W y ∧ state x = state y := by
  intro sch lv size levels word W state agree x y point batch pair prior pools
  have folds := (hidden_folds_fixed coin bits digest width _ _ _ _ (fit x) (fit y) (shape x) (shape y)
    point batch pair (order x y) l pos prior).2.2.2
  have words (j : ℕ) (hj : j ≤ l) : word x j = word y j :=
    hiddenWord_fixed node leaf saltBits S cap _ _ _ _ l folds j hj (pools j hj)
  refine ⟨words l le_rfl, hidden_prefix_fixed coin bits digest width packing ω low padding rep b
    _ _ _ _ _ _ (fit x) (fit y) (shape x) (shape y) point batch pair (order x y) l pos prior ?_⟩
  intro j hj
  have lt : j < (hiddenSchedule S.m).length - 1 := by
    rw [hiddenSchedule_length]
    simp only [lastIndex, length_schedule] at hl
    omega
  have rows (z : ι) : ((o z).getD j ⟨[], [], []⟩).rows =
      (positions low (lv j) (foldCoinsAt (c z).opening j).query.queries).map (word z j) := by
    have h := (hidden_rows_recovered ω packing.pack low padding node leaf saltBits S rep cap b
      (r z) (c z) (o z) (pool z) (bit z) (agree z) j (by omega)).1
    rw [ite_eq_left lt] at h
    exact h
  have eq : (c x).opening.folds[j]? = (c y).opening.folds[j]? := by
    simpa only [List.getElem?_take_of_lt hj] using congrArg (fun xs => xs[j]?) prior
  rw [rows x, rows y, words j hj.le]
  simp only [foldCoinsAt, List.getD_eq_getElem?_getD, eq]

end Constructions.FlockTyped
