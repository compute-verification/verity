module

public import Proofs.Constructions.FlockTyped.OpeningTerminalBound

/-! The final query error on actual verifier runs with recovered rows. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- Fix the history through the final lanes and one comparison pool per cap.
Among all successful continuations with agreeing authenticated rows, count
the query blocks for which no nearby fold explains the lane claim. -/
theorem hidden_terminal_pool {ι F Digest : Type} [Field F] [CharP F 2] [Extension F]
    [DecidableEq F] [DecidableEq Digest]
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (elements : List F) (nodup : elements.Nodup) (rad : ℕ → ℕ)
    (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (pool : ℕ → List (Entry Digest))
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (same : ∀ x y, (c x).opening.point = (c y).opening.point ∧
      (c x).opening.batch = (c y).opening.batch ∧ (c x).pair = (c y).pair ∧
      (c x).opening.folds = (c y).opening.folds ∧ (c x).opening.rounds = (c y).opening.rounds)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y))
    (bit : ∀ x, (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x)).2.2 = true)
    (hold : ∀ x, Hold (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x)).2.1) :
    let sch := hiddenSchedule S.m
    let R := sch.length - 1
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let levels := fun x => checkedLevels low sch cap
      ((r x).folds.modifyHead fun f => { f with rounds := [] }) (c x).opening
    let word := fun x => recoveredWord node leaf saltBits
      ((cap :: (r x).folds.map (·.cap)).getD R []) (lv R) (size R) (pool R)
    let W := fun x => weightAt ω low S b (c x).opening R lv
    let A := fun x => (lanes (hiddenBefore packing ω low padding S rep (r x) (c x) (o x) R).claim
      (r x).last (c x).opening.rounds).1
    let Q := slotCount S (lastIndex S.m)
    let K := alphaCount S (lastIndex S.m)
    (∀ x j, j < sch.length → ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool j) (entries (levels x) (o x))) →
    hits (draws elements (Q + K + 1)) (fun t => ∃ x,
      (c x).opening.query = toQueryCoins Q K t ∧
      Folds packing ω S rad (word x) (lastIndex S.m) (W x) (c x).opening.rounds ∧
      ∀ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) (word x) g →
        A x ≠ (foldedAt (W x) (c x).opening.rounds g).inner) ≤
      queriesBound S rad elements.length 1 (lastIndex S.m) := by
  intro sch R lv size levels word W A Q K agree
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨x, _, folds, off⟩
  have index : R = lastIndex S.m := by simp [R, sch, lastIndex, length_schedule, hiddenSchedule_length]
  have dim : (W x).size = 2 ^ ((levelOf S.m (lastIndex S.m)).lanes + (levelOf S.m (lastIndex S.m)).cols) := by
    unfold W
    rw [index]
    exact hidden_weight_size ω low S b _ h1 h2 (fit x) _ le_rfl
  have len : (c x).opening.rounds.length = (levelOf S.m (lastIndex S.m)).lanes := by
    have pos := levelsAt_ge S.m
    rw [levelOf, lastIndex, length_schedule, schedule_getD _ _ (by omega)]
    simpa only [levelAt, show levelsAt S.m - 1 ≠ 0 by omega, ↓reduceIte] using (fit x).2.2.2.1
  refine (hits.mono _ ?_).trans (hidden_queries_last packing ω low coin bits digest width elements nodup S rad
    (word x) (W x) (c x).opening.rounds (A x) dim len folds off uniform c r
    (fun a d => ⟨(same a d).1, (same a d).2.1, (same a d).2.2.1, (same a d).2.2.2.1⟩)
    (fun a => (same a x).2.2.2.2) order)
  rintro t ⟨y, query, _, _⟩
  obtain ⟨pt, batch, pair, prior, rounds⟩ := same y x
  have eq := hidden_follows_eq coin bits digest width S _ _ _ _ (fit y) (shape y) (shape x)
    pt batch pair prior rounds (order y x)
  have rows := fun z => hidden_rows_recovered ω packing.pack low padding node leaf saltBits S rep cap b
    (r z) (c z) (o z) pool (bit z) (agree z)
  have fixed : ∀ j < levelsAt S.m - 1,
      ((o y).getD j ⟨[], [], []⟩).rows = ((o x).getD j ⟨[], [], []⟩).rows := by
    intro j hj
    have lt : j < (hiddenSchedule S.m).length - 1 := by rw [hiddenSchedule_length]; exact hj
    rw [(rows y j (by omega)).1, (rows x j (by omega)).1]
    simp only [lt, ↓reduceIte, eq, foldCoinsAt, prior]
  obtain ⟨_, hw, ha⟩ := hidden_terminal_fixed packing ω low padding S rep coin bits digest width b
    _ _ _ _ _ _ (fit y) (shape y) (shape x) pt batch pair prior rounds (order y x) fixed
  change W y = W x at hw
  change A y = A x at ha
  have wordEq : word y = word x := by simp only [word, eq]
  refine ⟨y, query, ?_⟩
  rw [← wordEq, ← hw, ← rounds, ← ha]
  exact hidden_terminal packing ω low padding node leaf saltBits S rep cap b (r y) (c y) (o y)
    pool h1 h2 (fit y) (bit y) (hold y) (agree y)

end Constructions.FlockTyped
