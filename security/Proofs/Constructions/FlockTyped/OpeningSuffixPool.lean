module

public import Proofs.Constructions.FlockTyped.OpeningSuffixRows
public import Proofs.Constructions.FlockTyped.OpeningTerminalBound

/-! The intermediate sample and query count for authenticated masked openings. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- Hold the history through the current cap fixed. An arbitrary family
of continuations can contribute at most the ordinary sample and query
bound. Only the pools up to and including that cap must agree. -/
theorem hidden_suffix_pool {ι F Digest : Type} [Field F] [CharP F 2] [Extension F]
    [DecidableEq F] [DecidableEq Digest]
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (elements : List F) (nodup : elements.Nodup) (rad L : ℕ → ℕ)
    (l : ℕ) (pos : 0 < l) (hl : l < lastIndex S.m)
    (lists : ListSize packing ω S rad L)
    (uniform : ∀ t ≤ (levelOf S.m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (pool : ι → ℕ → List (Entry Digest))
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (same : ∀ x y, sameCapPrefix l (c x) (c y))
    (pools : ∀ x y j, j ≤ l + 1 → pool x j = pool y j)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y))
    (bit : ∀ x, (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x)).2.2 = true) :
    let sch := hiddenSchedule S.m
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let levels := fun x => checkedLevels low sch cap
      ((r x).folds.modifyHead fun f => { f with rounds := [] }) (c x).opening
    let word := fun x => hiddenWord node leaf saltBits S cap (r x) (pool x)
    let fc := fun x => foldCoinsAt (c x).opening l
    (∀ x j, j < sch.length → ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool x j) (entries (levels x) (o x))) →
    hits (suffixDraws elements S l) (fun t => ∃ x, (fc x).samples = t.1 ∧
      (fc x).query = toQueryCoins (slotCount S l) (alphaCount S l) t.2 ∧
      HiddenLanesDoomed packing ω low padding S rep rad (word x) b (r x) (c x) (o x) l ∧
      ¬ HiddenDoomed packing ω low padding S rep rad (word x) b (r x) (c x) (o x) (l + 1)) ≤
      suffixBound elements S rad l (L (l + 1)) := by
  intro sch lv size levels word fc agree
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨ref, _⟩
  let W := fun x => weightAt ω low S b (c x).opening l lv
  let state := fun x => hiddenBefore packing ω low padding S rep (r x) (c x) (o x) l
  let f := fun x => (r x).folds.getD l ⟨[], [], [], (0, 0)⟩
  let rows := fun x => (o x).getD l ⟨[], [], []⟩
  have valid : l < levelsAt S.m - 1 := by simpa only [lastIndex, length_schedule] using hl
  have ic (x) : l < (c x).opening.folds.length := by rw [(fit x).2.1, hiddenSchedule_length]; exact valid
  have ir (x) : l < (r x).folds.length := by rw [(shape x).2.1]; exact valid
  have coins (x) : fc x = (c x).opening.folds[l]'(ic x) := by
    simp [fc, foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (ic x)]
  have msg (x) : f x = (r x).folds[l]'(ir x) := by
    simp [f, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (ir x)]
  have fixed (x) : word x l = word ref l ∧ W x = W ref ∧ state x = state ref := by
    obtain ⟨point, batch, pair, prior, _⟩ := same x ref
    exact hidden_pool_fixed node leaf saltBits S cap coin bits digest width packing ω low padding rep b
      pool c r o fit shape order bit l pos hl.le agree x ref point batch pair prior
      (fun j hj => pools x ref j (by omega))
  have next (x) : word x (l + 1) = word ref (l + 1) := by
    have h := hidden_cap_order coin bits digest width _ _ _ _ (fit x) (fit ref) (shape x)
      (shape ref) (order x ref) l valid (same x ref)
    simp only [word, hiddenWord, List.getD_eq_getElem?_getD, List.getElem?_cons_succ,
      pools x ref (l + 1) le_rfl]
    simp only [List.getD_eq_getElem?_getD] at h
    rw [h]
  refine (hits.mono _ ?_).trans (suffix_level_bound packing ω low coin bits digest width elements nodup S
    rad L h1 h2 l hl lists uniform (word ref l) (word ref (l + 1)) (W ref)
    (hidden_weight_size ω low S b _ h1 h2 (fit ref) l hl.le) (state ref) fc f rows ?_ ?_
    (fun x y => (same x y).2.2.2.2) ?_ ?_)
  · rintro t ⟨x, sa, qt, bad, good⟩
    obtain ⟨eq, hw, hs⟩ := fixed x
    refine ⟨x, sa, qt, ?_⟩
    rw [← eq, ← next x, ← hw, ← hs]
    simp only [HiddenLanesDoomed, pos.ne', laneCoins, laneMessages, hl, ↓reduceIte] at bad
    rw [hidden_next_iff packing ω low padding S rep rad (word x) b _ _ _ (shape x) (fit x) l pos hl] at good
    exact ⟨bad.1, bad.2, good⟩
  · intro x
    rw [coins]
    exact hidden_fold_fits _ (fit x) l pos (ic x)
  · intro x
    rw [msg]
    have h := (shape x).2.2.1 l (ir x)
    exact ⟨h.1 pos, h.2⟩
  · intro x y
    rw [coins, coins, msg, msg]
    obtain ⟨point, batch, pair, prior, _⟩ := same x y
    exact hidden_fold_at coin bits digest width (S := S) _ _ _ _ point batch pair (order x y)
      l pos valid prior (ic x) (ic y) (ir x) (ir y)
  · intro x
    rw [← (fixed x).1]
    have lt : l < (hiddenSchedule S.m).length - 1 := by rw [hiddenSchedule_length]; exact valid
    have h := hidden_rows_recovered ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x) (pool x) (bit x) (agree x) l (by omega)
    simp only [lt, ↓reduceIte, hidden_level_eq S.m l pos (by omega), pos.ne', Nat.add_zero] at h
    simp only [word, hiddenWord, hidden_level_eq S.m l pos (by omega), pos.ne', ↓reduceIte, Nat.add_zero]
    exact h

end Constructions.FlockTyped
