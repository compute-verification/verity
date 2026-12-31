module

public import Proofs.Constructions.FlockTyped.OpeningMaskedLanes

/-! The lane count on authenticated masked openings. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

/-- Count a lane sequence once if any continuation can lose the
invariant. No pool past the incoming word is fixed. -/
theorem hidden_lane_pool {ι F Digest : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]
    [DecidableEq F] [DecidableEq Digest]
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (elements : List (Wide F)) (nodup : elements.Nodup) (rad L : ℕ → ℕ)
    (l : ℕ) (pos : 0 < l) (hl : l ≤ lastIndex S.m)
    (lists : ListSize packing ω S rad L)
    (loss : ℕ → ℕ) (fold : LanesFold packing ω S rad
      (fun j => seqs elements (levelOf S.m j).lanes) loss)
    (pool : ι → ℕ → List (Entry Digest))
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (same : ∀ x y, (c x).opening.point = (c y).opening.point ∧
      (c x).opening.batch = (c y).opening.batch ∧ (c x).pair = (c y).pair ∧
      (c x).opening.folds.take l = (c y).opening.folds.take l)
    (pools : ∀ x y j, j ≤ l → pool x j = pool y j)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y))
    (bit : ∀ x, (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b
      (r x) (c x) (o x)).2.2 = true) :
    let sch := hiddenSchedule S.m
    let lv := fun j => sch.getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let levels := fun x => checkedLevels low sch cap
      ((r x).folds.modifyHead fun f => { f with rounds := [] }) (c x).opening
    let word := fun x => hiddenWord node leaf saltBits S cap (r x) (pool x)
    let n := (levelOf S.m l).lanes
    (∀ x j, j < sch.length → ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool x j) (entries (levels x) (o x))) →
    hits (seqs elements n) (fun t => ∃ x, laneCoins S (c x).opening l = t ∧
      HiddenDoomed packing ω low padding S rep rad (word x) b (r x) (c x) (o x) l ∧
      ¬ HiddenLanesDoomed packing ω low padding S rep rad (word x) b (r x) (c x) (o x) l) ≤
      loss l + L l * (n * (2 * elements.length ^ (n - 1))) := by
  intro sch lv size levels word n agree
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨ref, _⟩
  let W := fun x => weightAt ω low S b (c x).opening l lv
  let state := fun x => hiddenBefore packing ω low padding S rep (r x) (c x) (o x) l
  let rs := fun x => laneCoins S (c x).opening l
  let ms := fun x => laneMessages S ⟨(r x).value, (r x).first, (r x).folds, (r x).last, (r x).word⟩ l
  refine (hits.mono _ ?_).trans (lanes_prefix packing ω S rad L l hl (word ref l) (W ref)
    (hidden_weight_size ω low S b _ h1 h2 (fit ref) l hl) lists elements nodup loss fold
    (state ref).claim rs ms ?_)
  · rintro _ ⟨x, rfl, pre, lost⟩
    obtain ⟨point, batch, pair, prior⟩ := same x ref
    obtain ⟨eq, hw, hs⟩ := hidden_pool_fixed node leaf saltBits S cap coin bits digest width packing ω low
      padding rep b pool c r o fit shape order bit l pos hl agree x ref point batch pair prior (pools x ref)
    change word x l = word ref l at eq
    change W x = W ref at hw
    change state x = state ref at hs
    rw [← eq, ← hw, ← hs]
    refine ⟨pre, x, rfl, (hidden_lane_length ω packing.pack low padding node leaf saltBits rep cap b
      (r x) (c x) (o x) (bit x) l pos hl).symm.le, ?_⟩
    by_contra h
    rw [HiddenLanesDoomed, ite_eq_right pos.ne'] at lost
    exact lost ⟨Classical.byContradiction fun nf => h (.inl nf), fun g near eq => h (.inr ⟨g, near, eq⟩)⟩
  · intro x y
    obtain ⟨point, batch, pair, prior⟩ := same x y
    exact hidden_suffix_lane_order coin bits digest width _ _ _ _ (fit x) (fit y) (shape x) (shape y)
      point batch pair (order x y) l pos hl prior

end Constructions.FlockTyped
