module

public import Proofs.Constructions.FlockTyped.OpeningLanesCount
public import constructions.FlockTyped.OpeningHidden
public import Proofs.Constructions.FlockTyped.MaskedStrategy

/-! The masked verifier stores no message after its final lane challenge.
Its claim still performs exactly the usual lane rounds. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} [Field F] [Extension F]

private theorem lanes_finish (s : Wide F × Said F) (ms : List (Said F)) (rs : List (Wide F))
    (last : Wide F) (len : ms.length = rs.length) :
    (lanes (A := F) s (ms ++ [(0, 0)]) (rs ++ [last])).1 =
      lane (A := F) (lanes (A := F) s ms rs).1 (lanes (A := F) s ms rs).2 last := by
  induction ms generalizing s rs with
  | nil => cases rs <;> first | rfl | simp at len
  | cons m ms ih =>
    cases rs with
    | nil => simp at len
    | cons r rs => exact ih _ _ (Nat.succ.inj len)

/-- Reuse the ordinary lane rounds with the last challenge included.
The dummy message after the last challenge is never read. -/
theorem laneClaim_eq_after (T : F) (r : HiddenResponse Digest F F) (c : OpeningCoins F)
    (len : r.lanes.length + 1 = c.lanes0.length) :
    let s := (begin T r.value r.first c.point c.batch).claim
    laneClaim T r c = lanesAfter s.1 (fun j => if j = 0 then r.first else r.lanes.getD (j - 1) (0, 0))
      c.lanes0 c.lanes0.length := by
  intro s
  have ne : c.lanes0 ≠ [] := by intro e; simp [e] at len
  have done := lanes_finish s r.lanes c.lanes0.dropLast (c.lanes0.getLastD 0)
    (by rw [List.length_dropLast, ← len, Nat.add_sub_cancel])
  have split : c.lanes0.dropLast ++ [c.lanes0.getLastD 0] = c.lanes0 := by
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast ne, Option.getD_some, List.dropLast_append_getLast]
  rw [split, lanes_eq_after _ _ _ (by simp [len])] at done
  refine done.symm.trans (lanesAfter_congr _ _ _ _ _ ?_)
  intro j hj
  by_cases zero : j = 0
  · simp only [zero, ↓reduceIte]; rfl
  simp only [zero, ↓reduceIte, List.getD_eq_getElem?_getD, List.getElem?_append_left (show j - 1 < r.lanes.length by omega)]

/-- The same lane bound applies when the prover stops sending lane
messages one challenge earlier. This also covers arbitrary choices of
all subsequent messages. -/
theorem hidden_lanes_count [CharP F 2] [IsDomain (Wide F)] (xs : List (Wide F)) (nd : xs.Nodup)
    (n : ℕ) (f : Front F) (size : 2 ^ n ∣ f.size) (T : F)
    (c : (Fin n → Wide F) → OpeningCoins F) (r : (Fin n → Wide F) → HiddenResponse Digest F F)
    (coins : ∀ x, (c x).lanes0 = List.ofFn x)
    (len : ∀ x, (r x).lanes.length + 1 = n)
    (start : Wide F × Said F)
    (fixed : ∀ x, (begin T (r x).value (r x).first (c x).point (c x).batch).claim = start)
    (order : ∀ i : ℕ, i + 1 < n → ∀ x y, (∀ j : Fin n, j.val ≤ i → x j = y j) →
      (r x).lanes.getD i (0, 0) = (r y).lanes.getD i (0, 0)) :
    hits (draws xs n) (fun x => start.1 ≠ f.inner ∧
      laneClaim T (r x) (c x) = (halveAll (List.ofFn x) f).inner) ≤ n * (2 * xs.length ^ (n - 1)) := by
  let M := fun x j => if j = 0 then start.2 else (r x).lanes.getD (j - 1) (0, 0)
  have causal : ∀ k x y, (∀ j : Fin n, j.val < k → x j = y j) → M x k = M y k := by
    rintro (_ | i) x y agree
    · rfl
    by_cases lt : i + 1 < n
    · exact order i lt x y fun j hj => agree j (by omega)
    · rw [show x = y from funext fun j => agree j (by omega)]
  refine (hits.mono _ ?_).trans (lanes_count xs nd n f size start.1 M causal)
  rintro x ⟨off, eq⟩
  have first : (r x).first = start.2 := congrArg Prod.snd (fixed x)
  rw [laneClaim_eq_after _ _ _ (by rw [coins, List.length_ofFn, len]), fixed, first, coins, List.length_ofFn] at eq
  exact ⟨off, eq⟩

omit [Extension F] in
private theorem lane_head (c : OpeningCoins F) :
    (c.folds.headD ⟨[], [], ⟨[], [], c.batch⟩⟩).rounds = c.lanes0 := by
  unfold OpeningCoins.lanes0
  cases c.folds <;> rfl

omit [Extension F] in
/-- Removing a fixed pad from each message preserves exactly the
dependence on earlier challenges used by the lane count. -/
theorem hidden_lane_order {S : Constraints} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (c c' : HiddenCoins F) (p : c.opening.point = c'.opening.point) (b : c.opening.batch = c'.opening.batch)
    (m n : MaskedMessages Digest F F S) (sm : m.opening.Shaped S.m) (sn : n.opening.Shaped S.m)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows c c' m.opening n.opening)
    (h : Fin (padCount S) → F) :
    let r := (cover h m).opening
    let s := (cover h n).opening
    r.value = s.value ∧ r.first = s.first ∧
      ∀ i : ℕ, i + 1 < lanesAt S.m 0 →
        (∀ j ≤ i, c.opening.lanes0[j]? = c'.opening.lanes0[j]?) →
        r.lanes.getD i (0, 0) = s.lanes.getD i (0, 0) := by
  simp only [hiddenOpeningPhase, Phase.Follows, lanesPhase, Phase.rounds, lane_head, p, b,
    true_implies, true_and, and_true] at order
  obtain ⟨value, first, lanes, _⟩ := order
  refine ⟨?_, ?_, ?_⟩
  · simp only [cover, MaskedMessages.over, HiddenResponse.over, value]
  · simp only [cover, MaskedMessages.over, HiddenResponse.over, first]
  intro i hi eq
  have get (j : ℕ) (hj : j ≤ i) : c.opening.lanes0.getD j ⟨c'.opening.batch, c'.opening.batch⟩ =
      c'.opening.lanes0.getD j ⟨c'.opening.batch, c'.opening.batch⟩ := by
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, eq j hj]
  have msg := lanes (get 0 (Nat.zero_le i)) ⟨i, by omega⟩ (by
    rw [← before_take, ← before_take]
    apply List.ext_getElem
    · simp
    intro j hj _
    rw [List.getElem_take, List.getElem_take, List.getElem_ofFn, List.getElem_ofFn]
    simp only [List.length_take] at hj
    exact get (j + 1) (by omega))
  have lm : i < m.opening.lanes.length := by rw [sm.1]; omega
  have ln : i < n.opening.lanes.length := by rw [sn.1]; omega
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lm, List.getElem?_eq_getElem ln,
    Option.getD_some] at msg
  simp only [cover, MaskedMessages.over, HiddenResponse.over, List.getD_eq_getElem?_getD, List.getElem?_mapIdx,
    List.getElem?_eq_getElem lm, List.getElem?_eq_getElem ln, msg]

/-- For any prover following the masked opening phase, a wrong initial
sum becomes correct after n lanes on at most a 2n/Q fraction of draws,
for one fixed candidate front and Q distinct challenges. -/
theorem hits_hidden_lanes [CharP F 2] [IsDomain (Wide F)] {S : Constraints}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (xs : List (Wide F)) (nd : xs.Nodup) (n : ℕ) (count : n = lanesAt S.m 0) (pos : 0 < n)
    (f : Front F) (size : 2 ^ n ∣ f.size) (h : Fin (padCount S) → F) (T : F)
    (c : (Fin n → Wide F) → HiddenCoins F) (m : (Fin n → Wide F) → MaskedMessages Digest F F S)
    (coins : ∀ x, (c x).opening.lanes0 = List.ofFn x)
    (points : ∀ x y, (c x).opening.point = (c y).opening.point)
    (batch : ∀ x y, (c x).opening.batch = (c y).opening.batch)
    (shape : ∀ x, (m x).opening.Shaped S.m)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows
      (c x) (c y) (m x).opening (m y).opening) :
    hits (draws xs n) (fun x =>
      let r := (cover h (m x)).opening
      let k := (c x).opening
      (begin T r.value r.first k.point k.batch).claim.1 ≠ f.inner ∧
      laneClaim T r k = (halveAll (List.ofFn x) f).inner) ≤ n * (2 * xs.length ^ (n - 1)) := by
  let r := fun x => (cover h (m x)).opening
  let k := fun x => (c x).opening
  have earlier := fun x y => hidden_lane_order coin bits digest width (c x) (c y) (points x y) (batch x y)
    (m x) (m y) (shape x) (shape y) (order x y) h
  let start := (begin T (r 0).value (r 0).first (k 0).point (k 0).batch).claim
  have fixed (x) : (begin T (r x).value (r x).first (k x).point (k x).batch).claim = start := by
    unfold start r k
    rw [(earlier x 0).1, (earlier x 0).2.1, points x 0, batch x 0]
  have len (x) : (r x).lanes.length + 1 = n := by
    simp only [r, cover, MaskedMessages.over, HiddenResponse.over, List.length_mapIdx, (shape x).1]
    omega
  refine (hits.mono _ ?_).trans (hidden_lanes_count xs nd n f size T k r coins len start fixed ?_)
  · intro x hx
    exact ⟨fun e => hx.1 ((congrArg Prod.fst (fixed x)).trans e), hx.2⟩
  · intro i hi x y same
    apply (earlier x y).2.2 i (by omega)
    intro j hj
    rw [coins, coins, List.getElem?_ofFn, List.getElem?_ofFn]
    simp [show j < n by omega, same ⟨j, by omega⟩ hj]

end Constructions.FlockTyped
