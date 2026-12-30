import Proofs.Constructions.FlockTyped.FrontSound
import Proofs.Constructions.FlockTyped.OpeningSound

/-! The opening's order at any prover's run of the conversation: the coins before a move of repetition w's opening are
the link points, the repetitions' before, w's front coins and its opening's draws before the move
(`opening_coinsBefore`), so a message there is fixed by them (`opening_order`); before level l's lanes they are its
point, batch and the levels below l (`lanes_coinsBefore`). So the coins level l's word reads (`word_coinsBefore`) and
the weight before its lanes (`weight_fixed`, from the front's `front_fixed`) are fixed by the coins before the lanes. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section order
variable {E : Type} (coin : Codec E) (numberBits : Nat)

theorem coinsBefore_mono {S : Constraints} (c : SessionCoins E S) {t t' : Nat} (le : t ≤ t') :
    coinsBefore coin numberBits c t = (coinsBefore coin numberBits c t').take (drawsIn (sessionTurns S numberBits) t) := by
  have : drawsIn (sessionTurns S numberBits) t ≤ drawsIn (sessionTurns S numberBits) t' := by
    unfold drawsIn
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le le
    rw [List.take_add, List.countP_append]; omega
  simp only [coinsBefore, List.take_take, Nat.min_eq_left this]

/-- **The coins before a move of the opening** are the link points, the repetitions' before, repetition w's front coins
    and its opening's draws before the move: two coins that agree on those agree before it. Of the draws: repetition w's
    opening coins, and at w = 1 the first repetition's, have the schedule's lengths. -/
theorem opening_coinsBefore (S : Constraints) (w : Fin 2) (X Y : List Move)
    (shape : openingTurns S.m numberBits = X ++ Y) (c c' : SessionCoins E S) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S) (fitW : (c.rep w).opening.Fit S)
    (fitW' : (c'.rep w).opening.Fit S) (front : frontDraws coin numberBits (c.rep w) = frontDraws coin numberBits (c'.rep w))
    (same : (openingDraws coin numberBits S.m (c.rep w).opening).take (drawCount X) =
      (openingDraws coin numberBits S.m (c'.rep w).opening).take (drawCount X)) :
    coinsBefore coin numberBits c (repetitionMove S numberBits w + (frontTurns S numberBits).length + X.length) =
      coinsBefore coin numberBits c' (repetitionMove S numberBits w + (frontTurns S numberBits).length + X.length) := by
  have le : ∀ rc : RepetitionCoins E S, rc.opening.Fit S →
      drawCount (frontTurns S numberBits ++ X) ≤ (repetitionDraws coin numberBits rc).length := fun rc h => by
    rw [← drawCount_repetition coin numberBits S rc h, repetitionTurns, shape, ← List.append_assoc]
    exact (drawCount_append _ Y).symm ▸ Nat.le_add_right _ _
  have h := rep_coinsBefore coin numberBits S w (frontTurns S numberBits ++ X) Y (by rw [repetitionTurns, shape]; simp) c c'
    pts first fit (le _ fitW) (le _ fitW') (by
      simp only [repetitionDraws, drawCount_append, ← length_frontDraws coin numberBits S (c.rep w) numberBits]
      rw [List.take_length_add_append, front, List.take_length_add_append, same])
  rwa [List.length_append, ← Nat.add_assoc] at h

/-- **The order at a move of the opening**: at two coins that agree as `opening_coinsBefore` asks, before the move, any
    prover's message there is the same. -/
theorem opening_order (S : Constraints) (σ : Strategy) (w : Fin 2) {X : Type} (f : Format X) (dflt : X)
    (Xs Ys : List Move) (shape : openingTurns S.m numberBits = Xs ++ .send :: Ys) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (front : frontDraws coin numberBits (c.rep w) = frontDraws coin numberBits (c'.rep w))
    (same : (openingDraws coin numberBits S.m (c.rep w).opening).take (drawCount Xs) =
      (openingDraws coin numberBits S.m (c'.rep w).opening).take (drawCount Xs)) :
    let T := repetitionMove S numberBits w + (frontTurns S numberBits).length + Xs.length
    readAt f dflt T (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)) =
      readAt f dflt T (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')) := by
  intro T
  have before := opening_coinsBefore coin numberBits S w (Xs ++ [.send]) Ys (by simpa using shape) c c' pts first fit
    fitW fitW' front (by simpa [drawCount_append, drawCount, Move.isDraw] using same)
  rw [List.length_append, List.length_singleton, ← Nat.add_assoc] at before
  have := part_of_coinsBefore coin numberBits S σ (fun l => some (readAt f dflt T l)) c c' (T + 1) before
  simpa only [readAt_take, Option.some.injEq] using this

/-- The opening's moves before level l's lanes: its point, value, batch and first message, and each level below l's
    lanes and close. -/
def lanesBefore (m bits l : Nat) : List Move :=
  [.draw ((m - 7) * bits), .send, .draw bits, .send] ++
    (List.range l).flatMap fun l' => laneTurns m l' bits ++ foldTurns m l' bits

/-- **The move of repetition w's level-l lanes**: its first lane coins are the draws there. -/
def lanesMove (S : Constraints) (bits w l : Nat) : Nat :=
  repetitionMove S bits w + (frontTurns S bits).length + (lanesBefore S.m bits l).length

/-- The opening's turns, level by level. -/
theorem openingTurns_eq (m bits : Nat) : openingTurns m bits = [.draw ((m - 7) * bits), .send, .draw bits, .send] ++
    (((List.range (levelsAt m - 1)).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) ++
      (laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits)) :=
  rfl

/-- The opening's moves before level l's close: the lanes' before, and its lanes. -/
def closeBefore (bits m l : Nat) : List Move := lanesBefore m bits l ++ laneTurns m l bits

theorem shape_close (bits m l : Nat) (hl : l < levelsAt m - 1) :
    ∃ Y, openingTurns m bits = closeBefore bits m l ++ (foldTurns m l bits ++ Y) := by
  obtain ⟨k, hk⟩ : ∃ k, levelsAt m - 1 = l + (k + 1) := ⟨levelsAt m - 1 - l - 1, by omega⟩
  refine ⟨((List.range k).map (l + 1 + ·)).flatMap (fun l => laneTurns m l bits ++ foldTurns m l bits) ++
    (laneTurns m (l + 1 + k) bits ++ lastTurns m bits), ?_⟩
  rw [openingTurns_eq, hk, show l + (k + 1) = l + 1 + k by omega, List.range_add, List.range_succ]
  simp only [closeBefore, lanesBefore, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.append_assoc]

theorem shape_lanes (m bits l : Nat) (hl : l ≤ levelsAt m - 1) :
    ∃ Y, openingTurns m bits = lanesBefore m bits l ++ (laneTurns m l bits ++ Y) := by
  rcases Nat.lt_or_eq_of_le hl with lt | rfl
  · obtain ⟨Y, h⟩ := shape_close bits m l lt
    exact ⟨foldTurns m l bits ++ Y, by rw [h, closeBefore, List.append_assoc]⟩
  · exact ⟨lastTurns m bits, by rw [openingTurns_eq]; simp only [lanesBefore, List.append_assoc]⟩

/-- The opening's draws before level l's lanes, of the coins p: its point, batch and levels below l. -/
def headDraws (oc : OpeningCoins E) (l : Nat) : List Message :=
  [(Format.count (Format.number coin numberBits) oc.point.length).write oc.point,
    (Format.number coin numberBits).write oc.batch] ++ (oc.folds.take l).flatMap (foldDraws coin numberBits)

/-- As many as their moves', of coins of the schedule's lengths. -/
theorem length_headDraws (S : Constraints) (l : Nat) (hl : l ≤ levelsAt S.m - 1) (oc : OpeningCoins E) (fit : oc.Fit S) :
    (headDraws coin numberBits oc l).length = drawCount (lanesBefore S.m numberBits l) := by
  obtain ⟨-, ⟨nf, fits⟩, -⟩ := (OpeningCoins.fit_iff S oc).mp fit
  have len : (oc.folds.take l).length = l := by simp [nf, hl]
  have each : ∀ i (h : i < (oc.folds.take l).length), FoldFits S.m i (oc.folds.take l)[i] := fun i h => by
    rw [List.getElem_take]; exact fits i _
  have h := Phase.length_draws (.list (List.range l) (foldPhase coin numberBits .nothing 0 S.m)) (oc.folds.take l)
    ⟨by simpa using len, (forall_zip_range (fun l f => Phase.Fits (foldPhase coin numberBits .nothing 0 S.m l) f) _ _
      len).mpr fun i h => (foldPhase_fits ..).mpr (each i h)⟩
  rw [foldsPhase_draws coin numberBits .nothing 0 S.m l _ len each, Phase.turns_list] at h
  rw [headDraws, List.length_append, h, lanesBefore, drawCount_append]
  rfl

/-- **The coins before level l's lanes**: two coins that agree on the link points, the repetitions' before, and on
    repetition w's front coins, its opening's point and batch and its levels below l, agree before its level-l lanes. Of
    the draws: repetition w's opening coins, and at w = 1 the first repetition's, have the schedule's lengths. -/
theorem lanes_coinsBefore (S : Constraints) (w : Fin 2) (l : Nat) (hl : l ≤ lastIndex S.m) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l) :
    coinsBefore coin numberBits c (lanesMove S numberBits w l) = coinsBefore coin numberBits c' (lanesMove S numberBits w l) := by
  have hl' : l ≤ levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Y, shape⟩ := shape_lanes S.m numberBits l hl'
  refine opening_coinsBefore coin numberBits S w _ _ shape c c' pts first fit fitW fitW' (by simp only [frontDraws, hz, hlc, hr]) ?_
  have head : ∀ oc : OpeningCoins E, oc.Fit S → (openingDraws coin numberBits S.m oc).take
      (drawCount (lanesBefore S.m numberBits l)) = headDraws coin numberBits oc l := fun oc h => by
    rw [openingDraws_eq coin numberBits S oc h, ← length_headDraws coin numberBits S l hl' oc h]
    conv_lhs => rw [← List.take_append_drop l oc.folds]
    rw [List.flatMap_append, List.append_assoc, ← List.append_assoc]
    exact List.take_left
  rw [head _ fitW, head _ fitW', headDraws, headDraws, point, batch, folds]

/-- **Level l's word is fixed by the coins before its lanes**: above level 0, the coins its word reads (those before its
    cap) agree at two coins that agree before its lanes. -/
theorem word_coinsBefore (S : Constraints) (w : Fin 2) (l : Nat) (hl : 1 ≤ l) (c c' : SessionCoins E S)
    (same : coinsBefore coin numberBits c (lanesMove S numberBits w l) =
      coinsBefore coin numberBits c' (lanesMove S numberBits w l)) :
    coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)) =
      coinsBefore coin numberBits c' (closeMove S numberBits w (l - 1)) := by
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le' hl
  have le : closeMove S numberBits w j ≤ lanesMove S numberBits w (j + 1) := by
    simp only [closeMove, lanesMove, closeInOpening, lanesBefore, List.length_append, List.length_flatMap,
      List.range_succ, List.map_append, List.sum_append, List.length_cons, List.length_nil]
    simp; omega
  rw [Nat.add_sub_cancel, coinsBefore_mono coin numberBits c le, coinsBefore_mono coin numberBits c' le, same]

end order

/-! ## What a response that follows the coins fixes, level by level -/

theorem foldFits_at {E : Type} [OfNat E 0] {S : Constraints} {c : OpeningCoins E} (fit : c.Fit S) {l : Nat} (hl : l < levelsAt S.m - 1) : FoldFits S.m l (foldCoinsAt c l) := by
  obtain ⟨-, ⟨nf, fits⟩, -⟩ := (OpeningCoins.fit_iff S c).mp fit
  have lt : l < c.folds.length := by omega
  rw [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lt]
  exact fits l lt

section follows
variable {E Digest : Type} [Field E] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {S : Constraints} {c c' : OpeningCoins E} {r r' : OpeningResponse Digest E}

theorem foldShaped_at (s : r.Shaped S.m) {l : Nat} (hl : l < levelsAt S.m - 1) :
    lanesAt S.m l - 1 ≤ (foldMessagesAt r l).rounds.length ∧ (foldMessagesAt r l).samples.length = 2 := by
  have lt : l < r.folds.length := by rw [s.1]; exact hl
  rw [foldMessagesAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lt]
  exact s.right.left l lt

variable (h : (openingPhase coin numberBits digest digestBits S.m).Follows c c' r r') (fit : c.Fit S) (fit' : c'.Fit S)
  (point : c.point = c'.point)
include h fit fit' point

omit [Field E] in
/-- The opening's messages, piece by piece: level 0's value once the point is the same; its first message and the levels
    below the last once the batching coin is; the last level's once those levels' coins are. -/
theorem opening_cut : r.value = r'.value ∧ (c.batch = c'.batch → r.first = r'.first ∧
    (Phase.list (List.range (levelsAt S.m - 1)) (foldPhase coin numberBits digest digestBits S.m)).Follows c.folds c'.folds
      r.folds r'.folds ∧ (c.folds = c'.folds → (∀ k < lanesAt S.m (levelsAt S.m - 1) - 1,
        c.rounds.take (k + 1) = c'.rounds.take (k + 1) → r.last.getD k r.first = r'.last.getD k r.first) ∧
      (c.rounds = c'.rounds → (r.last.drop (lanesAt S.m (levelsAt S.m - 1) - 1), r.word) =
        (r'.last.drop (lanesAt S.m (levelsAt S.m - 1) - 1), r'.word)))) := by
  obtain ⟨fp, -, fr, -⟩ := (OpeningCoins.fit_iff S _).mp fit
  obtain ⟨fp', -, fr', -⟩ := (OpeningCoins.fit_iff S _).mp fit'
  obtain ⟨pt, batch, folds, rounds, q⟩ := c
  obtain ⟨pt', batch', folds', rounds', q'⟩ := c'
  dsimp only at fp fr fp' fr' point ⊢
  subst point
  rw [← Nat.sub_add_cancel (lanesAt_pos S.m (levelsAt S.m - 1))] at fr fr'
  obtain ⟨a, x, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨a', x', rfl⟩ := exists_cons_ofFn fr'
  obtain ⟨pt, rfl⟩ := exists_ofFn fp
  simp only [openingPhase, lanesPhase, Phase.rounds, Phase.Follows, true_and, and_true, implies_true, forall_const,
    getD_ofFn, getD_cons, List.getD_cons_zero] at h
  refine ⟨h.1, fun e => ?_⟩
  obtain ⟨first, levels, last⟩ := h.2 e
  refine ⟨first, levels, fun e => ⟨fun k hk same => ?_, fun e' => ?_⟩⟩
  · simp only [List.take_succ_cons, List.cons.injEq, before_take] at same
    have := (last e).1 same.1 ⟨k, hk⟩ same.2
    rwa [← first] at this
  · obtain ⟨rfl, x⟩ := List.cons.inj e'
    exact (last e).2 (by rw [List.ofFn_injective x])

variable (batch : c.batch = c'.batch) (s : r.Shaped S.m) (s' : r'.Shaped S.m) {l : Nat}
  (folds : c.folds.take l = c'.folds.take l)
include batch s s' folds

/-- **Level l below the last follows its coins**, once those before it are the same. -/
theorem level_follows (hl : l < levelsAt S.m - 1) : (foldPhase coin numberBits digest digestBits S.m l).Follows
    (foldCoinsAt c l) (foldCoinsAt c' l) (foldMessagesAt r l) (foldMessagesAt r' l) := by
  have get : ∀ {X : Type} (ys : List X) (d : X), ys.length = levelsAt S.m - 1 → ys[l]? = some (ys.getD l d) := fun ys d e => by
    have lt : l < ys.length := by omega
    simp [List.getD_eq_getElem?_getD, lt]
  exact ((opening_cut coin numberBits digest digestBits h fit fit' point).2 batch).2.1 l folds l _ _ _ _ (by simp [hl])
    (get _ _ ((OpeningCoins.fit_iff S _).mp fit).2.1.1) (get _ _ ((OpeningCoins.fit_iff S _).mp fit').2.1.1)
    (get _ _ s.1) (get _ _ s'.1)

/-- **The opening's head**: its value, first message and levels below l. -/
theorem head_follows (hl : l ≤ levelsAt S.m - 1) :
    r.value = r'.value ∧ r.first = r'.first ∧ r.folds.take l = r'.folds.take l := by
  obtain ⟨v, rest⟩ := opening_cut coin numberBits digest digestBits h fit fit' point
  refine ⟨v, (rest batch).1, List.ext_getElem (by simp [s.1, s'.1]) fun j lt lt' => ?_⟩
  simp only [List.length_take] at lt lt'
  have hj : j < levelsAt S.m - 1 := by omega
  have same : c.folds.take j = c'.folds.take j := by
    have := congrArg (List.take j) folds
    rwa [List.take_take, List.take_take, Nat.min_eq_left (by omega)] at this
  have at_ : foldCoinsAt c j = foldCoinsAt c' j := by
    have := congrArg (·[j]?) folds
    simp only [List.getElem?_take_of_lt (show j < l by omega)] at this
    simp only [foldCoinsAt, List.getD_eq_getElem?_getD, this]
  have lv := level_follows coin numberBits digest digestBits h fit fit' point batch s s' same hj
  rw [at_] at lv
  have := (foldPhase coin numberBits digest digestBits S.m j).follows_self ((foldPhase_fits ..).mpr (foldFits_at fit' hj))
    ((foldPhase_shaped ..).mpr (foldShaped_at s hj)) ((foldPhase_shaped ..).mpr (foldShaped_at s' hj)) lv
  simpa [foldMessagesAt, List.getD_eq_getElem?_getD, show j < r.folds.length by omega,
    show j < r'.folds.length by omega] using this

end follows

section follows
variable {E Digest : Type} [Field E] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

omit [Field E] in
theorem getD_lt {X : Type} {l : List X} {k : Nat} (h : k < l.length) (d d' : X) : l.getD k d = l.getD k d' := by
  simp [List.getD_eq_getElem?_getD, h]

omit [Field E] in
/-- **A level's messages, piece by piece**: lane message k once the first k + 1 lane coins are the same; all of them
    once the lane coins are; the samples once the sample coins are too. -/
theorem fold_cut {m l : Nat} {f f' : FoldCoins E} {x x' : Fold Digest E}
    (h : (foldPhase coin numberBits digest digestBits m l).Follows f f' x x') (fit : FoldFits m l f)
    (fit' : FoldFits m l f') (s : lanesAt m l - 1 ≤ x.rounds.length ∧ x.samples.length = 2)
    (s' : lanesAt m l - 1 ≤ x'.rounds.length ∧ x'.samples.length = 2) :
    (∀ k < lanesAt m l - 1, ∀ d, f.rounds.take (k + 1) = f'.rounds.take (k + 1) → x.rounds.getD k d = x'.rounds.getD k d) ∧
      (f.rounds = f'.rounds → x.rounds = x'.rounds ∧ (f.samples = f'.samples → x.samples = x'.samples)) := by
  obtain ⟨rs, ss, qs, al, β⟩ := f
  obtain ⟨rs', ss', qs', al', β'⟩ := f'
  obtain ⟨fr, fs, fz, -⟩ := fit
  obtain ⟨fr', fs', -⟩ := fit'
  dsimp only at fr fs fz fr' fs' ⊢
  rw [← Nat.sub_add_cancel (lanesAt_pos m l)] at fr fr'
  obtain ⟨a, r, rfl⟩ := exists_cons_ofFn fr
  obtain ⟨a', r', rfl⟩ := exists_cons_ofFn fr'
  simp only [foldPhase, lanesPhase, Phase.rounds, Phase.Follows, true_and, implies_true, forall_const, getD_cons,
    List.getD_cons_zero] at h
  obtain ⟨lane, h⟩ := h
  have lanes : ∀ k < lanesAt m l - 1, ∀ d, (a :: List.ofFn r).take (k + 1) = (a' :: List.ofFn r').take (k + 1) →
      x.rounds.getD k d = x'.rounds.getD k d := fun k hk d same => by
    simp only [List.take_succ_cons, List.cons.injEq, before_take] at same
    rw [getD_lt (by omega) d x.batch, getD_lt (by omega) d x'.batch]
    exact (lane same.1 ⟨k, hk⟩ same.2).1
  refine ⟨lanes, fun e => ?_⟩
  obtain ⟨rfl, e'⟩ := List.cons.inj e
  obtain rfl := List.ofFn_injective e'
  obtain ⟨close, h⟩ := h rfl
  refine ⟨?_, fun e => ?_⟩
  · rw [← (ofFn_getD_append x.rounds _ x.batch).mpr s.1, ← (ofFn_getD_append x'.rounds _ x.batch).mpr s'.1,
      (Prod.mk.inj close).1]
    exact congrArg (· ++ _) (congrArg List.ofFn (funext fun k => lanes k k.isLt _ rfl))
  · subst e
    obtain ⟨⟨z₀, β₀⟩, ⟨z₁, β₁⟩, rfl⟩ := List.length_eq_two.mp fs
    obtain ⟨y₀, y₁, e⟩ := List.length_eq_two.mp s.2
    obtain ⟨y₀', y₁', e'⟩ := List.length_eq_two.mp s'.2
    obtain ⟨p₀, rfl⟩ := exists_ofFn (fz (z₀, β₀) (by simp))
    obtain ⟨p₁, rfl⟩ := exists_ofFn (fz (z₁, β₁) (by simp))
    have h0 : y₀ = y₀' := by simpa [samplePhase, Phase.Follows, e, e'] using h.1 0 rfl
    have h1 : y₁ = y₁' := by simpa [samplePhase, Phase.Follows, e, e'] using h.1 1 rfl
    rw [e, e', h0, h1]

/-- **The whole opening**, once its coins but the last level's queries' are the same. -/
theorem opening_follows_eq {S : Constraints} {c c' : OpeningCoins E} {r r' : OpeningResponse Digest E}
    (h : (openingPhase coin numberBits digest digestBits S.m).Follows c c' r r') (fit : c.Fit S) (fit' : c'.Fit S)
    (point : c.point = c'.point) (batch : c.batch = c'.batch) (s : r.Shaped S.m) (s' : r'.Shaped S.m)
    (folds : c.folds = c'.folds) (rounds : c.rounds = c'.rounds) : r = r' := by
  obtain ⟨v, f, fo⟩ := head_follows coin numberBits digest digestBits h fit fit' point batch s s' (l := levelsAt S.m - 1)
    (by rw [folds]) (Nat.le_refl _)
  rw [List.take_of_length_le s.1.le, List.take_of_length_le s'.1.le] at fo
  obtain ⟨lanes, close⟩ := ((opening_cut coin numberBits digest digestBits h fit fit' point).2 batch).2.2 folds
  obtain ⟨last, word⟩ := Prod.mk.inj (close rounds)
  have : r.last = r'.last := by
    rw [← (ofFn_getD_append r.last _ r.first).mpr s.2.2, ← (ofFn_getD_append r'.last _ r.first).mpr s'.2.2, last]
    exact congrArg (· ++ _) (congrArg List.ofFn (funext fun k => lanes k k.isLt (by rw [rounds])))
  cases r; cases r'; simp_all

/-- Level l's lane message k, once level l's lane coins to it and the coins before the level are the same. -/
theorem lane_follows {S : Constraints} {c c' : OpeningCoins E} {r r' : OpeningResponse Digest E}
    (h : (openingPhase coin numberBits digest digestBits S.m).Follows c c' r r') (fit : c.Fit S) (fit' : c'.Fit S)
    (point : c.point = c'.point) (batch : c.batch = c'.batch) (s : r.Shaped S.m) (s' : r'.Shaped S.m) {l : Nat}
    (folds : c.folds.take l = c'.folds.take l) (hl : l ≤ lastIndex S.m) (k : Nat) (hk : k < lanesAt S.m l - 1) (d : Said E)
    (same : (laneCoins S c l).take (k + 1) = (laneCoins S c' l).take (k + 1)) :
    (laneMessages S r l).getD k d = (laneMessages S r' l).getD k d := by
  simp only [lastIndex, length_schedule] at hl
  simp only [laneCoins, laneMessages, lastIndex, length_schedule] at same ⊢
  split_ifs at same ⊢ with lt
  · exact (fold_cut coin numberBits digest digestBits (level_follows coin numberBits digest digestBits h fit fit' point
      batch s s' folds lt) (foldFits_at fit lt) (foldFits_at fit' lt) (foldShaped_at s lt) (foldShaped_at s' lt)).1 k hk d
        same
  · obtain rfl : l = levelsAt S.m - 1 := by omega
    have nf := ((OpeningCoins.fit_iff S _).mp fit).2.1.1
    have nf' := ((OpeningCoins.fit_iff S _).mp fit').2.1.1
    rw [List.take_of_length_le nf.le, List.take_of_length_le nf'.le] at folds
    have := (((opening_cut coin numberBits digest digestBits h fit fit' point).2 batch).2.2 folds).1 k hk same
    rwa [getD_lt (by have := s.2.2; omega) d r.first, getD_lt (by have := s'.2.2; omega) d r.first]

end follows

/-! ## The front and the weight before a level's lanes -/

section weight
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (low : E → Nat)

/-- **The weight before level l's lanes reads only the batched claim, the point, the batch and the levels below l.** -/
theorem weightAt_congr (S : Constraints) (b : Batched E E S) (c c' : OpeningCoins E) (point : c.point = c'.point)
    (batch : c.batch = c'.batch) : ∀ l, c.folds.take l = c'.folds.take l → weightAt ω low S b c l = weightAt ω low S b c' l
  | 0, _ => by simp only [weightAt, firstFront, point, batch]
  | l + 1, folds => by
    have below : c.folds.take l = c'.folds.take l := by
      have := congrArg (List.take l) folds
      simpa [List.take_take] using this
    have at_ : foldCoinsAt c l = foldCoinsAt c' l := by
      have := congrArg (fun L => L[l]?) folds
      simp only [List.getElem?_take_of_lt (Nat.lt_succ_self l)] at this
      simp [foldCoinsAt, List.getD_eq_getElem?_getD, this]
    simp only [weightAt, weightAt_congr S b c c' point batch l below, at_]

omit [Extension E] in
/-- **The front's claim out reads only the front's messages and coins.** -/
theorem front_congr {S : Constraints} (links : Fin (2 * S.regions.length) → Claim E E S)
    (m m' : RepetitionResponse Digest E E S) (c c' : RepetitionCoins E S) (hz : m.zerocheck = m'.zerocheck)
    (hl : m.lincheck = m'.lincheck) (hr : m.ringSwitch = m'.ringSwitch) (cz : c.zerocheck = c'.zerocheck)
    (cl : c.lincheck = c'.lincheck) (cr : c.ringSwitch = c'.ringSwitch) :
    front lagrange skip pinned packing S links m c = front lagrange skip pinned packing S links m' c' := by
  unfold front checkFront
  rw [hz, hl, hr, cz, cl, cr]

end weight

/-! ## The opening of any prover's run -/

section run
variable {E Digest : Type} [OfNat E 0]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- A response of the opening's shape, every number zero. -/
def zeroOpening (m : Nat) : OpeningResponse Digest E :=
  let z : Said E := (⟨0, 0⟩, ⟨0, 0⟩)
  ⟨0, z, (List.range (levelsAt m - 1)).map fun l => ⟨List.replicate (lanesAt m l - 1) z, [], List.replicate 2 (0, z), z⟩,
    List.replicate (lanesAt m (levelsAt m - 1) - 1) z, []⟩

omit [OfNat E 0] in
theorem repetitionPhase_turns (S : Constraints) : ((frontPhase coin numberBits S).append
    (openingPhase coin numberBits digest digestBits S.m)).turns = repetitionTurns S numberBits :=
  Phase.turns_append _ _

/-- **The opening's messages of any prover σ** at repetition w and the coins c: each read from its move, zero where it
    does not read. -/
def openingAt (w : Fin 2) (c : SessionCoins E (constraints s)) : OpeningResponse Digest E :=
  (sentAt coin numberBits D commit constraints s σ ((frontPhase coin numberBits (constraints s)).append
    (openingPhase coin numberBits digest digestBits (constraints s).m))
    ((⟨fun _ => 0, fun _ => 0, fun _ => (0, 0), 0, 0⟩, ⟨fun _ => (0, 0), fun _ => 0⟩, ⟨fun _ _ => 0⟩),
      zeroOpening (constraints s).m) w c).2

theorem zeroOpening_shaped (m : Nat) : (zeroOpening m : OpeningResponse Digest E).Shaped m :=
  ⟨by simp [zeroOpening], fun l h => by simp [zeroOpening], by simp [zeroOpening]⟩

theorem openingAt_shaped (w : Fin 2) (c : SessionCoins E (constraints s)) :
    (openingAt coin numberBits digest digestBits D commit constraints s σ w c).Shaped (constraints s).m :=
  (openingPhase_shaped coin numberBits digest digestBits _ _).mp (Phase.fill_shaped ((frontPhase coin numberBits
    (constraints s)).append (openingPhase coin numberBits digest digestBits (constraints s).m)) _ _
      ⟨front_shaped .., (openingPhase_shaped ..).mpr (zeroOpening_shaped _)⟩).2

/-- **Any prover's opening follows the coins**: at two coins that agree on the link points, the repetitions' before
    and repetition w's front coins. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's, have
    the schedule's lengths. -/
theorem openingAt_follows (w : Fin 2) (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (fitW : (c.rep w).opening.Fit (constraints s)) (fitW' : (c'.rep w).opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hl : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) :
    (openingPhase coin numberBits digest digestBits (constraints s).m).Follows (c.rep w).opening (c'.rep w).opening
      (openingAt coin numberBits digest digestBits D commit constraints s σ w c)
      (openingAt coin numberBits digest digestBits D commit constraints s σ w c') :=
  (sentAt_follows coin numberBits D commit constraints s σ ((frontPhase coin numberBits (constraints s)).append
    (openingPhase coin numberBits digest digestBits (constraints s).m)) _ w []
    (by rw [repetitionPhase_turns, List.append_nil]) c c' pts first fit
    (((c.rep w).zerocheck, (c.rep w).lincheck, (c.rep w).ringSwitch), (c.rep w).opening)
    (((c'.rep w).zerocheck, (c'.rep w).lincheck, (c'.rep w).ringSwitch), (c'.rep w).opening)
    ⟨front_fits .., (openingPhase_fits ..).mpr fitW⟩ ⟨front_fits .., (openingPhase_fits ..).mpr fitW'⟩ [] []
    (List.append_nil _).symm (List.append_nil _).symm).2 (by simp only [hz, hl, hr])

omit [OfNat E 0] in
/-- A repetition's reader is its front's, then its opening's. -/
theorem repetition_reads (S : Constraints) (r : RepetitionResponse Digest E E S) (ms rest : List Message)
    (e : readRepetition coin numberBits digest digestBits S ms = some (r, rest)) :
    ∃ rest', ((frontPhase coin numberBits S).append (openingPhase coin numberBits digest digestBits S.m)).reply ms =
      some (((r.zerocheck, r.lincheck, r.ringSwitch), r.opening), rest') := by
  unfold readRepetition at e
  obtain ⟨⟨z, l, rs⟩, ms', e₁, h₁⟩ := bind_reads e
  obtain ⟨op, ms'', e₂, h₂⟩ := bind_reads h₁
  obtain ⟨rfl, -⟩ := pure_reads h₂
  refine ⟨ms'', ?_⟩
  simp only [readFront, readOpening] at e₁ e₂
  simp [Phase.reply, bind, StateT.bind, pure, StateT.pure, e₁, e₂]

/-- **The opening's message after the moves X** is the one at its move of the session: the opening filled from its own
    messages, each at that move. -/
theorem openingAt_fill (w : Fin 2) (c : SessionCoins E (constraints s)) :
    ∃ get : Nat → Option Message, openingAt coin numberBits digest digestBits D commit constraints s σ w c =
        (openingPhase coin numberBits digest digestBits (constraints s).m).fill (zeroOpening (constraints s).m) get ∧
      ∀ X Y, openingTurns (constraints s).m numberBits = X ++ .send :: Y → get (sendCount X) =
        ((chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c))[repetitionMove
          (constraints s) numberBits w + (frontTurns (constraints s) numberBits).length + X.length]?).join := by
  refine ⟨fun k => ((chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c))[
    repetitionMove (constraints s) numberBits w + sendAt (repetitionTurns (constraints s) numberBits)
      (sendCount (frontTurns (constraints s) numberBits) + k)]?).join, ?_, fun X Y shape => ?_⟩
  · rw [openingAt, sentAt, repetitionPhase_turns coin numberBits digest digestBits (constraints s), Phase.fill]
    rfl
  · have at_ := sendAt_append (frontTurns (constraints s) numberBits ++ X) Y
    rw [List.append_assoc, ← shape, sendCount_append, List.length_append] at at_
    beta_reduce
    rw [repetitionTurns, at_, Nat.add_assoc]

/-- **Where the run reads, it is the response's.** -/
theorem openingAt_reads (w : Fin 2) (c : SessionCoins E (constraints s)) (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    openingAt coin numberBits digest digestBits D commit constraints s σ w c = (m.rep w).opening := by
  have := sentAt_reads coin numberBits digest digestBits D commit constraints s σ
    ((frontPhase coin numberBits (constraints s)).append (openingPhase coin numberBits digest digestBits (constraints s).m))
    ((⟨fun _ => 0, fun _ => 0, fun _ => (0, 0), 0, 0⟩, ⟨fun _ => (0, 0), fun _ => 0⟩, ⟨fun _ _ => 0⟩),
      zeroOpening (constraints s).m) w []
    (by rw [repetitionPhase_turns, List.append_nil])
    ⟨front_shaped .., (openingPhase_shaped ..).mpr (zeroOpening_shaped _)⟩ c m hm
    (((m.rep w).zerocheck, (m.rep w).lincheck, (m.rep w).ringSwitch), (m.rep w).opening)
    (repetition_reads coin numberBits digest digestBits _ _)
  rw [openingAt, this]

/-- **Any prover's responses follow the coins**, where they read, and have the schedule's shape. -/
theorem responses_follow (w : Fin 2) (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (fitW : (c.rep w).opening.Fit (constraints s)) (fitW' : (c'.rep w).opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hl : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (openingPhase coin numberBits digest digestBits (constraints s).m).Follows (c.rep w).opening (c'.rep w).opening
        (m.rep w).opening (m'.rep w).opening ∧
      (m.rep w).opening.Shaped (constraints s).m ∧ (m'.rep w).opening.Shaped (constraints s).m := by
  rw [← openingAt_reads coin numberBits digest digestBits D commit constraints s σ w c m hm,
    ← openingAt_reads coin numberBits digest digestBits D commit constraints s σ w c' m' hm']
  exact ⟨openingAt_follows coin numberBits digest digestBits D commit constraints s σ w c c' pts first fit fitW fitW' hz
    hl hr, openingAt_shaped .., openingAt_shaped ..⟩

end run

/-! ## The front of any prover's run -/

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- A repetition's front coins as a front draw. -/
def frontDrawOf {S : Constraints} (rc : RepetitionCoins E S) : FrontDraw E S :=
  (rc.zerocheck.outer, rc.zerocheck.z, rc.zerocheck.ρ, (rc.lincheck.α, rc.lincheck.β), rc.lincheck.rounds,
    rc.lincheck.last, rc.ringSwitch.points, rc.ringSwitch.batch)

omit [Field E] in
theorem frontCoins_of {S : Constraints} (rc : RepetitionCoins E S) : frontCoins rc.opening (frontDrawOf rc) = rc := by
  rcases rc with ⟨⟨_, _, _⟩, ⟨_, _, _, _⟩, ⟨_, _⟩, _⟩; rfl

/-- **Any prover's front is fixed by the coins before the opening**: at two coins that agree on the link points, the
    repetitions' before and repetition w's front coins, the responses, where they read, have the same front at w. Of
    the draws: at w = 1 the first repetition's opening coins have the schedule's lengths. -/
theorem front_fixed (w : Fin 2) (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hl : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (m.rep w).zerocheck = (m'.rep w).zerocheck ∧ (m.rep w).lincheck = (m'.rep w).lincheck ∧
      (m.rep w).ringSwitch = (m'.rep w).ringSwitch := by
  let op : OpeningResponse Digest E := ⟨0, (⟨0, 0⟩, ⟨0, 0⟩), [], [], []⟩
  have t' : frontDrawOf (c'.rep w) = frontDrawOf (c.rep w) := by simp only [frontDrawOf, hz, hl, hr]
  obtain ⟨a₁, a₂, a₃⟩ := front_response coin numberBits digest digestBits D commit constraints s σ w c fit
    (frontDrawOf (c.rep w)) (c.rep w).opening c rfl (fun _ => rfl) (frontCoins_of _).symm m hm op
  obtain ⟨b₁, b₂, b₃⟩ := front_response coin numberBits digest digestBits D commit constraints s σ w c fit
    (frontDrawOf (c.rep w)) (c'.rep w).opening c' pts.symm (fun h => (first h).symm)
    (by rw [← t', frontCoins_of]) m' hm' op
  exact ⟨a₁.trans b₁.symm, a₂.trans b₂.symm, a₃.trans b₃.symm⟩

/-- **The weight before level l's lanes is fixed by the coins before them**, for any prover: at two coins that agree
    on the link points, the repetitions' before, and on repetition w's front coins, its opening's point and batch and
    its levels below l, where the responses read. Of the draws: at w = 1 the first repetition's opening coins have the
    schedule's lengths. -/
theorem weight_fixed [Extension E] (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (ω : Nat → E) (low : E → Nat) (w : Fin 2) (l : Nat) (c c' : SessionCoins E (constraints s))
    (links : Fin (2 * (constraints s).regions.length) → Claim E E (constraints s)) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hl : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m.rep w) (c.rep w)).1
        (c.rep w).opening l =
      weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m'.rep w) (c'.rep w)).1
        (c'.rep w).opening l := by
  obtain ⟨fz, fl, fr⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c' pts first fit hz hl
    hr m m' hm hm'
  rw [front_congr lagrange skip pinned packing links (m.rep w) (m'.rep w) (c.rep w) (c'.rep w) fz fl fr hz hl hr]
  exact weightAt_congr ω low _ _ _ _ point batch l folds

end bridge

end Constructions.FlockTyped
