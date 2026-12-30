import Proofs.Constructions.FlockTyped.HonestRun
import Proofs.Constructions.FlockTyped.OpeningCausal

/-! The coins the honest prover reads: every draw of coins of the schedule's lengths has its move's width
(`sessionDraws_widths`); the draws of such coins up to any move, and the zero coins' after it, are the draws of such
coins (`mixes_session`); so the coins the honest prover completes from the draws so far are such coins, drawn the same
up to there (`completeCoins_mixed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## The widths of the moves' draws -/

theorem length_drawWidths : ∀ ts : List Move, (drawWidths ts).length = drawCount ts
  | [] => rfl
  | .send :: ts => by rw [drawCount_send]; exact length_drawWidths ts
  | .draw _ :: ts => by rw [drawCount_draw, ← length_drawWidths ts]; rfl

theorem drawWidths_rounds (bits : Nat) : ∀ n, drawWidths (rounds n bits) = List.replicate n bits
  | 0 => rfl
  | n + 1 => by rw [rounds_succ, List.replicate_succ, ← drawWidths_rounds bits n]; rfl

theorem drawWidths_laneTurns (m l bits : Nat) : drawWidths (laneTurns m l bits) = List.replicate (lanesAt m l) (2 * bits) := by
  obtain ⟨n, hn⟩ : ∃ n, lanesAt m l = n + 1 := ⟨lanesAt m l - 1, by have := lanesAt_pos m l; omega⟩
  rw [laneTurns, hn, Nat.add_sub_cancel, List.replicate_succ, ← drawWidths_rounds (2 * bits) n]
  rfl

/-- **The draw after the moves a** has the width of the move after them. -/
theorem widths_at {ds : List Message} {ts : List Move} (w : ds.map List.length = drawWidths ts) (a b : List Move)
    (bits : Nat) (e : ts = a ++ .draw bits :: b) : (ds[drawCount a]?).map List.length = some bits := by
  rw [← List.getElem?_map, w, e, drawWidths_append, ← length_drawWidths a]
  simp [drawWidths]

theorem map_length_const {X : Type} (g : X → Message) (w : Nat) (h : ∀ x, (g x).length = w) :
    ∀ xs : List X, (xs.map g).map List.length = List.replicate xs.length w
  | [] => rfl
  | x :: xs => by simp only [List.map_cons, List.length_cons, List.replicate_succ, h, map_length_const g w h xs]

section widths
variable {E : Type} (coin : Codec E) (numberBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits)
include long

local notation "num" => Format.number coin numberBits

theorem queryDraws_widths (q : QueryCoins E) :
    (queryDraws coin numberBits q).map List.length =
      [q.queries.length * numberBits, q.alpha.length * numberBits, numberBits] := by
  simp [queryDraws, length_countWrite coin numberBits long, length_number coin numberBits long]

theorem foldDraws_widths (m l : Nat) (fc : FoldCoins E) (fit : FoldFits m l fc) :
    (foldDraws coin numberBits fc).map List.length = drawWidths (laneTurns m l numberBits ++ foldTurns m l numberBits) := by
  obtain ⟨rs, ss, q⟩ := fc
  obtain ⟨fr, fs, fz, fq, fa⟩ := fit
  dsimp only at fr fs fz fq fa
  match ss, fs with
  | [(z₀, β₀), (z₁, β₁)], _ =>
  have z₀l := fz (z₀, β₀) (by simp)
  have z₁l := fz (z₁, β₁) (by simp)
  dsimp only at z₀l z₁l
  rw [drawWidths_append, drawWidths_laneTurns, foldDraws, List.map_append,
    map_length_const _ _ (length_wide coin numberBits long), fr, tailDraws, List.map_append,
    queryDraws_widths coin numberBits long]
  simp [foldTurns, closeTurns, drawWidths, length_countWrite coin numberBits long, length_number coin numberBits long,
    z₀l, z₁l, fq, fa]

theorem foldsDraws_widths (m : Nat) : ∀ (n : Nat) (fcs : List (FoldCoins E)) (l : Nat), fcs.length = n →
    (∀ i (h : i < fcs.length), FoldFits m (l + i) fcs[i]) →
    (fcs.flatMap (foldDraws coin numberBits)).map List.length =
      drawWidths ((List.range' l n).flatMap fun l => laneTurns m l numberBits ++ foldTurns m l numberBits)
  | 0, [], _, _, _ => rfl
  | n + 1, fc :: fcs, l, len, fit => by
    have here : FoldFits m l fc := by have := fit 0 (by simp); rwa [List.getElem_cons_zero, Nat.add_zero] at this
    have next : ∀ i (h : i < fcs.length), FoldFits m (l + 1 + i) fcs[i] := fun i h => by
      have := fit (i + 1) (by simp; omega)
      rwa [List.getElem_cons_succ, show l + (i + 1) = l + 1 + i by omega] at this
    rw [List.range'_succ, List.flatMap_cons, List.flatMap_cons, List.map_append, drawWidths_append,
      foldDraws_widths coin numberBits long m l fc here,
      foldsDraws_widths m n fcs (l + 1) (by simpa using len) next]
  | 0, _ :: _, _, len, _ => by simp at len
  | _ + 1, [], _, len, _ => by simp at len

theorem openingDraws_widths (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    (openingDraws coin numberBits c).map List.length = drawWidths (openingTurns S.m numberBits) := by
  obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  obtain ⟨fp, -, -, fr, fq, fa⟩ := fit
  rw [length_schedule, schedule_getD S.m _ (by omega)] at fq fa
  have F := foldsDraws_widths coin numberBits long S.m (levelsAt S.m - 1) c.folds 0 nf fits
  rw [← List.range_eq_range'] at F
  simp only [openingDraws, openingTurns, List.map_append, drawWidths_append, F, drawWidths_laneTurns,
    map_length_const _ _ (length_wide coin numberBits long), fr, lanesLast, queryDraws_widths coin numberBits long, fq, fa]
  simp [drawWidths, lastTurns, length_countWrite coin numberBits long, length_number coin numberBits long, fp]

theorem repetitionDraws_widths (back : ∀ e, coin.decode (coin.encode e) = some e)
    (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    (repetitionDraws coin numberBits c).map List.length = drawWidths (repetitionTurns S numberBits) := by
  rw [repetitionDraws, repetitionTurns, List.map_append, drawWidths_append, frontDraws_widths coin numberBits long back,
    openingDraws_widths coin numberBits long S _ fit]

/-- **Every draw has its move's width**, for coins of the schedule's lengths. -/
theorem sessionDraws_widths (back : ∀ e, coin.decode (coin.encode e) = some e)
    (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) :
    (sessionDraws coin numberBits c).map List.length = drawWidths (sessionTurns S numberBits) := by
  have points : ((Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points).length =
      2 * (24 + S.blocksLog) * numberBits := by
    rw [Nat.mul_assoc]
    exact length_writeVector _ _ (length_vector coin numberBits long _) 2 c.points
  rw [sessionDraws, sessionTurns, List.map_append, List.map_append, List.map_cons, List.map_nil, points,
    repetitionDraws_widths coin numberBits long back S _ fit.1,
    repetitionDraws_widths coin numberBits long back S _ fit.2]
  simp [drawWidths_append, drawWidths]

end widths

/-! ## Mixed coins: the draws of one up to a move, the other's after it -/

section mixes
variable {X Y Z : Type}

theorem mixes_map (g : X → Message) (n : Nat) : Mixes (fun xs : List X => xs.map g) fun xs => xs.length = n :=
  ⟨fun _ _ h h' => by simp [h, h'], fun x z fx fz j =>
    ⟨x.take j ++ z.drop j, by simp only [List.length_append, List.length_take, List.length_drop, fx, fz]; omega,
      by simp [List.map_take, List.map_drop]⟩⟩

theorem mixes_flatMap (g : X → List Message) (F : Nat → X → Prop) (each : ∀ l, Mixes g (F l)) :
    ∀ n l, Mixes (fun xs : List X => xs.flatMap g) fun xs => xs.length = n ∧ ∀ i (h : i < xs.length), F (l + i) xs[i]
  | 0, _ => ⟨fun xs xs' h h' => by
      rw [List.length_eq_zero_iff.mp h.1, List.length_eq_zero_iff.mp h'.1], fun xs zs h hz _ =>
      ⟨xs, h, by rw [List.length_eq_zero_iff.mp h.1, List.length_eq_zero_iff.mp hz.1]; simp⟩⟩
  | n + 1, l => mixes_of (mixes_prod (each l) (mixes_flatMap g F each n (l + 1))) _ _
      (fun xs h => by
        match xs, h with
        | x :: xs, ⟨len, fit⟩ =>
          refine ⟨(x, xs), ⟨?_, by simpa using len, fun i hi => ?_⟩, rfl⟩
          · have := fit 0 (by simp); rwa [List.getElem_cons_zero, Nat.add_zero] at this
          · have := fit (i + 1) (by simp; omega)
            rwa [List.getElem_cons_succ, show l + (i + 1) = l + 1 + i by omega] at this)
      (fun p ⟨h, len, fit⟩ => ⟨p.1 :: p.2, ⟨by simp [len], fun i hi => by
        cases i with
        | zero => simpa using h
        | succ i =>
          have := fit i (by simp at hi; omega)
          rwa [List.getElem_cons_succ, show l + (i + 1) = l + 1 + i by omega]⟩, rfl⟩)

end mixes

section coins
variable {E : Type} (coin : Codec E) (numberBits : Nat)

local notation "num" => Format.number coin numberBits

theorem mixes_query (q a : Nat) :
    Mixes (queryDraws coin numberBits) fun c : QueryCoins E => c.queries.length = q ∧ c.alpha.length = a :=
  mixes_of (mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs) fun xs => xs.length = q)
      (mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs) fun xs => xs.length = a)
        (mixes_single (num).write fun _ => True))) _ _
    (fun c h => ⟨(c.queries, c.alpha, c.batch), ⟨h.1, h.2, trivial⟩, rfl⟩)
    (fun p h => ⟨⟨p.1, p.2.1, p.2.2⟩, ⟨h.1, h.2.1⟩, rfl⟩)

theorem mixes_samples (cols : Nat) :
    Mixes (fun ss : List (List E × E) =>
        ss.flatMap fun (z, β) => [(Format.count num z.length).write z, (num).write β])
      fun ss => ss.length = 2 ∧ ∀ zb ∈ ss, zb.1.length = cols :=
  mixes_of (mixes_flatMap (fun zb : List E × E => [(Format.count num zb.1.length).write zb.1, (num).write zb.2])
      (fun _ zb => zb.1.length = cols)
      (fun _ => mixes_of (mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs)
          fun xs => xs.length = cols) (mixes_single (num).write fun _ => True)) _ _
        (fun zb h => ⟨zb, ⟨h, trivial⟩, rfl⟩) (fun zb h => ⟨zb, h.1, rfl⟩)) 2 0) _ _
    (fun ss h => ⟨ss, ⟨h.1, fun i hi => h.2 _ (List.getElem_mem hi)⟩, rfl⟩)
    (fun ss h => ⟨ss, ⟨h.1, fun zb mem => by
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem mem
      simpa using h.2 i hi⟩, rfl⟩)

theorem mixes_fold (m l : Nat) : Mixes (foldDraws coin numberBits) (FoldFits (E := E) m l) :=
  mixes_of (mixes_prod (mixes_map (num).wide.write (lanesAt m l))
      (mixes_prod (mixes_samples coin numberBits ((levelAt m (l + 1)).cols + 4))
        (mixes_query coin numberBits (levelAt m l).queries (Nat.log2 ((levelAt m l).queries - 1) + 1)))) _ _
    (fun fc h => ⟨(fc.rounds, fc.samples, fc.query), ⟨h.1, ⟨h.2.1, h.2.2.1⟩, h.2.2.2⟩, rfl⟩)
    (fun p h => ⟨⟨p.1, p.2.1, p.2.2⟩, ⟨h.1, h.2.1.1, h.2.1.2, h.2.2⟩, rfl⟩)

theorem fit_of_foldFits (S : Constraints) (c : OpeningCoins E) (fp : c.point.length = S.m - 7)
    (nf : c.folds.length = levelsAt S.m - 1) (fits : ∀ i (h : i < c.folds.length), FoldFits S.m (0 + i) c.folds[i])
    (fr : c.rounds.length = 4) (fq : c.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries)
    (fa : c.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1) : c.Fit S := by
  refine ⟨fp, by rw [length_schedule]; exact nf, fun i h => ?_, fr, ?_⟩
  · obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := fits i h
    simp only [Nat.zero_add] at g₃ g₄ g₅
    rw [schedule_getD S.m i (by omega), schedule_getD S.m (i + 1) (by omega)]
    simp only [List.get_eq_getElem]
    exact ⟨by simpa [lanesAt] using g₁, g₂, g₃, g₄, g₅⟩
  · rw [length_schedule, schedule_getD S.m _ (by have := levelsAt_ge S.m; omega)]
    exact ⟨fq, fa⟩

theorem mixes_opening (S : Constraints) : Mixes (openingDraws coin numberBits) (OpeningCoins.Fit (E := E) S) :=
  mixes_of (mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs)
      fun xs => xs.length = S.m - 7)
    (mixes_prod (mixes_single (num).write fun _ => True)
      (mixes_prod (mixes_flatMap (foldDraws coin numberBits) (FoldFits S.m) (mixes_fold coin numberBits S.m)
          (levelsAt S.m - 1) 0)
        (mixes_prod (mixes_map (num).wide.write 4)
          (mixes_query coin numberBits (levelAt S.m (levelsAt S.m - 1)).queries
            (Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1)))))) _ _
    (fun c fit => by
      obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
      obtain ⟨fp, -, -, fr, fq, fa⟩ := fit
      rw [length_schedule, schedule_getD S.m _ (by have := levelsAt_ge S.m; omega)] at fq fa
      exact ⟨(c.point, c.batch, c.folds, c.rounds, c.query), ⟨fp, trivial, ⟨nf, fits⟩, fr, fq, fa⟩,
        by simp [openingDraws]⟩)
    (fun p h => ⟨⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩,
      fit_of_foldFits S _ h.1 h.2.2.1.1 h.2.2.1.2 h.2.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2, by simp [openingDraws]⟩)

theorem mixes_repetition (S : Constraints) :
    Mixes (repetitionDraws coin numberBits) fun c : RepetitionCoins E S => c.opening.Fit S :=
  mixes_of (mixes_prod (frontPhase coin numberBits S).mixes (mixes_opening coin numberBits S)) _ _
    (fun c h => ⟨((c.zerocheck, c.lincheck, c.ringSwitch), c.opening), ⟨front_fits .., h⟩, rfl⟩)
    (fun p h => ⟨⟨p.1.1, p.1.2.1, p.1.2.2, p.2⟩, h.2, rfl⟩)

/-- **The coins mix**: for coins of the schedule's lengths, the draws of one up to any draw and the other's from it
are the draws of coins of the schedule's lengths. -/
theorem mixes_session (S : Constraints) : Mixes (sessionDraws coin numberBits) (SessionCoins.Fit (E := E) (S := S)) :=
  mixes_of (mixes_prod (mixes_single (fun v : LinkPoints E S =>
      (Format.vector (Format.vector num (24 + S.blocksLog)) 2).write v) fun _ => True)
    (mixes_prod (mixes_repetition coin numberBits S) (mixes_repetition coin numberBits S))) _ _
    (fun c h => ⟨(c.points, c.first, c.second), ⟨trivial, h⟩, by simp [sessionDraws]⟩)
    (fun p h => ⟨⟨p.1, p.2.1, p.2.2⟩, h.2, by simp [sessionDraws]⟩)

end coins

/-! ## The coins the honest prover completes -/

section complete
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)

theorem zeroOpeningCoins_fit (S : Constraints) : (zeroOpeningCoins (E := E) S.m).Fit S := by
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  refine fit_of_foldFits S _ (by simp [zeroOpeningCoins]) (by simp [zeroOpeningCoins]) (fun i h => ?_)
    (by simp [zeroOpeningCoins, lanesLast]) (by simp [zeroOpeningCoins]) (by simp [zeroOpeningCoins])
  simp only [zeroOpeningCoins, List.length_map, List.length_range] at h
  simp [zeroOpeningCoins, FoldFits]

theorem zeroCoins_fit (S : Constraints) : (zeroCoins (E := E) S).Fit :=
  ⟨zeroOpeningCoins_fit S, zeroOpeningCoins_fit S⟩

variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- **The coins the honest prover completes** from the first j draws of coins of the schedule's lengths are coins of
those lengths, drawn the same in their first j draws and as the zero coins after. -/
theorem completeCoins_mixed (S : Constraints) (c : SessionCoins E S) (fit : c.Fit) (j : Nat) :
    ∃ c'' : SessionCoins E S, c''.Fit ∧
      sessionDraws coin numberBits c'' =
        (sessionDraws coin numberBits c).take j ++ (sessionDraws coin numberBits (zeroCoins S)).drop j ∧
      completeCoins coin numberBits S ((sessionDraws coin numberBits c).take j).flatten = c'' := by
  obtain ⟨c'', f'', e''⟩ := (mixes_session coin numberBits S).2 c (zeroCoins S) fit (zeroCoins_fit S) j
  refine ⟨c'', f'', e'', ?_⟩
  have wc := sessionDraws_widths coin numberBits long back S c fit
  have wz := sessionDraws_widths coin numberBits long back S (zeroCoins S) (zeroCoins_fit S)
  have len : ((sessionDraws coin numberBits c).take j).flatten.length =
      ((sessionDraws coin numberBits (zeroCoins S)).take j).flatten.length := by
    rw [List.length_flatten, List.length_flatten, List.map_take, List.map_take, wc, wz]
  have cut : (sessionDraws coin numberBits (zeroCoins (E := E) S)).flatten.drop
      ((sessionDraws coin numberBits (zeroCoins (E := E) S)).take j).flatten.length =
        ((sessionDraws coin numberBits (zeroCoins S)).drop j).flatten := by
    conv => lhs; rw [← List.take_append_drop j (sessionDraws coin numberBits (zeroCoins S)), List.flatten_append]
    simp
  unfold completeCoins
  rw [len, cut, ← List.flatten_append, ← e'', readSessionCoins_back coin numberBits long back S c'' f'']
  rfl

end complete

end Constructions.FlockTyped
