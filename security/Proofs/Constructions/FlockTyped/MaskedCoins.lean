import Proofs.Constructions.FlockTyped.HonestCoins
import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The coins the masked honest prover reads, as `HonestCoins.lean` has Flock's: every draw of masked coins of the
deployed lengths has its move's width (`maskedSessionDraws_widths`), the masked coins mix (`mixes_maskedSession`), and
the coins the prover completes from the draws so far are such coins, drawn the same up to there
(`completeMaskedCoins_mixed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section fit
variable {E : Type}

/-- Level 0 of the masked schedule, and the levels after it, as the masked fit reads them. -/
theorem hiddenFit_levels {S : Constraints} {k : HiddenCoins E} (fit : k.opening.FitAt (hiddenSchedule S.m) S) :
    ∃ f₀ fs, k.opening.folds = f₀ :: fs ∧ fs.length = levelsAt S.m - 2 ∧ f₀.rounds.length = lanesAt S.m 0 ∧
      f₀.samples.length = 2 ∧ (∀ zb ∈ f₀.samples, zb.1.length = (levelAt S.m 1).cols + 4) ∧
      f₀.query.queries.length = hiddenQueries S.m ∧
      f₀.query.alpha.length = Nat.log2 (hiddenQueries S.m - 1) + 1 ∧
      (∀ i (h : i < fs.length), FoldFits S.m (1 + i) fs[i]) ∧ k.opening.point.length = S.m - 7 ∧
      k.opening.rounds.length = 4 ∧
      k.opening.query.queries.length = (levelAt S.m (levelsAt S.m - 1)).queries ∧
      k.opening.query.alpha.length = Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1 := by
  obtain ⟨fp, ff, each, fr, fq⟩ := fit
  rw [length_hiddenSchedule] at ff
  have R3 := levelsAt_ge S.m
  have last : (hiddenSchedule S.m).getD ((hiddenSchedule S.m).length - 1) ⟨0, 0, 0, 0⟩ =
      levelAt S.m (levelsAt S.m - 1) := by
    rw [length_hiddenSchedule, show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega]
    exact hiddenSchedule_succ S.m _ (by omega)
  rw [last] at fq
  generalize hfo : k.opening.folds = folds at ff each
  match folds, ff, each with
  | [], ff, _ => exact absurd ff (by simp; omega)
  | f₀ :: fs, ff, each =>
  obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := each 0 (by simp)
  simp only [List.get_eq_getElem, List.getElem_cons_zero] at g₁ g₂ g₃ g₄ g₅
  rw [hiddenSchedule_zero] at g₁ g₄ g₅
  rw [hiddenSchedule_succ S.m 0 (by omega)] at g₃
  refine ⟨f₀, fs, rfl, by simp at ff; omega, g₁, g₂, g₃, g₄, g₅, fun i h => ?_, fp, fr, fq⟩
  obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := each (i + 1) (by simp; omega)
  simp only [List.get_eq_getElem, List.getElem_cons_succ] at h₁ h₂ h₃ h₄ h₅
  have lt : i + 1 < levelsAt S.m := by simp at ff; omega
  have lt' : i + 1 + 1 < levelsAt S.m := by simp at ff; omega
  rw [hiddenSchedule_succ S.m i lt] at h₁ h₄ h₅
  rw [hiddenSchedule_succ S.m (i + 1) lt'] at h₃
  rw [Nat.add_comm 1 i]
  exact ⟨by simpa [lanesAt] using h₁, h₂, h₃, h₄, h₅⟩

end fit

section widths
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits)
include long

local notation "num" => Format.number coin numberBits

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem hiddenOpeningDraws_widths (S : Constraints) (k : HiddenCoins E) (fit : k.opening.FitAt (hiddenSchedule S.m) S) :
    (hiddenOpeningDraws coin numberBits k).map List.length = drawWidths (hiddenOpeningTurns S.m numberBits) := by
  obtain ⟨f₀, fs, e, nf, g₁, g₂, g₃, g₄, g₅, fits, fp, fr, fq, fa⟩ := hiddenFit_levels fit
  obtain ⟨⟨point, batch, folds, rounds, query⟩, pair⟩ := k
  simp only at e fp fr fq fa
  subst e
  obtain ⟨rs, ss, q⟩ := f₀
  simp only at g₁ g₂ g₃ g₄ g₅
  match ss, g₂ with
  | [(z₀, β₀), (z₁, β₁)], _ =>
  have z₀l := g₃ (z₀, β₀) (by simp)
  have z₁l := g₃ (z₁, β₁) (by simp)
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have F := foldsDraws_widths coin numberBits long S.m (levelsAt S.m - 2) fs 1 nf fits
  simp only [hiddenOpeningDraws, hiddenOpeningTurns, List.headD_cons, List.tail_cons, List.map_append,
    drawWidths_append, F, drawWidths_laneTurns, map_length_const _ _ (length_wide coin numberBits long), g₁, fr, lanesLast,
    tailDraws, queryDraws_widths coin numberBits long, fq, fa]
  simp [drawWidths, closeTurns, lastTurns, length_countWrite coin numberBits long, length_number coin numberBits long,
    length_wide coin numberBits long, fp, z₀l, z₁l, g₄, g₅]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem maskedRepetitionDraws_widths (S : Constraints) (c : MaskedCoins E S) (fit : c.Fit) :
    (maskedRepetitionDraws coin numberBits c).map List.length = drawWidths (maskedRepetitionTurns S numberBits) := by
  obtain ⟨fo, fb, fc⟩ := fit
  rw [maskedRepetitionDraws, maskedRepetitionTurns, List.map_append, List.map_append, drawWidths_append,
    drawWidths_append, drawWidths_append, frontDraws_widths coin numberBits long,
    hiddenOpeningDraws_widths coin numberBits long S c.opening fo]
  simp [drawWidths, innerDraws, innerTurns, length_countWrite coin numberBits long, length_number coin numberBits long,
    fb, fc]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **Every masked draw has its move's width**, for coins of the deployed lengths. -/
theorem maskedSessionDraws_widths (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) :
    (maskedSessionDraws coin numberBits c).map List.length = drawWidths (maskedSessionTurns S numberBits) := by
  have points : ((Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points).length =
      2 * (24 + S.blocksLog) * numberBits := by
    rw [Nat.mul_assoc]
    exact length_writeVector _ _ (length_vector coin numberBits long _) 2 c.points
  rw [maskedSessionDraws, maskedSessionTurns, List.map_append, List.map_append, List.map_cons, List.map_nil, points,
    maskedRepetitionDraws_widths coin numberBits long S _ fit.1,
    maskedRepetitionDraws_widths coin numberBits long S _ fit.2]
  simp [drawWidths_append, drawWidths]

end widths

section mixes
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat)

local notation "num" => Format.number coin numberBits

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem mixes_hiddenOpening (S : Constraints) :
    Mixes (hiddenOpeningDraws coin numberBits) fun k : HiddenCoins E => k.opening.FitAt (hiddenSchedule S.m) S := by
  have R3 := levelsAt_ge S.m
  have m := mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs)
      fun xs => xs.length = S.m - 7)
    (mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_map (num).wide.write (lanesAt S.m 0))
    (mixes_prod (mixes_single (num).wide.write fun _ => True)
    (mixes_prod (mixes_single (num).wide.write fun _ => True)
    (mixes_prod (mixes_samples coin numberBits ((levelAt S.m 1).cols + 4))
    (mixes_prod (mixes_query coin numberBits (hiddenQueries S.m) (Nat.log2 (hiddenQueries S.m - 1) + 1))
    (mixes_prod (mixes_flatMap (foldDraws coin numberBits) (FoldFits S.m) (mixes_fold coin numberBits S.m)
        (levelsAt S.m - 2) 1)
    (mixes_prod (mixes_map (num).wide.write 4)
      (mixes_query coin numberBits (levelAt S.m (levelsAt S.m - 1)).queries
        (Nat.log2 ((levelAt S.m (levelsAt S.m - 1)).queries - 1) + 1))))))))))
  refine mixes_of m _ _ (fun k fit => ?_) (fun p h => ?_)
  · obtain ⟨f₀, fs, e, nf, g₁, g₂, g₃, g₄, g₅, fits, fp, fr, fq, fa⟩ := hiddenFit_levels (E := E) fit
    refine ⟨(k.opening.point, k.opening.batch, f₀.rounds, k.pair.1, k.pair.2, f₀.samples, f₀.query, fs, k.opening.rounds,
      k.opening.query), ⟨fp, trivial, g₁, trivial, trivial, ⟨g₂, g₃⟩, ⟨g₄, g₅⟩, ⟨nf, fits⟩, fr, fq, fa⟩, ?_⟩
    simp [hiddenOpeningDraws, e, tailDraws]
  · obtain ⟨fp, -, g₁, -, -, ⟨g₂, g₃⟩, ⟨g₄, g₅⟩, ⟨nf, fits⟩, fr, fq, fa⟩ := h
    refine ⟨⟨⟨p.1, p.2.1, ⟨p.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1⟩ :: p.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.1,
      p.2.2.2.2.2.2.2.2.2⟩, (p.2.2.2.1, p.2.2.2.2.1)⟩, ?_, by simp [hiddenOpeningDraws, tailDraws]⟩
    have last : (hiddenSchedule S.m).getD ((hiddenSchedule S.m).length - 1) ⟨0, 0, 0, 0⟩ =
        levelAt S.m (levelsAt S.m - 1) := by
      rw [length_hiddenSchedule, show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega]
      exact hiddenSchedule_succ S.m _ (by omega)
    refine ⟨fp, by simp [length_hiddenSchedule, nf]; omega, fun l h => ?_, fr, by rw [last]; exact ⟨fq, fa⟩⟩
    cases l with
    | zero =>
      simp only [List.get_eq_getElem, List.getElem_cons_zero]
      rw [hiddenSchedule_zero, hiddenSchedule_succ S.m 0 (by omega)]
      exact ⟨g₁, g₂, g₃, g₄, g₅⟩
    | succ i =>
      simp only [List.length_cons] at h
      simp only [List.get_eq_getElem, List.getElem_cons_succ]
      obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := fits i (by omega)
      rw [Nat.add_comm 1 i] at h₁ h₃ h₄ h₅
      rw [hiddenSchedule_succ S.m i (by omega), hiddenSchedule_succ S.m (i + 1) (by omega)]
      exact ⟨by simpa [lanesAt] using h₁, h₂, h₃, h₄, h₅⟩

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem mixes_maskedRepetition (S : Constraints) :
    Mixes (maskedRepetitionDraws coin numberBits) fun c : MaskedCoins E S => c.Fit := by
  have front := mixes_prod (mixes_single (fun v : Fin (S.m - 13) → E => (Format.vector num (S.m - 13)).write v)
      fun _ => True)
    (mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_ofFn (n := S.m - 6) (num).write)
    (mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_ofFn (n := S.kLog - 6) (num).write)
    (mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_ofFn (n := S.claims) (Format.vector num 7).write)
      (mixes_single (fun v : Fin S.claims → E => (Format.vector num S.claims).write v) fun _ => True))))))))
  have inner := mixes_prod (mixes_single (num).write fun _ => True)
    (mixes_prod (mixes_single (fun xs : List E => (Format.count num xs.length).write xs) fun xs => xs.length = 10)
    (mixes_prod (mixes_single (num).write fun _ => True)
      (mixes_single (fun xs : List E => (Format.count num xs.length).write xs) fun xs => xs.length = innerQueries)))
  refine mixes_of (mixes_prod front (mixes_prod (mixes_hiddenOpening coin numberBits S) inner)) _ _
    (fun c h => ⟨((c.plain.zerocheck.outer, c.plain.zerocheck.z, c.plain.zerocheck.ρ, c.plain.lincheck.α,
        c.plain.lincheck.β, c.plain.lincheck.rounds, c.plain.lincheck.last, c.plain.ringSwitch.points,
        c.plain.ringSwitch.batch), c.opening, c.inner.sacrifice, c.inner.batch, c.inner.β, c.inner.columns),
      by simpa [MaskedCoins.opening] using ⟨h.1, h.2.1, h.2.2⟩,
      by simp [maskedRepetitionDraws, frontDraws, innerDraws]⟩)
    fun p h => ⟨⟨⟨⟨p.1.1, p.1.2.1, p.1.2.2.1⟩, ⟨p.1.2.2.2.1, p.1.2.2.2.2.1, p.1.2.2.2.2.2.2.1, p.1.2.2.2.2.2.1⟩,
        ⟨p.1.2.2.2.2.2.2.2.1, p.1.2.2.2.2.2.2.2.2⟩, p.2.1.opening⟩, p.2.1.pair,
        ⟨p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩⟩,
      ⟨h.2.1, h.2.2.2.1, h.2.2.2.2.2⟩, by simp [maskedRepetitionDraws, frontDraws, innerDraws, MaskedCoins.opening]⟩

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- **The masked coins mix.** -/
theorem mixes_maskedSession (S : Constraints) :
    Mixes (maskedSessionDraws coin numberBits) (MaskedSessionCoins.Fit (E := E) (S := S)) :=
  mixes_of (mixes_prod (mixes_single (fun v : LinkPoints E S =>
      (Format.vector (Format.vector num (24 + S.blocksLog)) 2).write v) fun _ => True)
    (mixes_prod (mixes_maskedRepetition coin numberBits S) (mixes_maskedRepetition coin numberBits S))) _ _
    (fun c h => ⟨(c.points, c.first, c.second), ⟨trivial, h⟩, by simp [maskedSessionDraws]⟩)
    (fun p h => ⟨⟨p.1, p.2.1, p.2.2⟩, h.2, by simp [maskedSessionDraws]⟩)

end mixes

section complete
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] (coin : Codec E)
  (numberBits : Nat)

omit [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
theorem zeroMaskedCoins_fit (S : Constraints) : (zeroMaskedCoins (E := E) S).Fit := by
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have o : MaskedCoins.Fit (S := S) ((zeroMaskedCoins (E := E) S).first) := by
    refine ⟨⟨by simp [zeroMaskedCoins, zeroCoins, zeroOpeningCoins], ?_, fun l h => ?_, ?_, ?_⟩, by simp [zeroMaskedCoins],
      by simp [zeroMaskedCoins]⟩
    · simp [zeroMaskedCoins, zeroCoins, zeroOpeningCoins, length_hiddenSchedule]
    · simp only [zeroMaskedCoins, zeroCoins, zeroOpeningCoins] at h ⊢
      simp only [List.length_modifyHead, List.length_map, List.length_range] at h
      cases l with
      | zero =>
        rw [hiddenSchedule_zero, hiddenSchedule_succ S.m 0 (by omega)]
        obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m - 1 = n + 1 := ⟨levelsAt S.m - 2, by omega⟩
        simp [hn, List.range_succ_eq_map, hiddenLevel, lanesAt]
      | succ i =>
        rw [hiddenSchedule_succ S.m i (by omega), hiddenSchedule_succ S.m (i + 1) (by omega)]
        obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m - 1 = n + 1 := ⟨levelsAt S.m - 2, by omega⟩
        simp [hn, List.range_succ_eq_map, lanesAt]
    · simp [zeroMaskedCoins, zeroCoins, zeroOpeningCoins, lanesLast]
    · have last : (hiddenSchedule S.m).getD ((hiddenSchedule S.m).length - 1) ⟨0, 0, 0, 0⟩ =
          levelAt S.m (levelsAt S.m - 1) := by
        rw [length_hiddenSchedule, show levelsAt S.m - 1 = (levelsAt S.m - 2) + 1 by omega]
        exact hiddenSchedule_succ S.m _ (by omega)
      simp only [zeroMaskedCoins, zeroCoins, zeroOpeningCoins, last]
      simp
  exact ⟨o, o⟩

variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

/-- **The coins the masked honest prover completes** from the first j draws of coins of the deployed lengths are coins
of those lengths, drawn the same in their first j draws and as the zero coins after. -/
theorem completeMaskedCoins_mixed (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) (j : Nat) :
    ∃ c'' : MaskedSessionCoins E S, c''.Fit ∧
      maskedSessionDraws coin numberBits c'' =
        (maskedSessionDraws coin numberBits c).take j ++ (maskedSessionDraws coin numberBits (zeroMaskedCoins S)).drop j ∧
      completeMaskedCoins coin numberBits S ((maskedSessionDraws coin numberBits c).take j).flatten = c'' := by
  obtain ⟨c'', f'', e''⟩ := (mixes_maskedSession coin numberBits S).2 c (zeroMaskedCoins S) fit (zeroMaskedCoins_fit S) j
  refine ⟨c'', f'', e'', ?_⟩
  have wc := maskedSessionDraws_widths coin numberBits long S c fit
  have wz := maskedSessionDraws_widths coin numberBits long S (zeroMaskedCoins S) (zeroMaskedCoins_fit S)
  have len : ((maskedSessionDraws coin numberBits c).take j).flatten.length =
      ((maskedSessionDraws coin numberBits (zeroMaskedCoins S)).take j).flatten.length := by
    rw [List.length_flatten, List.length_flatten, List.map_take, List.map_take, wc, wz]
  have cut : (maskedSessionDraws coin numberBits (zeroMaskedCoins (E := E) S)).flatten.drop
      ((maskedSessionDraws coin numberBits (zeroMaskedCoins (E := E) S)).take j).flatten.length =
        ((maskedSessionDraws coin numberBits (zeroMaskedCoins S)).drop j).flatten := by
    conv => lhs; rw [← List.take_append_drop j (maskedSessionDraws coin numberBits (zeroMaskedCoins S)),
      List.flatten_append]
    simp
  unfold completeMaskedCoins
  rw [len, cut, ← List.flatten_append, ← e'', readMaskedSessionCoins_back coin numberBits long back S c'' f'']
  rfl

end complete

end Constructions.FlockTyped
