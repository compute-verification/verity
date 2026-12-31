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

/-- **The draw after the moves a** has the width of the move after them. -/
theorem widths_at {ds : List Message} {ts : List Move} (w : ds.map List.length = drawWidths ts) (a b : List Move)
    (bits : Nat) (e : ts = a ++ .draw bits :: b) : (ds[drawCount a]?).map List.length = some bits := by
  rw [← List.getElem?_map, w, e, drawWidths_append, ← length_drawWidths a]
  simp [drawWidths]

/-- **Coins completed from a prefix of their draws**, z's after it: where the draws of any two such coins mix, have the
same widths and read back, coins that fit, drawn as c up to draw j and as z after it. -/
theorem complete_mixed {C : Type} {reader : Draws C} {draws : C → List Message} {fit : C → Prop} {ws : List Nat}
    (mix : Mixes draws fit) (widths : ∀ c, fit c → (draws c).map List.length = ws)
    (back : ∀ c, fit c → reader.all (draws c).flatten = some c) {c z : C} (fc : fit c) (fz : fit z) (j : Nat) :
    ∃ c'', fit c'' ∧ draws c'' = (draws c).take j ++ (draws z).drop j ∧
      (reader.all (((draws c).take j).flatten ++ (draws z).flatten.drop ((draws c).take j).flatten.length)).getD z =
      c'' := by
  obtain ⟨c'', f'', e''⟩ := mix.2 c z fc fz j
  refine ⟨c'', f'', e'', ?_⟩
  have len : ((draws c).take j).flatten.length = ((draws z).take j).flatten.length := by
    rw [List.length_flatten, List.length_flatten, List.map_take, List.map_take, widths c fc, widths z fz]
  have cut : (draws z).flatten.drop ((draws z).take j).flatten.length = ((draws z).drop j).flatten := by
    conv => lhs; rw [← List.take_append_drop j (draws z), List.flatten_append]
    simp
  rw [len, cut, ← List.flatten_append, ← e'', back c'' f'']
  rfl

section widths
variable {E : Type} (coin : Codec E) (numberBits : Nat) (long : ∀ e, (coin.encode e).length = numberBits)
include long

local notation "num" => Format.number coin numberBits

theorem repetitionDraws_widths (back : ∀ e, coin.decode (coin.encode e) = some e)
    (S : Constraints) (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    (repetitionDraws coin numberBits c).map List.length = drawWidths (repetitionTurns S numberBits) := by
  rw [repetitionDraws, repetitionTurns, List.map_append, drawWidths_append, frontDraws_widths coin numberBits long back,
    openingDraws_widths coin numberBits long back S _ fit]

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

end mixes

section coins
variable {E : Type} (coin : Codec E) (numberBits : Nat)

local notation "num" => Format.number coin numberBits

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
  refine (OpeningCoins.fit_iff S _).mpr ⟨by simp [zeroOpeningCoins], ⟨by simp [zeroOpeningCoins], fun i h => ?_⟩,
    by simp [zeroOpeningCoins, lanesAt_last], by simp [zeroOpeningCoins], by simp [zeroOpeningCoins]⟩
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
  exact complete_mixed (mixes_session coin numberBits S) (sessionDraws_widths coin numberBits long back S)
    (readSessionCoins_back coin numberBits long back S) fit (zeroCoins_fit S) j

end complete

end Constructions.FlockTyped
