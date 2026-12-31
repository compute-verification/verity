module

public import Proofs.Constructions.FlockTyped.HonestRun
public import Proofs.Constructions.FlockTyped.OpeningCausal

/-! The coins the honest prover reads: those it completes from the draws so far, with the zero coins' after them, are
coins of the schedule's lengths, drawn the same up to there (`completeCoins_mixed`). -/

@[expose] public section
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
      completeCoins coin numberBits S ((sessionDraws coin numberBits c).take j).flatten = c'' :=
  complete_mixed (mixes_session coin numberBits S) (sessionDraws_widths coin numberBits long back S)
    (readSessionCoins_back coin numberBits long back S) fit (zeroCoins_fit S) j

end complete

end Constructions.FlockTyped
