module

public import security.Proofs.Transmission
public import Proofs.Constructions.FlockTyped.HonestRun
public import Proofs.Constructions.FlockTyped.PhaseDomain
public import Proofs.Constructions.FlockTyped.OpeningCausal

/-! The coins the honest prover reads: those it completes from the draws so far, with the zero coins' after them, are
coins of the schedule's lengths, drawn the same up to there (`completeCoins_mixed`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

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
  ChallengePrefix.complete_mixed (Draws.session (Format.number coin numberBits) S).all
    (mixes_session coin numberBits S).2 (sessionDraws_widths coin numberBits long back S)
    (Draws.session_back coin numberBits long back S) fit (zeroCoins_fit S) j

end complete

theorem completeCoins_fit {E : Type} [OfNat E 0] (coin : Codec E) (bits : Nat) (S : Constraints)
    (bs : Message) : (completeCoins coin bits S bs).Fit := by
  rw [← sessionPhase_fits coin bits .nothing 0]
  unfold completeCoins
  rw [← Draws.session_eq coin bits .nothing 0 S]
  exact Phase.fits_default _ _ ((sessionPhase_fits ..).mpr (zeroCoins_fit S))

end Constructions.FlockTyped
