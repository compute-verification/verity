module

public import Proofs.Constructions.FlockTyped.HonestCoins
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The coins the masked honest prover completes from the draws so far are coins of the deployed lengths, drawn the same
up to there (`completeMaskedCoins_mixed`), as `HonestCoins.lean` has Flock's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E : Type} (coin : Codec E) (numberBits : Nat)

theorem zeroMaskedCoins_fit [OfNat E 0] (S : Constraints) : (zeroMaskedCoins (E := E) S).Fit := by
  have R3 := levelsAt_ge S.m
  obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m - 1 = n + 1 := ⟨levelsAt S.m - 2, by omega⟩
  have o : MaskedCoins.Fit (S := S) (zeroMaskedCoins (E := E) S).first := by
    refine ⟨?_, by simp [zeroMaskedCoins], by simp [zeroMaskedCoins]⟩
    simp only [zeroMaskedCoins, zeroCoins, zeroOpeningCoins, hn, List.range_succ_eq_map, List.map_cons,
        List.modifyHead_cons]
    rw [hiddenFit_iff]
    simp [FoldFits, hn, Nat.add_comm 1]
    omega
  exact ⟨o, o⟩

theorem completeMaskedCoins_fit [OfNat E 0] (S : Constraints) (bs : Message) :
    (completeMaskedCoins coin numberBits S bs).Fit := by
  rw [← maskedSessionPhase_fits coin numberBits .nothing 0]
  unfold completeMaskedCoins
  rw [← Draws.maskedSession_eq coin numberBits .nothing 0 S]
  exact Phase.fits_default _ _ ((maskedSessionPhase_fits ..).mpr (zeroMaskedCoins_fit S))

/-- **The coins the masked honest prover completes** from the first j draws of coins of the deployed lengths are coins
of those lengths, drawn the same in their first j draws and as the zero coins after. -/
theorem completeMaskedCoins_mixed [OfNat E 0] (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (S : Constraints) (c : MaskedSessionCoins E S) (fit : c.Fit) (j
    : Nat) :
    ∃ c'' : MaskedSessionCoins E S, c''.Fit ∧
      maskedSessionDraws coin numberBits c'' =
        (maskedSessionDraws coin numberBits c).take j ++ (maskedSessionDraws coin numberBits (zeroMaskedCoins S)).drop j ∧
      completeMaskedCoins coin numberBits S ((maskedSessionDraws coin numberBits c).take j).flatten = c'' :=
  ChallengePrefix.complete_mixed (Draws.maskedSession (Format.number coin numberBits) S).all
    (mixes_maskedSession coin numberBits S).2 (maskedSessionDraws_widths coin numberBits long back S)
    (Draws.maskedSession_back coin numberBits long back S) fit (zeroMaskedCoins_fit S) j

end Constructions.FlockTyped
