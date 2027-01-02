module
public import Proofs.Constructions.FlockTyped.MaskedAllRows
public import Proofs.Constructions.FlockTyped.SeedDistribution

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Common
open _root_.Flock (F128)

variable (S : Constraints)

/-- Both field enumerations, for completeness and for extraction, give
exactly one occurrence of each bit string of the public length. -/
theorem maskedChallengeTape_perm {xs : List F128} (full : FullSize xs 128) :
    ((everyMaskedSession xs S).map (maskedChallengeTape S)).Perm (seqs [false,true] (maskedChallengeBits S)) :=
  FullSize.encode (masked_sample_space S full) (maskedChallengeTape S) fun c h =>
    decode_maskedChallengeTape S c (fit_maskedSession h)

/-- On a full tape the live reader succeeds, so the fallback is irrelevant. -/
theorem maskedChallengeTape_complete (bs : Message) (len : bs.length = maskedChallengeBits S) :
    let c := (readMaskedPrefix S bs).getD (zeroMaskedCoins S)
    c.Fit ∧ maskedChallengeTape S c = bs := by
  obtain ⟨c,hc,eq,read⟩ := Draws.read_full (maskedChallengeTape_perm S everyNumber_full)
    (fun c h => decode_maskedChallengeTape S c (fit_maskedSession h)) len
  dsimp only
  rw [readMaskedPrefix,ChallengePrefix.read_full _ (pad := maskedChallengeTape S (zeroMaskedCoins S)) len,
    read,Option.getD_some]
  exact ⟨fit_maskedSession hc,eq⟩

/-- Reading a prefix never replaces any received bit, even for an
arbitrary choice of those bits. Excess input fails. -/
theorem readMaskedPrefix_spec (bs : Message) :
    (readMaskedPrefix S bs).map (maskedChallengeTape S) =
      if bs.length ≤ maskedChallengeBits S then
        some (bs ++ (maskedChallengeTape S (zeroMaskedCoins S)).drop bs.length)
      else none :=
  Draws.read_prefix (maskedChallengeTape_perm S everyNumber_full)
    (fun c h => decode_maskedChallengeTape S c (fit_maskedSession h)) bs

/-- The main verifier tape and all rerun tapes are independent and uniform. -/
theorem masked_verifier_tapes (n : Nat) :
    let cs := everyMaskedSession coinList S
    let tapes := seqs [false,true] (maskedChallengeBits S)
    ((Transfer.pairs cs (seqs cs n)).map
      (Prod.map (maskedChallengeTape S) (List.map (maskedChallengeTape S)))).Perm
      (Transfer.pairs tapes (seqs tapes n)) :=
  encoded_seeds _ (maskedChallengeTape_perm S ⟨coinList_nodup,coinList_length⟩) n

end Constructions.FlockTyped.Deployed
