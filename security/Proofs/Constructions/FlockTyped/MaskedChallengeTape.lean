module
public import Proofs.Constructions.FlockTyped.MaskedSessionCount
public import Proofs.Constructions.FlockTyped.MaskedAllRows
public import Proofs.Constructions.FlockTyped.SeedDistribution

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Common
open _root_.Flock (F128)

variable (S : Constraints)

theorem maskedChallengeTape_length (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    (maskedChallengeTape S c).length = maskedChallengeBits S := by
  rw [maskedChallengeBits_eq,maskedChallengeTape_eq S c fit,List.length_flatten,
    maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit]

theorem completeMaskedCoins_tape (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    completeMaskedCoins numberCodec 128 S (maskedChallengeTape S c) = c := by
  have len := (maskedChallengeTape_length S (zeroMaskedCoins S) (zeroMaskedCoins_fit S)).trans
    (maskedChallengeTape_length S c fit).symm
  rw [maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S),maskedChallengeTape_eq S c fit] at len
  rw [maskedChallengeTape_eq S c fit,completeMaskedCoins,List.drop_eq_nil_of_le len.le,List.append_nil,
    readMaskedSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit]
  rfl

/-- Both field enumerations, for completeness and for extraction, give
exactly one occurrence of each bit string of the public length. -/
theorem maskedChallengeTape_perm {xs : List F128} (full : FullSize xs 128) :
    ((everyMaskedSession xs S).map (maskedChallengeTape S)).Perm (seqs [false,true] (maskedChallengeBits S)) := by
  have count := full.masked_session_count S
  rw [← maskedChallengeBits_eq S] at count
  refine FullSize.encode count (maskedChallengeTape S)
    (readMaskedSessionCoins numberCodec 128 S).all (fun c h => maskedChallengeTape_length S c (fit_maskedSession h)) ?_
  intro c h
  rw [maskedChallengeTape_eq S c (fit_maskedSession h)]
  exact readMaskedSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c (fit_maskedSession h)

theorem maskedChallengeTape_complete (bs : Message) (len : bs.length = maskedChallengeBits S) :
    let c := completeMaskedCoins numberCodec 128 S bs
    c ∈ everyMaskedSession everyNumber S ∧ maskedChallengeTape S c = bs ∧
      (Draws.maskedSession (Format.number numberCodec 128) S).all bs = some c := by
  have full : FullSize everyNumber 128 := ⟨Finset.nodup_toList _,length_everyNumber⟩
  have mem : bs ∈ seqs [false,true] (maskedChallengeBits S) := (mem_seqs _).mpr ⟨len,by simp⟩
  obtain ⟨c,hc,rfl⟩ := List.mem_map.mp ((maskedChallengeTape_perm S full).mem_iff.mpr mem)
  have fit := fit_maskedSession hc
  dsimp only
  rw [completeMaskedCoins_tape S c fit]
  refine ⟨hc,rfl,?_⟩
  rw [maskedChallengeTape_eq S c fit,← Draws.maskedSession_eq]
  exact readMaskedSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit

/-- Reading a prefix never replaces any received bit, even for an
arbitrary choice of those bits. Excess input fails. -/
theorem readMaskedPrefix_spec (bs : Message) :
    (readMaskedPrefix S bs).map (maskedChallengeTape S) =
      if bs.length ≤ maskedChallengeBits S then
        some (bs ++ (maskedChallengeTape S (zeroMaskedCoins S)).drop bs.length)
      else none := by
  dsimp only [readMaskedPrefix,maskedChallengeBits]
  apply ChallengePrefix.read_spec
  intro xs len
  obtain ⟨_,eq,read⟩ := maskedChallengeTape_complete S xs len
  rw [read,Option.getD_some,Option.map_some,eq]

/-- The main verifier tape and all rerun tapes are independent and uniform. -/
theorem masked_verifier_tapes (n : Nat) :
    let cs := everyMaskedSession coinList S
    let tapes := seqs [false,true] (maskedChallengeBits S)
    ((Transfer.pairs cs (seqs cs n)).map
      (Prod.map (maskedChallengeTape S) (List.map (maskedChallengeTape S)))).Perm
      (Transfer.pairs tapes (seqs tapes n)) :=
  encoded_seeds _ (maskedChallengeTape_perm S ⟨coinList_nodup,coinList_length⟩) n

end Constructions.FlockTyped.Deployed
