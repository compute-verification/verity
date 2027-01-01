module
public import Proofs.Constructions.FlockTyped.SessionCount
public import Proofs.Constructions.FlockTyped.VerifierDistribution

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Common

/-- A fixed-length injection with the correct number of inputs uses
every bit string once. -/
theorem FullSize.encode {A : Type} {xs : List A} {n : Nat}
    (full : FullSize xs n) (write : A → List Bool) (read : List Bool → Option A)
    (width : ∀ x ∈ xs, (write x).length = n) (back : ∀ x ∈ xs, read (write x) = some x) :
    (xs.map write).Perm (seqs [false,true] n) := by
  have unique : (xs.map write).Nodup := full.1.map_on fun x hx y hy eq =>
    Option.some.inj ((back x hx).symm.trans ((congrArg read eq).trans (back y hy)))
  apply List.Subperm.perm_of_length_le
  · refine List.subperm_of_subset unique ?_
    intro w hw
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hw
    exact (mem_seqs _).mpr ⟨width x hx,by simp⟩
  · simp [length_seqs,full.2]

namespace Deployed
open _root_.Flock (F128)
variable (S : Constraints)

def challengeBits : Nat := (drawWidths (sessionTurns S 128)).sum

def challengeTape (c : SessionCoins F128 S) : Message :=
  (sessionDraws numberCodec 128 c).flatten

theorem challengeTape_length (c : SessionCoins F128 S) (fit : c.Fit) :
    (challengeTape S c).length = challengeBits S := by
  rw [challengeTape,List.length_flatten,sessionDraws_widths numberCodec 128
    deployed_codecs.long deployed_codecs.back S c fit]
  rfl

theorem session_fit (c : SessionCoins F128 S) (hc : c ∈ everySession everyNumber S) : c.Fit := by
  obtain ⟨p,_,hp⟩ := List.mem_flatMap.mp hc
  obtain ⟨b,h,hb⟩ := List.mem_flatMap.mp hp
  obtain ⟨d,k,rfl⟩ := List.mem_map.mp hb
  exact ⟨(fit_repetitionDraws h),(fit_repetitionDraws k)⟩

/-- A uniformly random Boolean tape supplies exactly the verifier's
challenge distribution. There is no rejection sampling. -/
theorem challengeTape_perm :
    ((everySession everyNumber S).map (challengeTape S)).Perm (seqs [false,true] (challengeBits S)) := by
  have full : FullSize coinList 128 := ⟨coinList_nodup,coinList_length⟩
  refine FullSize.encode ((FullSize.perm coinList_perm full).session_count S) (challengeTape S)
    (readSessionCoins numberCodec 128 S).all (fun c h => challengeTape_length S c (session_fit S c h)) ?_
  exact fun c h => readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c (session_fit S c h)

theorem completeCoins_tape (c : SessionCoins F128 S) (fit : c.Fit) :
    completeCoins numberCodec 128 S (challengeTape S c) = c := by
  have len := (challengeTape_length S (zeroCoins S) (zeroCoins_fit S)).trans
    (challengeTape_length S c fit).symm
  unfold challengeTape at len ⊢
  unfold completeCoins
  rw [List.drop_eq_nil_of_le len.le,List.append_nil,
    readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit]
  rfl

theorem challengeTape_complete (bs : Message) (len : bs.length = challengeBits S) :
    let c := completeCoins numberCodec 128 S bs
    c ∈ everySession everyNumber S ∧ challengeTape S c = bs ∧
      (readSessionCoins numberCodec 128 S).all bs = some c := by
  have mem : bs ∈ seqs [false,true] (challengeBits S) := (mem_seqs _).mpr ⟨len,by simp⟩
  obtain ⟨c,hc,rfl⟩ := List.mem_map.mp ((challengeTape_perm S).mem_iff.mpr mem)
  have fit := session_fit S c hc
  dsimp only
  rw [completeCoins_tape S c fit]
  exact ⟨hc,rfl,readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit⟩

theorem decoded_tapes :
    ((seqs [false,true] (challengeBits S)).map (completeCoins numberCodec 128 S)).Perm
      (everySession everyNumber S) := by
  refine ((challengeTape_perm S).symm.map (completeCoins numberCodec 128 S)).trans ?_
  rw [List.map_map, Function.comp_def, List.map_congr_left (g := id)
    (fun c h => completeCoins_tape S c (session_fit S c h)),List.map_id]

end Deployed
end Constructions.FlockTyped
