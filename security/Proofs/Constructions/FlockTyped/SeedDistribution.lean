module
public import constructions.FlockTyped.Statement
public import Proofs.Constructions.FlockTyped.ChallengePermutation
public import Proofs.Constructions.FlockTyped.RepetitionDistribution
public import Proofs.Constructions.FlockTyped.DeployedCoins
public import Proofs.Constructions.FlockTyped.OpeningSoundRun
public import Proofs.Constructions.FlockTyped.ChallengeTape

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Rounds Rounds.Execution

theorem encoded_sequences {A B : Type} (f : A → B) {xs : List A} {ys : List B}
    (p : (xs.map f).Perm ys) (n : Nat) :
    ((seqs xs n).map (List.map f)).Perm (seqs ys n) := by
  induction n with
  | zero => exact .refl _
  | succ n ih =>
    rw [seqs_succ,seqs_succ,List.map_flatMap]
    have step := p.flatMap (fun b _ => ih.map (b :: ·))
    simpa only [List.flatMap_map,List.map_map,Function.comp_def,List.map_cons] using step

theorem encoded_seeds {A B : Type} (f : A → B) {xs : List A} {ys : List B}
    (p : (xs.map f).Perm ys) (n : Nat) :
    ((Transfer.pairs xs (seqs xs n)).map (Prod.map f (List.map f))).Perm
      (Transfer.pairs ys (seqs ys n)) := by
  have step := p.flatMap (fun b _ => (encoded_sequences f p n).map (Prod.mk b))
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,Prod.map]
  simpa only [List.flatMap_map,List.map_map,Function.comp_def] using step

namespace Deployed
/-- The explicit enumeration used for the low-bit uniformity proof
visits the field exactly as often as the abstract enumeration. -/
theorem coinList_perm : coinList.Perm everyNumber := by
  apply List.Subperm.perm_of_length_le
  · exact List.subperm_of_subset coinList_nodup (by simp [List.subset_def,everyNumber])
  · rw [coinList_length,length_everyNumber]

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "points" => draws (draws coinList (24 + Constraints.blocksLog shape)) 2
local notation "coins" => runCoins D commit setup s coinList
local notation "challenges" => sessions points coins

/-- The verifier challenges of the knowledge experiment and the direct
IOP completeness experiment coincide as multisets. -/
theorem verifier_challenges :
    (challenges).Perm (everySession everyNumber shape) :=
  (sessions_perm coinList shape).trans (everySession_perm coinList_perm shape)

/-- The main run and each extractor rerun receive independent uniform
bit strings of the same public length. Multiplicities are preserved. -/
theorem verifier_tapes (n : Nat) :
    let tapes := seqs [false,true] (challengeBits shape)
    ((seededDraws points coins (seqs challenges n)).map
      (Prod.map (challengeTape shape) (List.map (challengeTape shape)))).Perm
      (Transfer.pairs tapes (seqs tapes n)) := by
  intro tapes
  rw [seededDraws_pairs]
  exact encoded_seeds _ (((verifier_challenges C s least).map _).trans (challengeTape_perm shape)) n

end Deployed
end Constructions.FlockTyped
