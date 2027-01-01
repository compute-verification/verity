module
public import Proofs.Constructions.FlockTyped.ChallengePermutation
public import Proofs.Constructions.FlockTyped.RepetitionDistribution
public import Proofs.Constructions.FlockTyped.StreamSecurity

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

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

/-- On the very sample used for extraction, every fixed sufficient
salt tape gives the deployed completeness bound. Uniform salts are
unnecessary for this conclusion. -/
theorem stream_complete_fixed (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (tape : List Bool) (long : tapeBits 1536 shape ≤ tape.length) :
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a (_ : Unit) => compiledProver C s least a tape) id
      (recordStream C s least) (fun _ t => verifyStream C s least t.1 t.2 = true)
      (fun _ _ event => hits challenges (fun c => event ((),c)) ≤ (challenges).length / 2 ^ 122) := by
  intro x a rel
  have same := verifier_challenges C s least
  rw [same.length_eq]
  refine le_trans (le_of_eq ?_) (iop_complete C s least large small space x a rel)
  let missed := fun c : SessionCoins F128 shape =>
    ¬ IOP.accepts lagrange skip pinned packing omega low shape
      (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true
  refine Eq.trans (b := hits challenges missed) (hits_congr _ ?_) ?_
  · intro c hc
    have fit : ∀ r ∈ coins, r.opening.Fit shape := fit_repetitionProduct _ _ _
    exact not_congr ((stream_iff_direct C s least a tape c
      ⟨fit _ (sessions_rep hc 0),fit _ (sessions_rep hc 1)⟩).trans (and_iff_right long))
  · change hits challenges missed = hits (everySession everyNumber shape) missed
    unfold hits
    exact same.countP_eq _

end Constructions.FlockTyped.Deployed
