module
public import Proofs.Constructions.FlockTyped.StreamVerifier
public import Proofs.Constructions.FlockTyped.DirectRun
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

open Endpoint Game
/-- The same challenge-and-stream record for the honest and arbitrary
prover experiments. All receive widths and the limit are public. -/
def recordStream {A : Type} (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (_ : Unit) :=
  (c,proverBits C s least (Frame.budget 128 512 1536 shape) p c)

theorem stream_complete (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    let draws := uniformDraws everyNumber 1536 shape
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a tape => compiledProver C s least a tape) id
      (recordStream C s least) (fun _ t => verifyStream C s least t.1 t.2 = true)
      (fun _ _ event => hits draws event ≤ draws.length / 2 ^ 122) := by
  intro draws x a rel
  apply le_trans _ (projected_complete_at_budget C s least large small space _ le_rfl x a rel)
  apply le_of_eq
  apply hits_congr
  intro d mem
  have fit : d.2.Fit := ⟨(drawn_uniform 1536 _ d mem).1,(drawn_uniform 1536 _ d mem).2.1⟩
  dsimp only [recordStream,id]
  rw [verifyStream_run C s least _ le_rfl _ d.2 fit]

/-- Security for streams delivered by an arbitrary fixed peer, including
incomplete streams. A transcript manufactured after learning the challenges
is outside the interaction. Extraction remains unbounded. -/
theorem stream_knowledge_sound {A : Type}
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordStream (A := A) C s least)
      (fun _ t => verifyStream C s least t.1 t.2 = true)
      QueriesSeed (projectedBound (A := A) C s least (Frame.budget 128 512 1536 S) reruns) := by
  intro S
  let coins := runCoins D commit setup s coinList
  let k := Frame.budget 128 512 1536 S
  obtain ⟨E,uses,sound⟩ := proverBits_knowledge_sound (A := A) C s least k large small narrow ports reruns positive
  refine ⟨E,uses,fun p x => ?_⟩
  refine projectedBound.onSupport C s least k reruns p x _ _ ?_ (sound p x)
  intro r hc _
  have fit : ∀ ch ∈ coins, ch.opening.Fit S := fit_repetitionProduct _ _ _
  have good : r.1.Fit := ⟨fit _ (sessions_rep hc 0),fit _ (sessions_rep hc 1)⟩
  dsimp only [recordStream,id]
  rw [verifyStream_iff C s least k r.1 good,and_iff_left (le_refl k)]

end Constructions.FlockTyped.Deployed
