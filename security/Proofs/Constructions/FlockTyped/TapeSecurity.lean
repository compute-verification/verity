module
public import Proofs.Constructions.FlockTyped.EncodedSeed
public import Proofs.Constructions.FlockTyped.SeedDistribution

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint Game
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "points" => draws (draws coinList (24 + Constraints.blocksLog shape)) 2
local notation "coins" => runCoins D commit setup s coinList
local notation "challenges" => sessions points coins
local notation "budget" => Frame.budget 128 512 1536 shape
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape

/-- Private verifier record. The first component is its entire random
tape, including any unused suffix. Only the projected verifier sends
challenges to the peer. The second component contains delivered bits. -/
def recordTape {A : Type} (p : Endpoint Party Bool A) (bs : Message) (_ : Unit) : Message × Message :=
  (bs, proverBits C s least budget p (completeCoins numberCodec 128 shape bs))

/-- Reject incorrectly sized challenge tapes and replay the delivered
bits using the exact challenge decoder. -/
def verifyTape (t : Message × Message) : Bool :=
  decide (t.1.length = challengeBits shape) &&
    ((readSessionCoins numberCodec 128 shape).all t.1).any (fun c => verifyStream C s least c t.2)

theorem verifyTape_iff (bs xs : Message) :
    verifyTape C s least (bs,xs) = true ↔ bs.length = challengeBits shape ∧
      verifyStream C s least (completeCoins numberCodec 128 shape bs) xs = true := by
  by_cases h : bs.length = challengeBits shape
  · simp [verifyTape,h,(challengeTape_complete shape bs h).2.2]
  · simp [verifyTape,h]

theorem verifyTape_run {A : Type} (p : Endpoint Party Bool A) (bs : Message) :
    verifyTape C s least (recordTape C s least p bs ()) = true ↔
      bs.length = challengeBits shape ∧
      (runAgainst verifier prover
        (projectedVerifier C s least budget (completeCoins numberCodec 128 shape bs)) p).any Prod.fst = true := by
  rw [recordTape,verifyTape_iff]
  exact and_congr_right fun h => iff_of_eq (congrArg (· = true) (verifyStream_run C s least budget
    le_rfl p _ (session_fit shape _ (challengeTape_complete shape bs h).1)))

theorem tape_complete (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (tape : List Bool) (long : tapeBits 1536 shape ≤ tape.length) :
    let tapes := seqs [false,true] (challengeBits shape)
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a (_ : Unit) => compiledProver C s least a tape) id
      (recordTape C s least) (fun _ t => verifyTape C s least t = true)
      (fun _ _ event => hits tapes (fun b => event ((),b)) ≤ tapes.length / 2 ^ 122) := by
  intro tapes x a rel
  have perm : (tapes.map (completeCoins numberCodec 128 shape)).Perm challenges :=
    (decoded_tapes shape).trans (verifier_challenges C s least).symm
  have bound := stream_complete_fixed C s least large small space tape long x a rel
  have len := perm.length_eq
  rw [List.length_map] at len
  rw [len]
  refine le_trans (le_of_eq ?_) bound
  have same (ev : SessionCoins F128 shape → Prop) :
      hits challenges ev = hits tapes (fun b => ev (completeCoins numberCodec 128 shape b)) := by
    rw [← hits_map (completeCoins numberCodec 128 shape) tapes ev]
    unfold hits
    exact (perm.symm.countP_eq _)
  rw [same]
  apply hits_congr
  intro b hb
  have exactWidth := ((mem_seqs _).mp hb).1
  dsimp only [recordTape,recordStream,id]
  rw [verifyTape_iff,and_iff_right exactWidth]

/-- For every interactive peer, extraction on fresh uniform verifier
tapes has the same four error terms. See verifier_tapes for the exact
finite product used by this bound. No runtime bound on extraction. -/
theorem tape_knowledge_sound {A : Type}
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let play := projectedReplies (A := A) C s least budget
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordTape (A := A) C s least)
      (fun _ t => verifyTape C s least t = true)
      UsesSeed (fun p x bad => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns (fun c => (play p c).bind (phase).reply.all) x
          (fun r => bad (Prod.map (challengeTape S) (List.map (challengeTape S)) r))) := by
  intro S play
  have fit (c : SessionCoins F128 S) (hc : c ∈ challenges) : c.Fit :=
    session_fit S c ((verifier_challenges C s least).mem_iff.mp hc)
  refine Network.encodeChallenges (fun c => c ∈ challenges) (challengeTape S)
    (completeCoins numberCodec 128 S) (Prod.map (completeCoins numberCodec 128 S) id)
    (fun c hc => completeCoins_tape S c (fit c hc)) ?_ ?_ ?_
    (stream_knowledge_sound (A := A) C s least large small narrow ports reruns positive)
  · intro p c x hc
    dsimp only [recordTape,recordStream,Prod.map,id_eq]
    rw [completeCoins_tape S c (fit c hc)]
  · intro p c x hc
    rw [recordTape,verifyTape_iff,completeCoins_tape S c (fit c hc),and_iff_right (challengeTape_length S c (fit c hc))]
    rfl
  · intro p x bad bad' events
    exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
      (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1))) points coins reruns
      (fun c => (play p c).bind (phase).reply.all) _ x bad bad' (fun _ _ => rfl) events

end Constructions.FlockTyped.Deployed
