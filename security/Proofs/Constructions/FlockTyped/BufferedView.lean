module
public import security.Proofs.Endpoint.Framing
public import Proofs.Constructions.FlockTyped.Delivery
public import Proofs.Constructions.FlockTyped.ProjectedView

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => constraints C s least

open Endpoint Game
open scoped ENNReal
variable {A : Type}
local notation "Witness" => Opening D (Blind := Bits blindBits)

local notation "sizes" => Frame.replyBits 128 512 1536 shape

/-- Live circuit replies on all possible prefixes of the public request.
No honest challenge distribution is required. -/
theorem programReply_width (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : Message) (long : tapeBits 1536 shape ≤ t.length)
    (i : Nat) (xs : Message) (short : xs.length ≤ challengeBits shape) :
    (programReply C s least a t i xs).map List.length = (sizes)[i]? := by
  have len : (xs ++ (challengeTape shape (zeroCoins shape)).drop xs.length).length =
      challengeBits shape := by
    rw [List.length_append,List.length_drop,← challengeBits]
    omega
  obtain ⟨c,fit,e⟩ := challengeTape_complete shape _ len
  rw [programReply,readPrefix,ChallengePrefix.read,← challengeBits,ite_eq_left short,← e,decode_challengeTape shape c fit,
    Option.bind_eq_bind,Option.bind_some,compileResponse_eq C s least a t long c fit,
    Option.bind_eq_bind,Option.bind_some,← List.getElem?_map,honest_sizes C s least lo hi a t long c fit]

/-- Replay only delivered bits. The public request specifies when to
receive challenges. Its dummy replies contribute widths but no values. -/
def replayBits (S : Constraints) (q : Endpoint Party Bool A) (bs : Message) :=
  let blanks := fun i (_ : Message) =>
    (Frame.replyBits 128 512 1536 S)[i]?.map (List.replicate · false)
  let p := answerTo verifier blanks (sessionRequest S (zeroCoins S)) 0 []
  (connect prover verifier (supply none p bs) q).1

private theorem replayBits_empty (S : Constraints) (q : Endpoint Party Bool A) :
    replayBits S q [] = [] := by
  unfold replayBits
  dsimp only
  rw [sessionRequest,Network.request,Network.twice,answerTo]
  simp only [Frame.replyBits,List.getElem?_cons_zero,
    Option.map_some,Frame.capBits,Frame.blockBits,← Nat.add_assoc,List.replicate_succ,sendAll]
  cases q <;> rfl

/-- Even for an arbitrary adaptive auditor, the delivered prover bits
determine the full log. An inadequate salt tape yields the empty log
because the prover must deliver a nonempty cap before any challenge. -/
theorem replayBits_eq (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : Message) (q : Endpoint Party Bool A) :
    let log := (connect prover verifier (compiledProver C s least a t) q).1
    replayBits shape q (sentValues prover log) = log := by
  dsimp only
  by_cases enough : tapeBits 1536 shape ≤ t.length
  · refine Eq.trans ?_ (connect_supply_log prover verifier none (compiledProver C s least a t) q)
    rw [compiledProver,ite_eq_left enough]
    unfold replayBits
    dsimp only
    have fixed : (sessionRequest shape (zeroCoins shape)).Nonadaptive :=
      Network.request_nonadaptive _ _ _ _
    refine congrArg (fun p => (connect prover verifier p q).1)
      (fixed.supply_answerTo (n := challengeBits shape) _ _ _ _ ?_ ?_)
    · rw [List.length_nil,Nat.zero_add]
      exact le_rfl
    intro i xs short
    rw [programReply_width C s least lo hi a t enough i xs short]
    cases (sizes)[i]? <;> simp
  · rw [compiledProver,ite_eq_right enough]
    have empty : (connect prover verifier (.done (none : Option Unit)) q).1 = [] := by
      cases q <;> rfl
    rw [empty]
    exact replayBits_empty _ _

/-- The same pair of prior state and delivered bits used by the tape
verifier recovers every interruption for arbitrary replacements of it. -/
theorem replayBits_view (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    {T : Type} (q : T → Endpoint Party Bool A) (a : Witness) (salt : Message) (t : T) :
    replayView prover verifier (replayBits shape) q
      (t,incoming verifier prover (q t) (compiledProver C s least a salt)) =
      (t,interruptedView C s least a salt (q t)) := by
  refine replayView_of_log prover verifier
    (peers_idle verifier_ne_prover.symm (compiledProver C s least a salt) (q t))
    (replayBits shape) q t _ rfl ?_
  rw [incoming,connect_swap_log verifier prover,replayBits_eq C s least lo hi]
  rfl

private theorem recover_log (a : Witness) (t : Message) (q : Endpoint Party Bool A) :
    recoverView prover verifier q (interruptedView C s least a t q) =
      (connect prover verifier (compiledProver C s least a t) q).1 := by
  unfold interruptedView
  generalize compiledProver C s least a t = p
  exact recover_prefix prover verifier (peers verifier_ne_prover.symm p q)
    (peers_idle verifier_ne_prover.symm p q)

/-- The same public request drives the buffering peer and the live prover.
An inadequate salt tape leaves the peer waiting for the first cap.
No reply has been offered in that case. -/
theorem buffered_view (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : Message) (q : Endpoint Party Bool A) :
    let peer := buffer prover verifier sizes (sessionRequest shape (zeroCoins shape)) q 0
    let log := recoverView prover verifier peer (interruptedView C s least a t peer)
    (localResult verifier prover peer log).getD [] = replyView C s least a t q := by
  intro peer
  dsimp only
  rw [recover_log,connect_swap_log prover verifier,localResult_connect,compiledProver,replyView]
  unfold peer
  split
  · rename_i enough
    rw [buffer_offered prover verifier verifier_ne_prover.symm _ _ _ _ _ _ _
      (programReply_width C s least lo hi a t enough)]
    · rfl
    intro answers
    rw [session_sends shape,List.length_nil,Nat.zero_add]
    exact le_rfl
  · rw [sessionRequest,Network.request,Network.twice,buffer]
    simp only [Frame.replyBits,List.getElem?_cons_zero,Frame.capBits,Frame.blockBits,
      ← Nat.add_assoc,receiveFixed,runAgainst_bind,runAgainst,Option.bind_none,
      Option.map_none,Option.getD_none]

end Constructions.FlockTyped.Deployed
