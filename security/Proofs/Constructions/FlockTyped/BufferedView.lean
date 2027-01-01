module
public import Proofs.Constructions.EndpointInput
public import Proofs.Constructions.FlockTyped.RecoverMessages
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

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape

open Endpoint Game
open scoped ENNReal
variable {A : Type}
local notation "Witness" => Opening D (Blind := Bits blindBits)

local notation "sizes" => Frame.replyBits 128 512 1536 shape

/-- The auditor receives exactly the public number of bits, then
delivers them to q. If q stops partway through the reply, the remaining
bits have already arrived. -/
def buffering (q : Endpoint Party Bool A) :=
  sendFrames (Phase.messageAuditor (phase).turns q) sizes

/-- All possible incoming histories, including malicious challenges.
Filling in missing challenges always gives an input of the right shape. -/
theorem reply_width (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : List Bool) (long : tapeBits 1536 shape ≤ t.length)
    (k : Nat) (xs : List Message) :
    (honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a t k xs).map List.length =
      (sizes)[k]? := by
  unfold honestReply
  rw [← List.getElem?_map,honest_sizes C s least lo hi a t long _ (completeCoins_fit ..)]

/-- Live circuit replies on all possible prefixes of the public request.
No honest challenge distribution is required. -/
theorem programReply_width (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : Message) (long : tapeBits 1536 shape ≤ t.length)
    (i : Nat) (xs : Message) (short : xs.length ≤ challengeBits shape) :
    (programReply C s least a t i xs).map List.length = (sizes)[i]? := by
  rw [programReply_eq C s least a t long i xs short,← List.getElem?_map,
    honest_sizes C s least lo hi a t long _ (completeCoins_fit ..)]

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
  rw [sessionRequest,Network.request,answerTo]
  simp only [Frame.replyBits,Frame.sessionFrames,List.getElem?_cons_zero,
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
    replayView (replayBits shape) q
      (t,incoming verifier prover (q t) (compiledProver C s least a salt)) =
      (t,interruptedView C s least a salt (q t)) := by
  unfold replayView incoming
  dsimp only
  rw [connect_swap_log verifier prover,replayBits_eq C s least lo hi]
  refine Prod.ext rfl ?_
  funext ss guard
  exact replayPair_eq (a := prover) (b := verifier)
    (Phase.peers_idle (compiledProver C s least a salt) (q t)) ss guard

/-- Recover the whole-message transcript from a different bit auditor.
The original auditor may have declined to read a suffix. -/
theorem buffered_view (lo : 22 ≤ (shape).m) (hi : (shape).m ≤ 35)
    (a : Witness) (t : List Bool) (q : Endpoint Party Bool A) :
    Phase.rebuild (Phase.messageAuditor (phase).turns q) sizes
      (sentValues prover (connect prover verifier (compiledProver C s least a t) (buffering C s least q)).1) =
        messageView C s least a t q := by
  unfold messageView buffering
  split
  · rename_i long
    rw [compiledProver_eq C s least a t long]
    unfold honestBits Phase.peer
    exact Phase.rebuild_auditor _ q _ 0 [[]] sizes
      (fun i ys => by rw [Nat.zero_add]; exact reply_width C s least lo hi a t long i ys)
  · rename_i short
    rw [compiledProver,ite_eq_right short]
    have empty (x : Endpoint Party Bool (Option Unit)) :
        (connect prover verifier (.done (none : Option Unit)) x).1 = [] := by cases x <;> rfl
    rw [empty]
    simp only [sessionPhase,twicePhase,Phase.turns,Phase.onto,Phase.messageAuditor,Frame.replyBits,Frame.sessionFrames,
      Phase.rebuild,sentValues,List.filterMap_nil,List.length_nil,Frame.capBits,
      Frame.blockBits,Nat.le_zero,Nat.add_eq_zero_iff,Nat.one_ne_zero,and_false,ite_false]

end Constructions.FlockTyped.Deployed
