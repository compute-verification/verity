module

public import Proofs.Constructions.FlockTyped.BitCompleteness
public import Proofs.Constructions.FlockTyped.BitSound
public import Proofs.Constructions.FlockTyped.HonestLaw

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
local notation "honest" => session (D := D) (commit := commit) (constraints := setup) (encode := (encode C · least))
  (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := omega) (node := sizedNode) (leaf := sizedLeaf) (saltBits := 1536) (low := low) s

/-- Only the public statement, opening and prover tape are needed to
start. The widths of incoming challenges are known before their values. -/
def honestBits (a : Opening D (Blind := Bits blindBits)) (tape : List Bool) :=
  let reply := honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
  Endpoint.sendFrames ((phase).peer reply) (drawWidths (phase).turns)

/-- The budget must cover each individual honest reply, including the
two variable-length openings. It need not cover their concatenation. -/
theorem exchangeBits_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    (phase).exchangeBits limit (honestBits C s least a tape) c =
      some (honest a tape c) := by
  let reply := honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
  have b := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    False nofun shape
  have f := (sessionPhase_fits numberCodec 128 digestCodec 512 shape c).mpr fit
  obtain ⟨run,parts⟩ := honest_messages numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c deployed_codecs fit
  have shaped := session_shaped numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c fit
  have backs := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) shape
  exact (phase).exchangeBits_peer limit reply c (honest a tape c)
    (.inr (session_last shape 128)) (sessionPhase_stable ..) b backs f shaped run parts fits

private theorem check_some {α : Type} (f : α → Bool) {v : Bool} {m : Option α} {x : α}
    (check : v = m.any f) (ok : m = some x) : v = f x := by
  rw [check,ok,Option.any_some]

theorem verifyBits_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    verifyBits C s least limit (honestBits C s least a tape) c =
      flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s
        (honest a tape c) c := by
  exact check_some (fun r => flock D commit setup lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low s r c) (verifyBits_eq C s least limit (honestBits C s least a tape) c fit)
    (exchangeBits_honest C s least limit a tape c fit fits)

/-- No additional completeness error when each supported honest frame fits. -/
theorem bit_complete_iff (limit : Nat) (draws : List (List Bool × SessionCoins F128 shape))
    (fit : ∀ d ∈ draws, d.2.Fit)
    (fits : ∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ d ∈ draws, ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape
        (honest a d.1 d.2), m.length ≤ limit) (ε : Nat) :
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a tape => honestBits C s least a tape) id
      (fun p c _ => verifyBits C s least limit p c)
      (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ ε) ↔
    Completeness D RowOp.eval commit setup (encode C · least) lagrange skip pinned packing omega
      sizedNode sizedLeaf 1536 low s draws ε := by
  unfold Completeness Complete
  refine forall_congr' fun x => forall_congr' fun a => imp_congr_right fun h => ?_
  apply iff_of_eq
  apply congrArg (fun n : Nat => n ≤ ε)
  refine hits_congr draws fun d mem => not_congr ?_
  dsimp only [id]
  rw [verifyBits_honest C s least limit a d.1 d.2 (fit d mem) (fits a h d mem)]

end Constructions.FlockTyped.Deployed
