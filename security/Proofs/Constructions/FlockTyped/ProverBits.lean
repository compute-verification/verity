module
public import Proofs.Constructions.FlockTyped.LastReply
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

/-- The raw prover stream includes any incomplete final reply. The
verifier's own challenges and the senders are omitted. -/
def proverBits {A : Type} (limit : Nat) (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) :=
  incoming verifier prover (projectedVerifier C s least limit c) p

def readProverBits (limit : Nat) (c : SessionCoins F128 shape) (xs : Message) :=
  (fromInputs prover (projectedSession shape limit c) xs).join

theorem readProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    readProverBits C s least limit c (proverBits C s least limit p c) =
      projectedReplies C s least limit p c := by
  exact LastInput.read verifier_ne_prover (session_lastInput shape limit c)
    (fun ms => checkBits C s least (c,ms)) p

theorem checkProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    checkBits C s least (c,readProverBits C s least limit c (proverBits C s least limit p c)) =
      (runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst := by
  rw [readProverBits_eq _ _ _ _ _ _,projectedVerifier_record]

/-- On every rerun, only the public challenges and prover bits are supplied
to the extractor. It needs neither the reply boundaries nor a completion flag.
The same four error terms hold. Extraction remains unbounded.
-/
theorem proverBits_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,proverBits C s least limit p c))
      (fun _ t => checkBits C s least (t.1,readProverBits C s least limit t.1 t.2) = true)
      QueriesSeed (projectedBound (A := A) C s least limit reruns) := by
  let read := fun t : SessionCoins F128 shape × Message =>
    (t.1,readProverBits C s least limit t.1 t.2)
  refine KnowledgeSound.execution id read ?_ ?_ (fun _ uses => uses.comap read)
    (projected_knowledge_sound (A := A) C s least limit large small narrow ports reruns positive)
  · exact fun p c _ => congrArg (c,·) (readProverBits_eq C s least limit p c)
  · intro p c _
    dsimp only [id]
    rw [readProverBits_eq]

end Constructions.FlockTyped.Deployed
