module
public import Proofs.Constructions.FlockTyped.LastReply
public import Proofs.Constructions.FlockTyped.ReadOn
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

/-- The raw prover stream includes any incomplete final reply. The
verifier's own challenges and the senders are omitted. -/
def proverBits {A : Type} (limit : Nat) (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) :=
  incoming verifier prover (projectedVerifier C s least limit c) p

def readProverBits (limit : Nat) (c : SessionCoins F128 shape) (xs : Message) :=
  (fromInputs prover (projectedSession shape limit c) xs).join

theorem readProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    readProverBits C s least limit c (proverBits C s least limit p c) =
      projectedReplies C s least limit p c := by
  unfold readProverBits proverBits incoming projectedVerifier
  rw [connect_return_log]
  exact LastInput.result (a := verifier) (by decide) (session_lastInput shape limit c fit) p

theorem checkProverBits_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    checkBits C s least (c,readProverBits C s least limit c (proverBits C s least limit p c)) =
      (runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst := by
  rw [readProverBits_eq _ _ _ _ _ _ fit,projectedVerifier_record]

/-- On every rerun, only the public challenges and prover bits are supplied
to the extractor. It needs neither the reply boundaries nor a completion flag.
The same four error terms hold. Extraction remains unbounded.
-/
theorem proverBits_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    let play := projectedReplies (A := A) C s least limit
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,proverBits C s least limit p c))
      (fun _ t => checkBits C s least (t.1,readProverBits C s least limit t.1 t.2) = true)
      UsesSeed (fun p => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns (fun c => (play p c).bind (phase).reply.all)) := by
  intro S points coins play
  let read := fun t : SessionCoins F128 S × Message =>
    (t.1,readProverBits C s least limit t.1 t.2)
  refine Network.readOn (fun c => c ∈ sessions points coins) read ?_ ?_
    (projected_knowledge_sound (A := A) C s least limit large small narrow ports reruns positive)
  · intro p c _ hc
    have fit : ∀ r ∈ coins, r.opening.Fit S := fit_repetitionProduct _ _ _
    exact congrArg (c,·) (readProverBits_eq C s least limit p c
      ⟨fit _ (sessions_rep hc 0),fit _ (sessions_rep hc 1)⟩)
  · intro p x bad bad' events
    exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
      (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1))) points coins reruns
      (fun c => (play p c).bind (phase).reply.all) _ x bad bad' (fun _ _ => rfl) events

end Constructions.FlockTyped.Deployed
