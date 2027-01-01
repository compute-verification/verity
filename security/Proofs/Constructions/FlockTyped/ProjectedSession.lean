module

public import Proofs.Constructions.FlockTyped.BitHonest
public import Proofs.Constructions.FlockTyped.FrontEndpoint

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

/-- Projection determines the front and lane traffic. The framing
circuits still decide where each variable-length reply ends. -/
def projectedVerifier (limit : Nat) (c : SessionCoins F128 shape) : Endpoint Party Bool Bool :=
  projectedSession shape limit c >>= fun ms => .done (checkBits C s least (c,ms))

/-- Both repetitions can take their first three phases and every opening lane from
projection. Equality precedes connection, so the peer may be arbitrary,
and applies at every interruption as well as to the final decision. -/
theorem bitVerifier_projected (limit : Nat) (large : 128 * 128 ≤ limit)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    bitVerifier C s least limit c = projectedVerifier C s least limit c := by
  rw [bitVerifier,projectedVerifier,← session_endpoint shape limit large c fit]
  unfold readBits
  dsimp only
  rw [Phase.Checks.endpoint_eq,Phase.Checks.endpoint_eq,wireNumber_eq,wireDigest_eq]

def projectedReplies {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (Endpoint.runAgainst verifier prover (projectedSession shape limit c) p).bind Prod.fst

theorem projectedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      checkBits C s least (c,projectedReplies C s least limit p c) := by
  rw [projectedVerifier,Endpoint.runAgainst_bind,projectedReplies]
  cases Endpoint.runAgainst verifier prover (projectedSession shape limit c) p <;> rfl

/-- Acceptance in the extraction experiment is equivalent to reaching a
positive verifier return under some runtime schedule. Refusal can prevent
a return, but no choice of permissions can create a new positive return. -/
theorem projectedVerifier_schedule {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    checkBits C s least (c,projectedReplies C s least limit p c) = true ↔
      ∃ (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool),
        (Endpoint.executePrefix (Phase.peers p (projectedVerifier C s least limit c)) ss guard).2 verifier =
          .done true := by
  rw [← projectedVerifier_record]
  let net := Phase.peers p (projectedVerifier C s least limit c)
  have idle : ∀ l, l ≠ verifier → l ≠ prover → ∃ x, net l = .done x :=
    fun l hv hp => Phase.peers_idle _ _ l hp hv
  change (Endpoint.runAgainst verifier prover (net verifier) (net prover)).any Prod.fst = true ↔ _
  constructor
  · intro h
    cases e : Endpoint.runAgainst verifier prover (net verifier) (net prover) with
    | none => rw [e] at h; contradiction
    | some r =>
      obtain ⟨x,q⟩ := r
      rw [e] at h
      obtain ⟨ss,ha,_⟩ := (Endpoint.runAgainst_iff idle x q).mp e
      exact ⟨ss,fun _ => true,ha.trans (congrArg Endpoint.done (show x = true from h))⟩
  · rintro ⟨ss,guard,ok⟩
    rw [← Endpoint.runAgainst_prefix idle ss guard]
    change (Endpoint.executePrefix net ss guard).2 verifier = .done true at ok
    rw [ok]
    rfl

/-- The threshold is uniform in the witness. Only challenges in the
honest experiment need to have the prescribed dimensions. -/
theorem projected_complete (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    let draws := uniformDraws everyNumber 1536 shape
    ∃ threshold : Nat, ∀ limit ≥ threshold,
      Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
        (fun _ a tape => honestBits C s least a tape) id
        (fun p c _ => (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst)
        (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ draws.length / 2 ^ 122) := by
  intro draws
  obtain ⟨bound,ok⟩ := bit_statement_complete C s least large small space
  refine ⟨max (128 * 128) bound,fun limit h x a rel => ?_⟩
  obtain ⟨width,fit⟩ := max_le_iff.mp h
  apply le_trans _ (ok limit fit x a rel)
  apply le_of_eq
  apply hits_congr
  intro d mem
  have valid : d.2.Fit := ⟨(drawn_uniform 1536 _ d mem).1,(drawn_uniform 1536 _ d mem).2.1⟩
  dsimp only [verifyBits,id]
  rw [bitVerifier_projected C s least limit width d.2 valid]

/-- One extractor for all bit peers. Each rerun returns precisely the
challenges and the raw frames delivered to the projected check. The four
error terms are evaluated on these same runs. -/
theorem projected_knowledge_sound {A : Type} (limit : Nat) (width : 128 * 128 ≤ limit)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    let S := shape
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit setup s coinList
    let play := projectedReplies (A := A) C s least limit
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,play p c))
      (fun _ t => checkBits C s least t = true)
      UsesSeed (fun p => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
        (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
        points coins reruns (fun c => (play p c).bind (phase).reply.all)) := by
  intro S points coins play
  let ref := fun (p : Endpoint Party Bool A) (c : SessionCoins F128 S) =>
    Phase.bitReplies (sessionTurns S 128) ((phase).frames limit) p (sessionDraws numberCodec 128 c)
  let valid := fun c => c ∈ sessions points coins
  have fit : ∀ r ∈ coins, r.opening.Fit S := fit_repetitionProduct _ _ _
  have eq : ∀ p c, valid c → ref p c = play p c := by
    intro p c hc
    have good : c.Fit := ⟨fit _ (sessions_rep hc 0),fit _ (sessions_rep hc 1)⟩
    unfold play projectedReplies
    rw [← session_endpoint _ _ width c good,Phase.Checks.endpoint_eq]
    rfl
  have sound := verifyBits_knowledge_sound (A := A) C s least limit large small narrow ports reruns positive
  rw [recordBits_eq] at sound
  let before := fun (w : Fin 2) (l : Nat) (c : SessionCoins F128 S) =>
    coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1))
  refine Network.knowledgeSoundOn ref id play valid (fun seed => ∀ c ∈ seed, valid c)
    eq _ _ UsesSeed (fun run => withinBound lagrange skip pinned packing omega sizedNode sizedLeaf
      1536 low S before points coins reruns (fun c => (run c).bind (phase).reply.all))
    ?_ (fun _ h => h.onSupport _) sound
  intro f g x bad bad' same events
  exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    before points coins reruns _ _ x bad bad' (fun c hc => by rw [same c hc]) events

end Constructions.FlockTyped.Deployed
