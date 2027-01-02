module

public import Proofs.Constructions.FlockTyped.DeployedDecoder
public import Proofs.Constructions.FlockTyped.DeployedErrors
public import Proofs.Constructions.FlockTyped.UnboundRun

/-! Flock's knowledge soundness in shares at the deployed parameters, for any prover, at circuit statements
(`knowledge_sound_deployed`): `conversation_knowledge_sound_bounded` at the deployed draws, its counts the deployed
soundness's (`conversation_knowledge_sound_deployed`), their bound small (`errors_small`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs)
open _root_.Flock (F128)

local notation "circuitOf" => Constructions.FlockTyped.constraints

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat) {Digest : Type} [DecidableEq Digest]
  (digest : Codec Digest) (digestBits : Nat) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- List-decode the rows authenticated by the reruns and return an opening. -/
noncomputable def recoverOpening (s : DecidedStatement D commit) (least : Nat) :=
  recover (filled node leaf saltBits low (circuitOf C s least))
    (decodeTables (circuitOf C s least)) (decode C s least)

/-- Recover the candidates by list decoding. The extractor reruns the prover
on its seed. Only the arithmetic in `decodeRows` has a polynomial cost bound here. -/
theorem conversation_knowledge_sound_deployed (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (seeds : List (List (SessionCoins F128 (circuitOf C s least)))) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
      lagrange skip pinned packing omega node leaf saltBits low s
      (draws (draws coinList (24 + (circuitOf C s least).blocksLog)) 2)
      (runCoins D commit (circuitOf C · least) s coinList) seeds (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least) (errors (circuitOf C s least))
      (listAt (circuitOf C s least) 0) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  exact conversation_knowledge_sound_front coin numberBits digest digestBits D RowOp.eval commit
    (circuitOf C · least) (decode C · least) lagrange skip pinned packing omega node leaf saltBits low s
    (fun a => decodeTables (circuitOf C a least)) (radAt (circuitOf C s least) 0) _ _ coinList
    (openingProduct coinList _ (zeroOpeningCoins (circuitOf C s least).m)) seeds (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least) _
    (decode_correct C least) (by omega) fixed pinned_independent skipPoints skipW skipO skipV
    skipPolynomials packing_facts (decodeTables_complete _ h1 h2) (decodeTables_length _ h1 h2)
    (fun _ _ => rfl) coinList_nodup (fit_openingProduct coinList _) (by simp [errors])
    (link_sound coinList coinList_nodup _)
    (fun σ => opening_sound_deployed C coin numberBits digest digestBits node leaf saltBits σ s least
      large small narrow)

/-- **Flock's knowledge soundness in shares at the deployed parameters, for any prover**, at circuit statements: on
    the deployed draws, with seeds every `reruns` sessions' coins, the accepted draws on which the extractor finds no
    opening number at most the sum of four terms. The count bound's share: 2^-200 of the draws. Broken: `reruns` times
    the colliding pairs of sessions at level 0. Lost: a share 2^d₀/(e·reruns) of the draws, so the reruns must exceed
    level 0's domain 2^d₀ for it to be small. Unbound: the seeds' number times `unboundBound`, the roots of the pairs
    of sessions on one prefix colliding above level 0 under one cap. The full cost of recovery and checking remains unbounded. Hypotheses by kind. Of the parameters: `large`, `small` (`least`). Of the statement:
    `narrow`, `ports` (at most 2^10 ports). Of the draws: `some`, at least one rerun. -/
theorem knowledge_sound_deployed (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (some : 0 < reruns) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := response coin numberBits digest digestBits D commit (circuitOf C · least) s
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned)
        (packing := packing) (ω := omega) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D)
        (commit := commit) (constraints := (circuitOf C · least)) s m t.1) (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least)
      (fun σ => withinBound node leaf saltBits low S
        (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
        points coins reruns (respond σ)) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  have numbers : Numbers (errors (circuitOf C s least))
      (draws (draws coinList (24 + (circuitOf C s least).blocksLog)) 2).length
      (runCoins D commit (circuitOf C · least) s coinList).length
      (seqs (sessions (draws (draws coinList (24 + (circuitOf C s least).blocksLog)) 2)
        (runCoins D commit (circuitOf C · least) s coinList)) reruns).length
      (listAt (circuitOf C s least) 0) := by
    rw [length_linkPoints, length_runCoins]
    exact errors_small _ h1 h2
      (by simp only [Constructions.FlockTyped.constraints, List.length_map, List.length_finRange]; exact ports) _
  exact conversation_knowledge_sound_bounded coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
    lagrange skip pinned packing omega node leaf saltBits low s _ _ reruns _ (UsesDecoder fun _ => recoverOpening C node leaf saltBits s least) _
    (fit_repetitionProduct _ _ _) some (by omega)
    (conversation_knowledge_sound_deployed C coin numberBits digest digestBits node leaf saltBits s least large small
      narrow _) numbers

end Constructions.FlockTyped.Deployed
