module

public import Proofs.Constructions.FlockTyped.DeployedErrors
public import Proofs.Constructions.FlockTyped.UnboundRun

/-! Flock's knowledge soundness in shares at the deployed parameters, for any prover, at circuit statements
(`knowledge_sound_deployed`): `conversation_knowledge_sound_bounded` at the deployed draws, its counts the deployed
soundness's (`conversation_sound_exhaustive_deployed`), their bound small (`errors_small`). -/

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

/-- **Flock's knowledge soundness in shares at the deployed parameters, for any prover**, at circuit statements: on
    the deployed draws, with seeds every `reruns` sessions' coins, the accepted draws on which the extractor finds no
    opening number at most the sum of four terms. The count bound's share: 2^-200 of the draws. Broken: `reruns` times
    the colliding pairs of sessions at level 0. Lost: a share 2^d₀/(e·reruns) of the draws, so the reruns must exceed
    level 0's domain 2^d₀ for it to be small. Unbound: the seeds' number times `unboundBound`, the roots of the pairs
    of sessions on one prefix colliding above level 0 under one cap. The extractor's running time is not bounded: it
    searches every table. Hypotheses by kind. Of the parameters: `large`, `small` (`least`). Of the statement:
    `narrow`, `ports` (at most 2^10 ports). Of the draws: `some`, at least one rerun. -/
theorem knowledge_sound_deployed (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (some : 0 < reruns) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := response coin numberBits digest digestBits D commit (circuitOf C · least) s
    let draws := seededDraws points coins (seqs (sessions points coins) reruns)
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned)
        (packing := packing) (ω := omega) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D)
        (commit := commit) (constraints := (circuitOf C · least)) s m t.1) (fun _ => True)
      (fun σ _ event => (hits draws event : ℝ) ≤
        (2 : ℝ) ^ (-200 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
        reruns * (sessions points coins).length ^ (reruns - 1) *
          (hits (Transfer.pairs (sessions points coins) (sessions points coins))
            (fun w => (collide lagrange skip pinned packing omega node leaf saltBits low S false (w.1, respond σ w.1)
              (w.2, respond σ w.2)).isSome) : ℝ) +
        (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) * draws.length +
        (seqs (sessions points coins) reruns).length *
          unboundBound lagrange skip pinned packing omega node leaf saltBits low S (respond σ)
            (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1))) (sessions points coins)) := by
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
    lagrange skip pinned packing omega node leaf saltBits low s _ _ reruns _ (fun _ => True) _
    (fit_repetitionProduct _ _ _) some (by omega)
    (conversation_sound_exhaustive_deployed C coin numberBits digest digestBits node leaf saltBits s least large small
      narrow _) numbers

end Constructions.FlockTyped.Deployed
