module

public import constructions.FlockTyped.Example.Toy
public import Proofs.Constructions.FlockTyped.DeployedKnowledgeSound
public import Proofs.Constructions.FlockTyped.StatementOut
public import Proofs.Constructions.FlockTyped.VerifyEqual

/-! **Knowledge soundness of the deployed bytes verifier at circuit statements** (`bytes_knowledge_sound`):
`knowledge_sound_deployed` at the deployed hashes, a run accepted where `Flock.verify` accepts files that hold its coins
and its response. The deployed statement is `stmtOut` of the circuit statement's constraints, which no circuit file sets
up, and the provers are `conversation`'s: that every prover on the deployed wire is one of them is not proved. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs)
open _root_.Flock (F128 Setup)

local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- **The deployed bytes verifier accepts the run t**: a record text and proof files that decode to t's coins and t's
    response, and that `Flock.verify` accepts at `stmtOut S`. A run whose response does not read has no such files. A
    session of the deployed wire whose verifier drew t's coins would leave them; that the honest one's exist is not
    proved. -/
def BytesAccept (S : Constraints) (t : RunTranscript (E := F128) (Digest := ByteArray) S) : Prop :=
  ∃ text proofs d, decode (stmtOut S) text proofs = some d ∧
    sessionCoins S d.sess.points d.s₀.rounds d.s₁.rounds = t.1 ∧ t.2 = some (sessionResponse S d.p₀ d.p₁) ∧
    _root_.Flock.verify (stmtOut S).spec #[Setup.ofCircuit (stmtOut S)] text proofs = .ok ()

/-- What `Flock.verify` accepts at `stmtOut S`, the typed session's check accepts, on what the files decode to. -/
theorem typedAccepts_of_verify {S : Constraints} {text : String} {proofs : Array ByteArray} {d : Decoded}
    (decodes : decode (stmtOut S) text proofs = some d)
    (accepts : _root_.Flock.verify (stmtOut S).spec #[Setup.ofCircuit (stmtOut S)] text proofs = .ok ()) :
    typedAccepts S d = true := by
  have bytes := (verifyBytes_iff (stmtOut S) (stmtOut_wf S).1 (stmtOut_wf S).2
    (fun r hr => by simp [stmtOut_ranges] at hr) rfl rfl text proofs).mpr accepts
  unfold verifyBytes at bytes
  rw [decodes] at bytes
  have typed := (Bool.and_eq_true_iff.mp bytes).2
  rwa [constraintsOf_stmtOut] at typed

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}

/-- A run the bytes verifier accepts, `flock` accepts at the deployed hashes. -/
theorem flock_of_bytes (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (t : RunTranscript (E := F128) (Digest := ByteArray) (constraints s)) (accepts : BytesAccept (constraints s) t) :
    (t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega)
      (node := hmNode) (leaf := hmLeaf) (saltBits := 1536) (low := low) (D := D) (commit := commit)
      (constraints := constraints) s m t.1) = true := by
  obtain ⟨text, proofs, d, decodes, coins, reads, verified⟩ := accepts
  obtain ⟨equal, products, paths⟩ := of_decide_eq_true (typedAccepts_of_verify decodes verified)
  rw [reads, ← coins]
  simp only [Option.any_some, flock, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
  exact ⟨⟨paths, equal⟩, products⟩

theorem hits_of_imp {Run : Type} (runs : List Run) {P Q : Run → Prop} (imp : ∀ r, P r → Q r) :
    hits runs P ≤ hits runs Q := by
  classical exact List.countP_mono_left fun r _ hr => decide_eq_true (imp r (of_decide_eq_true hr))

/-- Knowledge soundness bounded by a count of draws holds of a verifier that accepts less. -/
theorem knowledgeSound_of_imp {Coins Seed Verifier Prover Transcript Statement Witness : Type}
    {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript} {accepts fewer : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    (draws : Prover → Statement → List (Coins × Seed)) (bound : Prover → Statement → ℝ)
    (imp : ∀ x t, fewer x t → accepts x t)
    (sound : KnowledgeSound relation verifier run accepts efficient fun P x event =>
      (hits (draws P x) event : ℝ) ≤ bound P x) :
    KnowledgeSound relation verifier run fewer efficient fun P x event =>
      (hits (draws P x) event : ℝ) ≤ bound P x := by
  obtain ⟨E, cheap, sound⟩ := sound
  exact ⟨E, cheap, fun P x => le_trans (Nat.cast_le.mpr (hits_of_imp _ fun _ => And.imp_left (imp x _))) (sound P x)⟩

/-- **The deployed bytes verifier's knowledge soundness in shares at circuit statements**: `knowledge_sound_deployed`,
    its relation and its four terms, with a run accepted where `Flock.verify` accepts files that hold its coins and its
    response (`BytesAccept`), at the deployed hashes. The deployed statement is one no circuit file sets up
    (`stmtOut`). The provers are any of `conversation`; that a prover of the deployed wire is one is not proved. Any
    codec serves, as a run that does not read is not accepted. The extractor's running time is not bounded. Hypotheses
    by kind, all `knowledge_sound_deployed`'s. Of the parameters: `large`, `small` (`least`). Of the statement:
    `narrow`, `ports`. Of the draws: `some`. -/
theorem bytes_knowledge_sound (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat)
    (digest : Codec ByteArray) (digestBits : Nat) (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (some : 0 < reruns) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := response coin numberBits digest digestBits D commit (circuitOf C · least) s
    let draws := seededDraws points coins (seqs (sessions points coins) reruns)
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := ByteArray) S))
      (fun _ t => BytesAccept S t) (fun _ => True)
      (fun σ _ event => (hits draws event : ℝ) ≤
        (2 : ℝ) ^ (-200 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
        reruns * (sessions points coins).length ^ (reruns - 1) *
          (hits (Transfer.pairs (sessions points coins) (sessions points coins))
            (fun w => (collide lagrange skip pinned packing omega hmNode hmLeaf 1536 low S false (w.1, respond σ w.1)
              (w.2, respond σ w.2)).isSome) : ℝ) +
        (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) * draws.length +
        (seqs (sessions points coins) reruns).length *
          unboundBound lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (respond σ)
            (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1))) (sessions points coins)) := by
  exact knowledgeSound_of_imp _ _ (fun _ t => flock_of_bytes (circuitOf C · least) s t)
    (knowledge_sound_deployed C coin numberBits digest digestBits hmNode hmLeaf 1536 s least large small narrow ports
      reruns some)

/-- The theorem's hypotheses hold of a statement: the seven-gate one, at 2^22 bits and one rerun. -/
example : 22 ≤ 22 ∧ 22 ≤ 35 ∧ blockLog Example.toy Example.statement ≤ 35 ∧
    Example.statement.ports.length ≤ 2 ^ 10 ∧ 0 < 1 := by
  decide +kernel

end Constructions.FlockTyped.Deployed
