module

public import constructions.FlockTyped.Example.Toy
public import Proofs.Constructions.FlockTyped.DeployedEndpoint
public import Proofs.Constructions.FlockTyped.StatementOut
public import Proofs.Constructions.FlockTyped.VerifyEqual

/-! **Knowledge soundness of the deployed bytes verifier at circuit statements** (`bytes_knowledge_sound`):
`knowledge_sound_deployed` at the deployed hashes, a run accepted where `Flock.verify` accepts files that hold its coins
and its response. The deployed statement is `stmtOut` of the circuit statement's constraints, which no circuit file sets
up. The prover can also be an arbitrary whole-message endpoint
(`endpoint_bytes_knowledge_sound`). The files must describe this very run. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128 Setup)

local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- The transcript read from a record and its two proof files. -/
def decodedRun (S : Constraints) (d : Decoded) : RunTranscript (E := F128) (Digest := ByteArray) S :=
  (sessionCoins S d.sess.points d.s₀.rounds d.s₁.rounds, some (sessionResponse S d.p₀ d.p₁))

/-- Some files describe this run and pass the deployed verifier. -/
def BytesAccept (S : Constraints) (t : RunTranscript (E := F128) (Digest := ByteArray) S) : Prop :=
  ∃ text proofs d, decode (stmtOut S) text proofs = some d ∧ decodedRun S d = t ∧
    _root_.Flock.verify (stmtOut S).spec #[Setup.ofCircuit (stmtOut S)] text proofs = .ok ()

/-- Which runs can be written with the required framing, independently of their verdict? -/
def Representable (S : Constraints) (t : RunTranscript (E := F128) (Digest := ByteArray) S) : Prop :=
  ∃ text proofs d, decode (stmtOut S) text proofs = some d ∧ decodedRun S d = t ∧
    fileChecks (stmtOut S) S proofs d = true

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}

/-- For any correctly decoded files, the two remaining obligations are independent of the decoder. -/
theorem verify_decoded_iff (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    {text : String} {proofs : Array ByteArray} {d : Decoded}
    (decodes : decode (stmtOut (constraints s)) text proofs = some d) :
    _root_.Flock.verify (stmtOut (constraints s)).spec #[Setup.ofCircuit (stmtOut (constraints s))] text proofs = .ok () ↔
    fileChecks (stmtOut (constraints s)) (constraints s) proofs d = true ∧
      ((decodedRun (constraints s) d).2.any fun m =>
        flock D commit constraints lagrange skip pinned packing omega hmNode hmLeaf 1536 low s m
          (decodedRun (constraints s) d).1) = true := by
  let S := constraints s
  rw [← verifyBytes_iff (stmtOut S) (stmtOut_wf S).1 (stmtOut_wf S).2
    (fun r hr => by simp [stmtOut_ranges] at hr) rfl rfl text proofs]
  unfold verifyBytes
  rw [decodes, constraintsOf_stmtOut]
  simp only [Bool.and_eq_true, typedAccepts, decide_eq_true_eq, decodedRun, Option.any_some,
    flock, List.all_eq_true]
  exact and_congr_right fun _ => ⟨fun ⟨es, ps, paths⟩ => ⟨⟨paths, es⟩, ps⟩,
    fun ⟨⟨paths, es⟩, ps⟩ => ⟨es, ps, paths⟩⟩

/-- To transfer completeness one must supply files for each successful typed run.
Soundness uses only the forward implication and needs no encoder. -/
theorem bytesAccept_iff (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (t : RunTranscript (E := F128) (Digest := ByteArray) (constraints s)) :
    BytesAccept (constraints s) t ↔ Representable (constraints s) t ∧
      (t.2.any fun m => flock D commit constraints lagrange skip pinned packing omega hmNode hmLeaf 1536 low s m t.1) = true := by
  constructor
  · rintro ⟨text, proofs, d, dec, rfl, ok⟩
    obtain ⟨files, typed⟩ := (verify_decoded_iff constraints s dec).mp ok
    exact ⟨⟨text, proofs, d, dec, rfl, files⟩, typed⟩
  · rintro ⟨⟨text, proofs, d, dec, rfl, files⟩, typed⟩
    exact ⟨text, proofs, d, dec, rfl, (verify_decoded_iff constraints s dec).mpr ⟨files, typed⟩⟩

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
  exact ⟨E, cheap, fun P x => le_trans (Nat.cast_le.mpr (hits.mono _ fun _ => And.imp_left (imp x _))) (sound P x)⟩

/-- **The deployed bytes verifier's knowledge soundness in shares at circuit statements**: `knowledge_sound_deployed`,
    its relation and its four terms, with a run accepted where `Flock.verify` accepts files that hold its coins and its
    response (`BytesAccept`), at the deployed hashes. The deployed statement is one no circuit file sets up
    (`stmtOut`). The provers are any of `conversation`; that a prover of the deployed wire is one is not proved. Any
    codec serves, as a run that does not read is not accepted. The extractor's running time is not bounded. Hypotheses
    by kind, all `knowledge_sound_deployed`'s. Of the parameters: `large`, `small` (`least`). Of the statement:
    `narrow`, `ports`. Of the draws: `positive`. -/
theorem bytes_knowledge_sound (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat)
    (digest : Codec ByteArray) (digestBits : Nat) (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (positive : 0 < reruns) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := response coin numberBits digest digestBits D commit (circuitOf C · least) s
    KnowledgeSound (Statement := Unit) (Prover := Strategy)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := ByteArray) S))
      (fun _ t => BytesAccept S t) (UsesDecoder fun _ => recoverOpening C hmNode hmLeaf 1536 s least)
      (fun σ => withinBound hmNode hmLeaf 1536 low S
        (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
        points coins reruns (respond σ)) := by
  exact knowledgeSound_of_imp _ _ (fun _ t ok => ((bytesAccept_iff (circuitOf C · least) s t).mp ok).2)
    (knowledge_sound_deployed C coin numberBits digest digestBits hmNode hmLeaf 1536 s least large small narrow ports
      reruns positive)

/-- Any whole-message endpoint fixed before the challenges. The files
must decode to exactly the challenges and response of that exchange.
No encoder, timing model or extractor time bound is assumed here. -/
theorem endpoint_bytes_knowledge_sound {A : Type} (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat)
    (digest : Codec ByteArray) (digestBits : Nat) (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat)
    (positive : 0 < reruns) (long : ∀ x, (coin.encode x).length = numberBits)
    (back : ∀ x, coin.decode (coin.encode x) = some x) :
    let S := circuitOf C s least
    let points := draws (draws coinList (24 + S.blocksLog)) 2
    let coins := runCoins D commit (circuitOf C · least) s coinList
    let respond := fun p : Endpoint Party Message A => (sessionPhase coin numberBits digest digestBits S).exchange p
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := F128) (Digest := ByteArray) S))
      (fun _ t => BytesAccept S t) (UsesDecoder fun _ => recoverOpening C hmNode hmLeaf 1536 s least)
      (fun σ => withinBound hmNode hmLeaf 1536 low S
        (fun w l c => coinsBefore coin numberBits c (closeMove S numberBits w (l - 1)))
        points coins reruns (respond σ)) := by
  exact knowledgeSound_of_imp _ _ (fun _ t ok => ((bytesAccept_iff (circuitOf C · least) s t).mp ok).2)
    ((Plain.knowledgeSound_iff (circuitOf C · least) lagrange skip pinned packing omega hmNode hmLeaf
      1536 low s _ _ _ _ _).mp
      (endpoint_knowledge_sound (A := A) C coin numberBits digest digestBits hmNode hmLeaf 1536 s least
        large small narrow ports reruns positive long back))

/-- The theorem's hypotheses hold of a statement: the seven-gate one, at 2^22 bits and one rerun. -/
example : 22 ≤ 22 ∧ 22 ≤ 35 ∧ blockLog Example.toy Example.statement ≤ 35 ∧
    Example.statement.ports.length ≤ 2 ^ 10 ∧ 0 < 1 := by
  decide +kernel

end Constructions.FlockTyped.Deployed
