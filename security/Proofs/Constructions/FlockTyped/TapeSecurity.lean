module
public import security.Proofs.Counting
public import Proofs.Constructions.ChallengeBits
public import Proofs.Constructions.FlockTyped.TapePrefix
public import Proofs.Constructions.FlockTyped.ProverBits
public import Proofs.Constructions.FlockTyped.DirectRun
public import Proofs.Constructions.FlockTyped.SeedDistribution

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint Game
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "points" => draws (draws coinList (24 + Constraints.blocksLog shape)) 2
local notation "coins" => runCoins D commit setup s coinList
local notation "challenges" => sessions points coins
local notation "budget" => Frame.budget 128 512 1536 shape

/-- Private verifier record. The first component is its entire random
tape, including any unused suffix. Only the projected verifier sends
challenges to the peer. The second component contains delivered bits. -/
def recordTape {A : Type} (p : Endpoint Party Bool A) (bs : Message) (_ : Unit) : Message × Message :=
  (bs, incoming verifier prover (tapeVerifier C s least budget bs) p)

theorem recordTape_eq {A : Type} (p : Endpoint Party Bool A) (bs : Message) (x : Unit)
    (len : bs.length = challengeBits shape) :
    recordTape C s least p bs x = (bs,proverBits C s least budget p (completeCoins numberCodec 128 shape bs)) := by
  rw [recordTape,tapeVerifier_eq C s least budget bs len]
  rfl

/-- Even on malformed buffers, the live receiver and the fixed cuts
agree on passing replies. Only the live receiver enforces the frame limit. -/
theorem verifyTape_iff (limit : Nat) (c : SessionCoins F128 shape) (fit : c.Fit) (xs : Message) :
    checkBits C s least (c,readProverBits C s least limit c xs) = true ↔
      verifyTape C s least (challengeTape shape c,xs) = true ∧ budget ≤ limit := by
  simp only [verifyTape,challengeTape_length shape c fit,decide_true,Bool.true_and]
  rw [← checkBits_wire C s least c fit]
  refine List.any_splitExact xs (Frame.replyBits 128 512 1536 shape)
    (readProverBits C s least limit c xs) (fun ms => checkBits C s least (c,some ms)) _ ?_
  intro ms pass
  obtain ⟨sizes,frames⟩ := checkBits_frames C s least c fit ms pass
  refine ⟨sizes,?_⟩
  rw [readProverBits,Option.join_eq_some_iff,← session_endpoint shape limit c fit,
    Frame.budget_iff 128 512 1536 shape ms sizes]
  exact Phase.fromInputs_frames (sessionPhase_stable ..) ((sessionPhase_fits ..).mpr fit) frames limit xs

/-- Replay agrees with the online endpoint for every tape and peer.
A malformed tape rejects before the first transfer. -/
theorem verifyTape_run {A : Type} (p : Endpoint Party Bool A) (bs : Message) :
    verifyTape C s least (recordTape C s least p bs ()) =
      (runAgainst verifier prover (tapeVerifier C s least budget bs) p).any Prod.fst := by
  by_cases len : bs.length = challengeBits shape
  · obtain ⟨hc,eq,_⟩ := challengeTape_complete shape bs len
    rw [recordTape_eq C s least p bs () len,tapeVerifier_eq C s least budget bs len,
      ← checkProverBits_eq C s least budget p]
    apply Bool.eq_iff_iff.mpr
    rw [verifyTape_iff _ _ _ _ _ (session_fit shape _ hc),eq,and_iff_left le_rfl]
  · simp [verifyTape,recordTape,tapeVerifier,len,runAgainst]

/-- Pointwise agreement from raw verifier randomness all the way back
to the uncommitted IOP. This requires neither a valid witness nor a
distribution assumption. Each failed length check rules out acceptance. -/
theorem tapeVerifier_iff_direct (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (salts bs : Message) :
    (runAgainst verifier prover (tapeVerifier C s least limit bs)
      (compiledProver C s least a salts)).any Prod.fst = true ↔
      bs.length = challengeBits shape ∧ tapeBits 1536 shape ≤ salts.length ∧
      budget ≤ limit ∧
      let c := completeCoins numberCodec 128 shape bs
      IOP.accepts lagrange skip pinned packing omega low shape
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true := by
  by_cases len : bs.length = challengeBits shape
  · rw [tapeVerifier_eq C s least limit bs len,and_iff_right len]
    exact projected_iff_direct C s least limit a salts _
      (session_fit shape _ (challengeTape_complete shape bs len).1)
  · simp [tapeVerifier,len,runAgainst]

theorem tape_complete (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35)
    (tape : List Bool) (long : tapeBits 1536 shape ≤ tape.length) :
    let tapes := seqs [false,true] (challengeBits shape)
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a (_ : Unit) => compiledProver C s least a tape) id
      (recordTape C s least) (fun _ t => verifyTape C s least t = true)
      (fun _ _ event => hits tapes (fun b => event ((),b)) ≤ tapes.length / 2 ^ 122) := by
  intro tapes x a rel
  let missed := fun c : SessionCoins F128 shape =>
    ¬ IOP.accepts lagrange skip pinned packing omega low shape
      (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c) c = true
  have perm := decoded_tapes shape
  have len : tapes.length = (everySession everyNumber shape).length := by
    simpa using perm.length_eq
  have bound : hits (everySession everyNumber shape) missed ≤ (everySession everyNumber shape).length / 2^122 :=
    iop_complete C s least large small space x a rel
  rw [len]
  refine le_trans (le_of_eq ?_) bound
  have same : hits (everySession everyNumber shape) missed =
      hits tapes (fun b => missed (completeCoins numberCodec 128 shape b)) := by
    rw [← hits_map (completeCoins numberCodec 128 shape) tapes missed]
    exact perm.symm.countP_eq _
  rw [same]
  apply hits_congr
  intro bs mem
  have width := ((mem_seqs _).mp mem).1
  dsimp only [id,missed]
  rw [verifyTape_run,tapeVerifier_iff_direct,and_iff_right width,and_iff_right long,and_iff_right le_rfl]

/-- The four terms of withinBound evaluated on the verifier tape
and the extractor's list of rerun tapes. See verifier_tapes for their law. -/
def tapeBound {A : Type} (reruns : Nat) (p : Endpoint Party Bool A)
    (bad : Message × List Message → Prop) : Prop :=
  projectedBound C s least budget reruns p ()
      (fun r => bad (Prod.map (challengeTape shape) (List.map (challengeTape shape)) r))

theorem tapeBound.mono {A : Type} (reruns : Nat) (p : Endpoint Party Bool A)
    (e f : Message × List Message → Prop) (sub : ∀ r, f r → e r)
    (h : tapeBound C s least reruns p e) : tapeBound C s least reruns p f := by
  unfold tapeBound projectedBound withinBound at h ⊢
  refine le_trans (Nat.cast_le.mpr (hits.mono _ ?_)) h
  exact fun r => sub _

/-- For every interactive peer, extraction on fresh uniform verifier
tapes has the same four error terms. See verifier_tapes for the exact
finite product used by this bound. The extractor issues exactly those
reruns in order. Its local computation remains unbounded. -/
theorem tape_knowledge_sound {A : Type}
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordTape (A := A) C s least)
      (fun _ t => verifyTape C s least t = true)
      QueriesSeed (fun p _ => tapeBound C s least reruns p) := by
  let S := shape
  have fit (c : SessionCoins F128 S) (hc : c ∈ challenges) : c.Fit :=
    session_fit S c ((verifier_challenges C s least).mem_iff.mp hc)
  refine KnowledgeSound.encodeChallenges (fun c => c ∈ challenges) (challengeTape S)
    (completeCoins numberCodec 128 S) (Prod.map (completeCoins numberCodec 128 S) id)
    (fun c hc => completeCoins_tape S c (fit c hc)) ?_ ?_ ?_
    (proverBits_knowledge_sound (A := A) C s least budget large small narrow ports reruns positive)
  · intro p c x hc
    rw [recordTape_eq C s least _ _ _ (challengeTape_length S c (fit c hc))]
    dsimp only [Prod.map,id_eq]
    rw [completeCoins_tape S c (fit c hc)]
  · intro p c x hc
    have len := challengeTape_length S c (fit c hc)
    rw [recordTape_eq C s least _ _ _ len,completeCoins_tape S c (fit c hc)]
    exact ((verifyTape_iff C s least budget c (fit c hc) _).trans (and_iff_left le_rfl)).symm
  · intro p x bad bad' events
    exact projectedBound.onSupport C s least budget reruns p x bad bad' events

section
variable {Public : Type} (statement : Public → DecidedStatement D commit)

/-- Public inputs select statements. The verifier's record retains its
private challenge tape. Only delivered bits cross the interface. -/
def recordArgument {A : Type} (p : Endpoint Party Bool A) (bs : Message) (x : Public) :=
  recordTape C (statement x) least p bs ()

/-- Each public input has its own challenge length. The bound holds for
every choice of sufficiently long prover randomness, fixed before the draws. -/
theorem argument_complete {T : Type}
    (large : 22 ≤ least) (small : least ≤ 35)
    (space : ∀ x, (maskSlot C (statement x)).start + 2 ^ maskLog ≤ 2 ^ 35)
    (salt : Public → T → Message)
    (long : ∀ x t, tapeBits 1536 (constraints C (statement x) least) ≤ (salt x t).length) :
    Complete
      (fun x a => Relation D RowOp.eval commit (statement x).toCircuitStatement a)
      (fun x a t => compiledProver C (statement x) least a (salt x t)) id
      (recordArgument C least statement) (fun x t => verifyTape C (statement x) least t = true)
      (fun x _ event => ∀ t,
        let tapes := seqs [false,true] (challengeBits (constraints C (statement x) least))
        hits tapes (fun b => event (t,b)) ≤ tapes.length / 2 ^ 122) := by
  intro x a rel t
  exact tape_complete C (statement x) least large small (space x) (salt x t) (long x t) () a rel

/-- One extractor takes the public input and a list of independent
challenge tapes. It queries precisely that list, including duplicates.
The answer calculation is unrestricted and may depend on the statement. -/
theorem argument_knowledge_sound {A : Type}
    (large : 22 ≤ least) (small : least ≤ 35)
    (narrow : ∀ x, blockLog C (statement x) ≤ 35)
    (ports : ∀ x, (statement x).ports.length ≤ 2 ^ 10)
    (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound
      (fun x a => Relation D RowOp.eval commit (statement x).toCircuitStatement a) id
      (recordArgument (A := A) C least statement) (fun x t => verifyTape C (statement x) least t = true)
      QueriesSeed (fun p x => tapeBound C (statement x) least reruns p) := by
  apply (KnowledgeSound.queriesSeed_family _ _ _ _ _).mpr
  intro x
  exact tape_knowledge_sound C (statement x) least large small (narrow x) (ports x) reruns positive

end

/-- The next block is uniform even given the entire verifier endpoint
up to this point. This includes counterfactual replies. Any event and
prediction computed by interacting with that prefix are allowed. -/
theorem tapeVerifier_fresh (limit n k : Nat) (space : n+k ≤ challengeBits shape)
    (event : Endpoint Party Bool Bool → Prop)
    (guess : Endpoint Party Bool Bool → Message) (width : ∀ p, (guess p).length = k) :
    let past := fun bs => limitSends false (tapeVerifier C s least limit bs) n
    let tapes := seqs [false,true] (challengeBits shape)
    2^k * hits tapes (fun bs => event (past bs) ∧ (bs.drop n).take k = guess (past bs)) =
      hits tapes (fun bs => event (past bs)) := by
  intro past tapes
  exact hits_predict n k _ space past (fun xs ys hx hy =>
    tapeVerifier_causal C s least limit xs ys hx hy n) event guess width

end Constructions.FlockTyped.Deployed
