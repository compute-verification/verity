module
public import security.Proofs.Counting
public import Proofs.Constructions.FlockTyped.Queries
public import Proofs.Constructions.ChallengeBits
public import Proofs.Constructions.FlockTyped.TapePrefix
public import Proofs.Constructions.FlockTyped.EncodedSeed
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
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape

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

theorem verifyTape_iff (bs xs : Message) :
    verifyTape C s least (bs,xs) = true ↔ bs.length = challengeBits shape ∧
      verifyStream C s least (completeCoins numberCodec 128 shape bs) xs = true := by
  by_cases h : bs.length = challengeBits shape
  · simp [verifyTape,h,(challengeTape_complete shape bs h).2.2]
  · simp [verifyTape,h]

/-- Replay agrees with the online endpoint for every tape and peer.
A malformed tape rejects before the first transfer. -/
theorem verifyTape_run {A : Type} (p : Endpoint Party Bool A) (bs : Message) :
    verifyTape C s least (recordTape C s least p bs ()) =
      (runAgainst verifier prover (tapeVerifier C s least budget bs) p).any Prod.fst := by
  by_cases h : bs.length = challengeBits shape
  · rw [recordTape_eq C s least p bs () h,tapeVerifier_eq C s least budget bs h]
    apply Bool.eq_iff_iff.mpr
    rw [verifyTape_iff,and_iff_right h,verifyStream_run C s least budget
      le_rfl p _ (session_fit shape _ (challengeTape_complete shape bs h).1)]
  · simp [verifyTape,recordTape,tapeVerifier,h,runAgainst]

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
  have perm : (tapes.map (completeCoins numberCodec 128 shape)).Perm challenges :=
    (decoded_tapes shape).trans (verifier_challenges C s least).symm
  have bound := stream_complete_fixed C s least large small space tape long x a rel
  have len := perm.length_eq
  rw [List.length_map] at len
  rw [len]
  refine le_trans (le_of_eq ?_) bound
  have same (ev : SessionCoins F128 shape → Prop) :
      hits challenges ev = hits tapes (fun b => ev (completeCoins numberCodec 128 shape b)) := by
    rw [← hits_map (completeCoins numberCodec 128 shape) tapes ev]
    unfold hits
    exact (perm.symm.countP_eq _)
  rw [same]
  apply hits_congr
  intro b hb
  have exactWidth := ((mem_seqs _).mp hb).1
  dsimp only [recordStream,id]
  rw [recordTape_eq C s least _ b _ exactWidth]
  rw [verifyTape_iff,and_iff_right exactWidth]

private theorem exchange_eq {A : Type} (p : Endpoint Party Bool A) :
    projectedExchange C s least budget p =
      fun c => (projectedReplies C s least budget p c).bind (phase).reply.all := by
  funext c
  rw [projectedExchange, ← Replies.session_eq]
  rfl

/-- The four terms of withinBound evaluated on the verifier tape
and the extractor's list of rerun tapes. See verifier_tapes for their law. -/
def tapeBound {A : Type} (reruns : Nat) (p : Endpoint Party Bool A)
    (bad : Message × List Message → Prop) : Prop :=
  let S := shape
  withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
    points coins reruns (projectedExchange C s least budget p) ()
      (fun r => bad (Prod.map (challengeTape S) (List.map (challengeTape S)) r))

theorem tapeBound.mono {A : Type} (reruns : Nat) (p : Endpoint Party Bool A)
    (e f : Message × List Message → Prop) (sub : ∀ r, f r → e r)
    (h : tapeBound C s least reruns p e) : tapeBound C s least reruns p f := by
  unfold tapeBound withinBound at h ⊢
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
  let play := projectedReplies (A := A) C s least budget
  unfold tapeBound
  simp only [exchange_eq]
  apply (queriesSeed_iff _ _ _ _ _).mpr
  have fit (c : SessionCoins F128 S) (hc : c ∈ challenges) : c.Fit :=
    session_fit S c ((verifier_challenges C s least).mem_iff.mp hc)
  refine Network.encodeChallenges (fun c => c ∈ challenges) (challengeTape S)
    (completeCoins numberCodec 128 S) (Prod.map (completeCoins numberCodec 128 S) id)
    (fun c hc => completeCoins_tape S c (fit c hc)) ?_ ?_ ?_
    (stream_knowledge_sound (A := A) C s least large small narrow ports reruns positive)
  · intro p c x hc
    rw [recordTape_eq C s least _ _ _ (challengeTape_length S c (fit c hc))]
    dsimp only [recordStream,Prod.map,id_eq]
    rw [completeCoins_tape S c (fit c hc)]
  · intro p c x hc
    have len := challengeTape_length S c (fit c hc)
    rw [recordTape_eq C s least _ _ _ len,verifyTape_iff,completeCoins_tape S c (fit c hc),and_iff_right len]
    rfl
  · intro p x bad bad' events
    exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
      (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1))) points coins reruns
      (fun c => (play p c).bind (phase).reply.all) _ x bad bad' (fun _ _ => rfl) events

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
  apply (queriesSeed_family _ _ _ _ _).mpr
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
