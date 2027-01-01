module
public import constructions.FlockTyped.EncodingProgram

public import constructions.FlockTyped.Read
public import Proofs.Constructions.FlockTyped.TreeComplete
public import Proofs.Constructions.FlockTyped.BitHonest
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.ChallengeTape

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
theorem bitVerifier_projected (limit : Nat)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    bitVerifier C s least limit c = projectedVerifier C s least limit c := by
  rw [bitVerifier,projectedVerifier,← session_endpoint shape limit c fit]
  rw [readBits_eq]

def projectedReplies {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (Endpoint.runAgainst verifier prover (projectedSession shape limit c) p).bind Prod.fst

theorem projectedReplies_eq {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (fit : c.Fit) :
    projectedReplies C s least limit p c =
      Phase.bitReplies (phase).turns ((phase).frames limit) p ((phase).draws c) := by
  rw [projectedReplies,← session_endpoint _ _ c fit,Phase.Checks.endpoint_eq]
  rfl

/-- Changing the public budget can only remove a transcript containing
an oversized reply. Neither the challenges nor the peer need be honest. -/
theorem projectedReplies_budget {A : Type} (k n : Nat) (le : k ≤ n)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) (ms : List Message) :
    projectedReplies C s least k p c = some ms ↔
      projectedReplies C s least n p c = some ms ∧ ∀ m ∈ ms, m.length ≤ k := by
  unfold projectedReplies projectedSession Network.receiveSession
  rw [← session_tests,(sessionChecks shape).frames,(sessionChecks shape).frames]
  unfold Phase.frames
  apply Endpoint.readFrames_filter
  intro f m u v
  simpa only [Phase.receiveFrame,List.length_nil,Nat.zero_add] using
    Endpoint.receiveUntil_budget prover verifier (fun x => decide (f x = some [])) n k le [] m u v

def compileResponse (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (c : SessionCoins F128 shape) :=
  let m := IOP.prove circuitLagrange circuitSkip pinned circuitPacking omega low shape
    (encode C s least a) c (schedule (shape).m) (Encoding.codeword omega circuitPacking)
  IOP.compileM 1536 low TreeProgram.prepare Prod.fst Prod.snd tape c m

theorem compileResponse_eq (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (enough : tapeBits 1536 shape ≤ tape.length) (c : SessionCoins F128 shape) (fit : c.Fit) :
    compileResponse C s least a tape c =
      some (session D commit setup (encode C · least) lagrange skip pinned packing omega
        sizedNode sizedLeaf 1536 low s a tape c) := by
  rw [compileResponse,circuitLagrange_eq,circuitSkip_eq,circuitPacking_eq,Encoding.codeword_eq,
    ← IOP.compile_prove sizedNode sizedLeaf 1536 low lagrange skip pinned packing omega setup (encode C · least) s a]
  exact TreeProgram.compile_prove packing omega low lagrange skip pinned
    (encode C s least a) tape c enough
    fit.1.2.1 fit.2.2.1

/-- Only the public request supplies padding. No reply is produced
if decoding fails or the challenge history is too long. -/
def programReply (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (i : Nat) (bs : Message) : Option Message := do
  let c ← readPrefix shape bs
  let out ← compileResponse C s least a tape c
  ((Format.session numberCodec 128 digestCodec 512 shape).write out)[i]?

local notation "messagesAt" => fun a t c =>
  sessionMessages numberCodec 128 digestCodec 512 shape
    (session D commit setup (encode C · least) lagrange skip pinned packing omega
      sizedNode sizedLeaf 1536 low s a t c)

theorem programReply_eq (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (enough : tapeBits 1536 shape ≤ tape.length) (i : Nat) (bs : Message)
    (short : bs.length ≤ challengeBits shape) :
    programReply C s least a tape i bs =
      ((messagesAt) a tape (completeCoins numberCodec 128 shape bs))[i]? := by
  simp only [programReply,readPrefix_eq shape bs short,Option.bind_eq_bind,Option.bind_some,
    compileResponse_eq C s least a tape enough _ (completeCoins_fit numberCodec 128 shape bs),← Messages.session_eq numberCodec 128 digestCodec 512 shape]

/-- The prover starts with no verifier randomness. The public template is
used only for message order and widths. Every actual challenge comes from
the peer. The compiler supplies commitments and answers from IOP tables. -/
def compiledProver (a : Opening D (Blind := Bits blindBits)) (tape : List Bool) :=
  if tapeBits 1536 shape ≤ tape.length then
    Endpoint.answerTo verifier (programReply C s least a tape) (sessionRequest shape (zeroCoins shape)) 0 []
  else .done none

/-- Equality of endpoints holds before choosing a verifier or a schedule.
The tape must supply the salt of every row in both repetitions. -/
theorem compiledProver_eq (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (enough : tapeBits 1536 shape ≤ tape.length) :
    compiledProver C s least a tape = honestBits C s least a tape := by
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back
    shape (zeroCoins shape) (zeroCoins_fit shape)
  let reply := fun (i : Nat) (bs : Message) =>
    ((messagesAt) a tape (completeCoins numberCodec 128 shape bs))[i]?
  simp only [compiledProver,ite_eq_left enough]
  refine Eq.trans (Endpoint.answerTo_congr (n := challengeBits shape) (g := reply) _ _ _ _ ?_ ?_) ?_
  · intro answers
    rw [session_sends shape _ (zeroCoins_fit shape),← challengeTape_eq shape _ (zeroCoins_fit shape),
      List.length_nil,Nat.zero_add]
    exact le_rfl
  · exact programReply_eq C s least a tape enough
  rw [← Endpoint.answerTo_fragment,sessionRequest_eq shape _ (zeroCoins_fit shape),Endpoint.answerTo_fragment]
  exact Phase.answerTo_request reply (sessionTurns shape 128) _ _ [] [] 0 widths (fun _ => rfl)

/-- A single public dummy opening reproduces every interrupted sender
sequence and challenge bit, even when a reply exceeds the budget.
This hides only the schedule. The prover's payloads are erased. -/
theorem projected_public_prefix (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let visible := fun x t =>
      let net := Phase.peers (compiledProver C s least x t) (projectedVerifier C s least limit c)
      (Endpoint.executePrefix net ss guard).1.map fun e => Phase.publicBit (e.src,e.value)
    visible a tape =
      visible (fun _ => false,fun _ _ => false) (List.replicate tape.length false) := by
  dsimp only
  by_cases enough : tapeBits 1536 shape ≤ tape.length
  · rw [compiledProver_eq _ _ _ _ _ enough,compiledProver_eq _ _ _ _ _ (by simpa using enough),← bitVerifier_projected C s least limit c fit]
    exact honest_public_prefix C s least limit _ _ _ _ (by simp) c fit ss guard blind
  · simp only [compiledProver,List.length_replicate,ite_eq_right enough]

/-- Every delivered frame is exactly the encoding of the compiled IOP
response, including both repetitions and their shared initial commitment.
An undersized salt tape stops before the first bit. -/
theorem projected_transcript_iff (limit : Nat)
    (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (fit : c.Fit) (ms : List Message) :
    projectedReplies C s least limit (compiledProver C s least a tape) c = some ms ↔
      tapeBits 1536 shape ≤ tape.length ∧
      ms = sessionMessages numberCodec 128 digestCodec 512 shape (IOP.compile sizedNode sizedLeaf 1536 low tape c
        (IOP.prove lagrange skip pinned packing omega low shape (encode C s least a) c)) ∧
      ∀ m ∈ ms, m.length ≤ limit := by
  by_cases enough : tapeBits 1536 shape ≤ tape.length
  case neg =>
    rw [compiledProver,ite_eq_right enough,projectedReplies_eq C s least _ _ _ fit]
    simp only [enough,false_and,iff_false]
    simp only [sessionPhase,twicePhase,Phase.turns,Phase.onto,Phase.frames,Phase.readers,
      List.singleton_append,List.map_cons]
    rw [Phase.bitReplies_stopped]
    · simp
    · exact (Format.suffix_digestBlock []).trans (by simp [Frame.skipBlock,Frame.read_nil])
  rw [and_iff_right enough]
  obtain ⟨n,le,big⟩ := exists_frame_limit C s least limit a tape c
  rw [compiledProver_eq _ _ _ _ _ enough,projectedReplies_budget C s least limit n le _ _,
    projectedReplies_eq C s least n _ _ fit,
    bitReplies_honest C s least n a tape c fit big,Option.some.injEq,
    IOP.compile_prove sizedNode sizedLeaf 1536 low lagrange skip pinned packing omega setup (encode C · least) s a]
  exact and_congr_left' eq_comm

theorem projectedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      checkBits C s least (c,projectedReplies C s least limit p c) := by
  rw [projectedVerifier,Endpoint.runAgainst_bind,projectedReplies]
  cases Endpoint.runAgainst verifier prover (projectedSession shape limit c) p <;> rfl

/-- Parse the frames delivered by projection, consuming the full list. -/
def projectedExchange {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) :=
  (projectedReplies C s least limit p c).bind
    (Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse)

/-- Replay is exact before introducing any tables or cryptographic assumptions. -/
theorem projectedVerifier_replay {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      (projectedExchange C s least limit p c).any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape m c := by
  rw [projectedVerifier_record,checkBits_eq,Replies.session_eq,projectedExchange]

/-- Against any bit prover, failed transport and failed parsing reject.
For a parsed reply the additional tests beyond the IOP are precisely the
two authentications, provided direct reads agree on the addressed rows.
This equality alone does not extract tables fixed before the challenges. -/
theorem projectedVerifier_iop {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 shape)
    (initial : IOP.Codeword) (left right : Nat → IOP.Codeword)
    (same : ∀ m, projectedExchange C s least limit p c = some m →
      IOP.ReadsFrom low initial left m.first c.first m.openings.1 ∧
      IOP.ReadsFrom low initial right m.second c.second m.openings.2) :
    (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst =
      (projectedExchange C s least limit p c).any fun m =>
        let links := fun i => (link shape c.points i).lift (A := F128)
        let auth := IOP.authenticates omega low lagrange skip pinned packing sizedNode sizedLeaf 1536 m.root links
        IOP.accepts lagrange skip pinned packing omega low shape
          ⟨initial,IOP.interpret left m.first,IOP.interpret right m.second⟩ c &&
        auth m.first c.first m.openings.1 && auth m.second c.second m.openings.2 := by
  rw [projectedVerifier_replay C s least limit p c]
  refine any_parsed _ _ _ fun m h => ?_
  obtain ⟨first,second⟩ := same m h
  exact IOP.replay_eq_of_reads omega low lagrange skip pinned packing sizedNode sizedLeaf 1536
    m c initial left right first second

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

/-- The same four error terms for all representations of a projected exchange. -/
def projectedBound {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A) :=
  let S := shape
  withinBound lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange C s least limit p)

theorem projectedBound.onSupport {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A)
    (x : Unit) (bad bad' : SessionCoins F128 shape × List (SessionCoins F128 shape) → Prop) :
    let S := shape
    let runs := sessions (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    (∀ r : SessionCoins F128 S × List (SessionCoins F128 S), r.1 ∈ runs → (∀ c ∈ r.2, c ∈ runs) → (bad r ↔ bad' r)) →
    projectedBound C s least limit reruns p x bad → projectedBound C s least limit reruns p x bad' := by
  intro S runs events
  exact withinBound_onSupport lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S
    (fun w l c => coinsBefore numberCodec 128 c (closeMove S 128 w (l - 1)))
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange C s least limit p) _ x bad bad' (fun _ _ => rfl) events

private theorem exchange_eq {A : Type} (limit : Nat) (p : Endpoint Party Bool A) :
    projectedExchange C s least limit p =
      fun c => (projectedReplies C s least limit p c).bind (phase).reply.all := by
  funext c
  rw [projectedExchange, ← Replies.session_eq]
  rfl

/-- One extractor for all bit peers. Each rerun returns precisely the
challenges and the raw frames delivered to the projected check. The four
error terms are evaluated on these same runs. -/
theorem projected_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,projectedReplies C s least limit p c))
      (fun _ t => checkBits C s least t = true)
      UsesSeed (projectedBound (A := A) C s least limit reruns) := by
  let S := shape
  let points := draws (draws coinList (24 + S.blocksLog)) 2
  let coins := runCoins D commit setup s coinList
  let play := projectedReplies (A := A) C s least limit
  unfold projectedBound
  simp only [exchange_eq]
  let ref := fun (p : Endpoint Party Bool A) (c : SessionCoins F128 S) =>
    Phase.bitReplies (sessionTurns S 128) ((phase).frames limit) p (sessionDraws numberCodec 128 c)
  let valid := fun c => c ∈ sessions points coins
  have fit : ∀ r ∈ coins, r.opening.Fit S := fit_repetitionProduct _ _ _
  have eq : ∀ p c, valid c → ref p c = play p c := by
    intro p c hc
    have good : c.Fit := ⟨fit _ (sessions_rep hc 0),fit _ (sessions_rep hc 1)⟩
    exact (projectedReplies_eq C s least limit p c good).symm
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

/-- In either terminal query, only the addresses affect honest replies.
The result includes refusal for any frame limit or salt tape. The verifier
still needs its own batching challenges to decide the equations. -/
theorem projectedReplies_terminal (limit : Nat)
    (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (x y : QueryCoins F128) (fit : c.Fit)
    (fit' : ({c with first.opening.query := x, second.opening.query := y} :
      SessionCoins F128 shape).Fit)
    (left : positions low ((schedule (shape).m).getLastD noLevel) x.queries =
      positions low ((schedule (shape).m).getLastD noLevel) c.first.opening.query.queries)
    (right : positions low ((schedule (shape).m).getLastD noLevel) y.queries =
      positions low ((schedule (shape).m).getLastD noLevel) c.second.opening.query.queries) :
    projectedReplies C s least limit (compiledProver C s least a tape)
        {c with first.opening.query := x, second.opening.query := y} =
      projectedReplies C s least limit (compiledProver C s least a tape) c := by
  apply Option.ext
  intro ms
  rw [projected_transcript_iff C s least limit a tape _ fit' ms,
    projected_transcript_iff C s least limit a tape _ fit ms]
  let sch := schedule (shape).m
  have last : sch.getD (sch.length-1) noLevel = sch.getLastD noLevel := by
    simp only [List.getD_eq_getElem?_getD,List.getLastD_eq_getLast?,List.getLast?_eq_getElem?]
  have h := IOP.compileM_terminal (M := Id) 1536 low (IOP.prepareTree sizedNode sizedLeaf)
    Merkle.Tree.cap answersAt lagrange skip pinned packing omega sch (IOP.encode packing omega)
    (encode C s least a) tape c x y
    (by rw [IOP.requestAt,IOP.requestAt,last]; exact congrArg (_,·) left)
    (by rw [IOP.requestAt,IOP.requestAt,last]; exact congrArg (_,·) right)
  dsimp only at h
  unfold IOP.compile
  rw [h]

end Constructions.FlockTyped.Deployed
