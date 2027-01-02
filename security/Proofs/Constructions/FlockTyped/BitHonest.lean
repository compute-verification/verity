module
public import constructions.FlockTyped.EncodingProgram
public import constructions.FlockTyped.Read
public import Proofs.Constructions.FlockTyped.TreeComplete
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import security.Proofs.Endpoint.Prefix
public import Proofs.Constructions.FlockTyped.BitCompleteness
public import Proofs.Constructions.FlockTyped.BitSound
public import Proofs.Constructions.FlockTyped.HonestLaw
public import Proofs.Constructions.FlockTyped.OpeningLengths

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

open Format in
/-- The deployed variable-length opening can cross an ordinary typed
endpoint boundary. The limit applies separately to each incoming opening. -/
theorem transmit_queries {L A : Type} [DecidableEq L] {l : L} {limit : Nat}
    {p : Endpoint L (List (Queried (ByteDigest 64))) A}
    {t : List (Endpoint.Delivery L (List (Queried (ByteDigest 64))))} {a : A}
    (run : Endpoint.Follows l p t a)
    (fits : ∀ s x, ⟨s,l,x⟩ ∈ t → ((queries digestCodec 512).write x).length ≤ limit) :
    Endpoint.Follows l (p.transmit (queries digestCodec 512).write fun s =>
      Frame.receiveChecked s limit queryChecks.test >>= fun m =>
        .done (m.bind (queries digestCodec 512).codec.decode))
      (t.flatMap (Endpoint.Delivery.expand (queries digestCodec 512).write)) (some a) := by
  refine queryChecks.transmit (stable_queries digestCodec 512) run ?_
  intro s x mem
  refine ⟨fits s x mem,?_⟩
  have h := reads_queries digestCodec 512
    (reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) x []
  simpa only [Draws.next,StateT.run,List.append_nil] using h

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape
local notation "honest" => session (D := D) (commit := commit) (constraints := setup) (encode := (encode C · least))
  (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := omega) (node := sizedNode) (leaf := sizedLeaf) (saltBits := 1536) (low := low) s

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

theorem programReply_eq (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (enough : tapeBits 1536 shape ≤ tape.length) (i : Nat) (bs : Message)
    (short : bs.length ≤ challengeBits shape) :
    programReply C s least a tape i bs =
      honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape i bs := by
  simp only [honestReply,programReply,readPrefix_eq shape bs short,Option.bind_eq_bind,Option.bind_some,
    compileResponse_eq C s least a tape enough _ (completeCoins_fit numberCodec 128 shape bs),← Messages.session_eq numberCodec 128 digestCodec 512 shape]

/-- The prover starts with no verifier randomness. The public template is
used only for message order and widths. Every actual challenge comes from
the peer. The compiler supplies commitments and answers from IOP tables. -/
def compiledProver (a : Opening D (Blind := Bits blindBits)) (tape : List Bool) :=
  if tapeBits 1536 shape ≤ tape.length then
    Endpoint.answerTo verifier (programReply C s least a tape) (sessionRequest shape (zeroCoins shape)) 0 []
  else .done none

/-- Any tape of the public length can supply the unrevealed challenges. -/
theorem programReply_padding (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (enough : tapeBits 1536 shape ≤ tape.length) (i : Nat) :
    let n := challengeBitsBefore shape i
    ∀ bs pad : Message, bs.length = challengeBits shape → pad.length = challengeBits shape →
      programReply C s least a tape i (bs.take n ++ pad.drop n) = programReply C s least a tape i bs := by
  rw [challengeBitsBefore_eq]
  let ts := sessionTurns shape 128
  intro n
  apply (ChallengePrefix.padding_iff _ _ _).mpr
  intro xs ys hx hy same
  obtain ⟨x,fx,rfl⟩ := challengeTape_complete shape xs hx
  obtain ⟨y,fy,rfl⟩ := challengeTape_complete shape ys hy
  simp only [programReply,readPrefix_tape shape x fx,readPrefix_tape shape y fy,Option.bind_eq_bind,
    Option.bind_some,compileResponse_eq C s least a tape enough x fx,
    compileResponse_eq C s least a tape enough y fy,← Messages.session_eq numberCodec 128 digestCodec 512 shape]
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape
  refine ChallengePrefix.reply_prefix (sessionDraws numberCodec 128) (fun c =>
    (sessionMessages numberCodec 128 digestCodec 512 shape
      (session D commit (constraints C · least) (encode C · least) lagrange skip pinned packing omega
        sizedNode sizedLeaf 1536 low s a tape c))[i]?) (drawsBeforeSend ts i)
    (widths _ fx) (widths _ fy) ?_ ?_
  · rw [← challengeTape_eq shape x fx,← challengeTape_eq shape y fy]
    exact same
  · exact session_causal numberCodec 128 digestCodec 512 D commit (constraints C · least) (encode C · least)
      lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
      deployed_codecs.long deployed_codecs.back x y i fx fy

/-- For every completion of the incoming challenges, evaluating this
reply on the public prefix gives the same result as on the complete tape.
In particular the choice of padding cannot affect the reply. -/
theorem programReply_prefix (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (enough : tapeBits 1536 shape ≤ tape.length) (i : Nat) (bs : Message)
    (len : bs.length = challengeBits shape) :
    let n := challengeBitsBefore shape i
    programReply C s least a tape i (bs.take n) = programReply C s least a tape i bs := by
  intro n
  let pad := challengeTape shape (zeroCoins shape)
  refine Eq.trans ?_ (programReply_padding C s least a tape enough i bs pad len rfl)
  unfold programReply readPrefix
  rw [ChallengePrefix.read_take _ (pad := pad) len n]

/-- After any i replies, the request exposes exactly enough challenges
to compute reply i. The earlier reply values may be arbitrary. -/
theorem programReply_request (a : Opening D (Blind := Bits blindBits)) (tape : Message)
    (enough : tapeBits 1536 shape ≤ tape.length)
    (c : SessionCoins _root_.Flock.F128 shape) (fit : c.Fit) (xs : List Message) :
    let challenges := ((sessionRequest shape c).repliesTo xs).flatMap Prod.snd
    programReply C s least a tape xs.length challenges =
      (compileResponse C s least a tape c).bind fun out =>
        ((Format.session numberCodec 128 digestCodec 512 shape).write out)[xs.length]? := by
  have len := challengeTape_length shape c fit
  dsimp only
  rw [challenges_before shape c fit,programReply_prefix C s least a tape enough _ _ len,
    programReply,readPrefix_tape shape c fit]
  rfl

theorem plain_total (S : Constraints) (c : SessionCoins F128 S) (fit : c.Fit)
    {ms : List Message} (ok : Frame.consume (plainFraming S).tests ms = some []) :
    Endpoint.fromInputs prover ((sessionPhase numberCodec 128 digestCodec 512 S).template c) ms =
      some true := by
  have h := (sessionPhase_fits numberCodec 128 digestCodec 512 S c).mpr fit
  refine Phase.request_total _ _ _ (Phase.length_draws _ _ h) ?_
  have len := congrArg List.length (session_frames S 0)
  rw [Phase.frames,List.length_map,List.length_map,Phase.length_readers] at len
  exact (Frame.consumed ok).length_eq.symm.trans len.symm

private theorem honest_parse (a : Opening D (Blind := Bits blindBits)) (tape : List Bool)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse
      (sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c)) =
      some (honest a tape c) := by
  rw [← Replies.session_eq]
  have shaped := session_shaped numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c fit
  have backs := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) shape
  exact ((phase).replied backs _ shaped).all

/-- The budget must cover each individual honest reply, including the
two variable-length openings. It need not cover their concatenation. -/
theorem projectedReplies_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (enough : tapeBits 1536 shape ≤ tape.length)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    projectedReplies C s least limit (compiledProver C s least a tape) c =
      some (sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c)) := by
  rw [projectedReplies,projectedSession,compiledProver,ite_eq_left enough]
  have read := honest_parse C s least a tape c fit
  refine Frame.bitReplies_honest verifier_ne_prover limit (session_delimits shape).1 _ _ _ _
    (sessionRequest_eq shape c fit)
    (Network.request_layout numberCodec 128 number_length shape (zeroCoins_fit shape) fit)
    ?_ ((plainFraming shape).correct.consumed read) fits ?_
  · exact plain_total (shape) c fit ((plainFraming shape).correct.consumed read)
  intro rs _
  rw [programReply_request C s least a tape enough c fit,compileResponse_eq C s least a tape enough c fit,
    Option.bind_some,← Messages.session_eq]

theorem projectedExchange_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (enough : tapeBits 1536 shape ≤ tape.length)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    projectedExchange C s least limit (compiledProver C s least a tape) c =
      some (honest a tape c) := by
  rw [projectedExchange,projectedReplies_honest C s least limit a tape enough c fit fits,Option.bind_some]
  exact honest_parse C s least a tape c fit

/-- Every bit in Core's log is accounted for by one challenge or one
reply, in order. This includes both sets of authentication paths. -/
theorem honest_bit_log (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (enough : tapeBits 1536 shape ≤ tape.length)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    (Endpoint.connect verifier prover (projectedVerifier C s least limit c) (compiledProver C s least a tape)).1 =
      Endpoint.framedLog verifier prover limit (sessionRequest shape c)
        (sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c)) := by
  obtain ⟨n,le,fits⟩ := Frame.exists_limit limit
    (sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c))
  rw [projectedVerifier,Endpoint.connect_return_log]
  apply (plainFraming shape).delivery verifier prover (sessionRequest shape c) limit n le
  exact projectedReplies_honest C s least n a tape enough c fit fits

/-- At any public budget, the whole sequence of senders and
challenge bits is independent of the witness and the contents of the
tape. This is a scheduling result, with prover payloads erased. -/
theorem honest_public_log (limit : Nat) (a b : Opening D (Blind := Bits blindBits))
    (t u : List Bool) (same : t.length = u.length)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    let log := fun x tape =>
      (Endpoint.connect verifier prover (projectedVerifier C s least limit c) (compiledProver C s least x tape)).1
    (log a t).map (Endpoint.hidePayload prover) = (log b u).map (Endpoint.hidePayload prover) := by
  dsimp only
  by_cases long : tapeBits 1536 shape ≤ t.length
  · rw [honest_bit_log C s least limit a t long c fit,
      honest_bit_log C s least limit b u (same ▸ long) c fit]
    have fixed : (sessionRequest shape c).Nonadaptive := Network.request_nonadaptive _ _ _ _
    exact fixed.framedLog_map verifier prover limit (Endpoint.hidePayload prover)
      (by simp [Endpoint.hidePayload]) (session_frame_lengths numberCodec 128 digestCodec 512
        deployed_codecs.long deployed_codecs.longDigest lagrange skip pinned packing omega sizedNode sizedLeaf
        1536 low D commit setup (encode C · least) s a b t u same c)
  · simp only [compiledProver,← same,ite_eq_right long]

/-- The actual interrupted runtime retains the same sender sequence and
challenge bits at every cut, provided the guard cannot inspect a hidden
prover bit to decide whether the transfer occurs. -/
theorem honest_public_prefix (limit : Nat) (a b : Opening D (Blind := Bits blindBits))
    (t u : List Bool) (same : t.length = u.length)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let visible := fun x tape =>
      let net := Endpoint.peers verifier_ne_prover.symm (compiledProver C s least x tape) (projectedVerifier C s least limit c)
      (Endpoint.executePrefix net ss guard).1.map fun e => Endpoint.hidePayload prover (e.src,e.value)
    visible a t = visible b u := by
  have eq := honest_public_log C s least limit a b t u same c fit
  dsimp only at eq ⊢
  generalize compiledProver C s least a t = p, compiledProver C s least b u = q,
    projectedVerifier C s least limit c = v at eq ⊢
  have idle (r : Endpoint Party Bool (Option Unit)) :
      ∀ l, l ≠ verifier → l ≠ prover → ∃ y, Endpoint.peers verifier_ne_prover.symm r v l = .done y :=
    fun l hv hp => Endpoint.peers_idle verifier_ne_prover.symm _ _ l hp hv
  rw [Endpoint.executePrefix_pair (idle p),Endpoint.executePrefix_pair (idle q)]
  exact Endpoint.publicPrefix_eq verifier_ne_prover blind ss eq

end Constructions.FlockTyped.Deployed
