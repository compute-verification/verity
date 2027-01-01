module
public import Proofs.Constructions.FlockTyped.RawTape
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import Proofs.Constructions.EndpointInput

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

namespace Phase
/-- Framing consumes inputs only. It cannot use the challenge tape. -/
theorem supply_requestBits (limit : Nat) (checks : List Frame.Check)
    (ts : List Move) (xs ys : List Message) (widths : xs.map List.length = ys.map List.length) :
    supply none (requestBits ts (checks.map (Frame.receiveChecked prover limit)) xs) ys.flatten =
      requestBits ts (checks.map (Frame.receiveChecked prover limit)) ys := by
  induction ts generalizing checks xs ys with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | draw w =>
      cases xs <;> cases ys <;> simp at widths
      · rfl
      · rename_i x xs y ys
        rw [requestBits_draw,requestBits_draw,List.flatten_cons,
          supply_sendAll _ _ _ _ _ widths.1,ih _ _ _ widths.2]
    | send =>
      cases checks with
      | nil => rfl
      | cons check checks =>
        rw [List.map_cons,requestBits_send,requestBits_send,Frame.receiveChecked,supply_receiveUntil]
        congr 1
        funext m
        cases m with
        | none => rfl
        | some m =>
          exact (supply_return none _ (Option.map (m :: ·)) _).trans
            (congrArg (fun p : Endpoint Party Bool (Option (List Message)) =>
              p >>= fun ms => .done (ms.map (m :: ·))) (ih checks xs ys widths))

end Phase

namespace Deployed
variable (S : Constraints)

theorem tapeSession_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits S) :
    tapeSession S limit bs = projectedSession S limit (completeCoins numberCodec 128 S bs) := by
  obtain ⟨hc,eq,_⟩ := challengeTape_complete S bs len
  have fit := session_fit S _ hc
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S
  have law := Phase.supply_requestBits limit (sessionChecks S).tests (sessionTurns S 128)
    (sessionDraws numberCodec 128 (zeroCoins S)) (sessionDraws numberCodec 128 (completeCoins numberCodec 128 S bs))
    ((widths _ (zeroCoins_fit S)).trans (widths _ fit).symm)
  rw [challengeTape_eq S _ fit] at eq
  rw [eq] at law
  rw [tapeSession,← session_endpoint S limit _ (zeroCoins_fit S),← session_endpoint S limit _ fit]
  exact law

theorem tapeSession_prefix (limit : Nat) (bs : Message) (n : Nat) :
    limitSends none (tapeSession S limit bs) n = tapeSession S limit (bs.take n) :=
  limitSends_supply ..

/-- Against any peer, at most this many sends. A complete response
requires every challenge bit to have been delivered. -/
theorem projectedSession_sends (limit : Nat) (c : SessionCoins _root_.Flock.F128 S) (fit : c.Fit) :
    Sends (fun x => x.isSome) (projectedSession S limit c) (challengeBits S) := by
  apply sends_readFrames (fun _ reader => reader) (p := sessionRequest S c)
    (fs := (Frame.replyChecks 128 512 S).map (Frame.receiveChecked prover limit))
  · intro l reader h
    obtain ⟨check,_,rfl⟩ := List.mem_map.mp h
    exact sends_receiveUntil prover _ _ _
  · intro answer
    rw [session_sends S c,challengeTape_length S c fit]

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "shape" => constraints C s least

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
  rw [programReply_eq C s least a tape enough i xs hx.le,
      programReply_eq C s least a tape enough i ys hy.le]
  let read := completeCoins numberCodec 128 shape
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape
  have fx := completeCoins_fit numberCodec 128 shape xs
  have fy := completeCoins_fit numberCodec 128 shape ys
  refine ChallengePrefix.reply_prefix (sessionDraws numberCodec 128) (fun c =>
    (sessionMessages numberCodec 128 digestCodec 512 shape
      (session D commit (constraints C · least) (encode C · least) lagrange skip pinned packing omega
        sizedNode sizedLeaf 1536 low s a tape c))[i]?) (drawsBeforeSend ts i)
    (widths _ fx) (widths _ fy) ?_ ?_
  · rw [← challengeTape_eq shape _ fx,← challengeTape_eq shape _ fy,
        (challengeTape_complete shape xs hx).2.1,(challengeTape_complete shape ys hy).2.1]
    exact same
  · exact session_causal numberCodec 128 digestCodec 512 D commit (constraints C · least) (encode C · least)
      lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
      deployed_codecs.long deployed_codecs.back (read xs) (read ys) i fx fy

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
    programReply,readPrefix_eq shape _ len.le,completeCoins_tape shape c fit]
  rfl

theorem tapeVerifier_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape) :
    tapeVerifier C s least limit bs =
      projectedVerifier C s least limit (completeCoins numberCodec 128 shape bs) := by
  simp only [tapeVerifier,ite_eq_left len,tapeSession_eq shape limit bs len,
    (challengeTape_complete shape bs len).2.2,Option.any_some,projectedVerifier]

/-- Interrupt before the next challenge bit. Even the final verdict
on early termination is independent of the unread suffix. -/
theorem tapeVerifier_prefix (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape)
    (n : Nat) (few : n < challengeBits shape) :
    limitSends false (tapeVerifier C s least limit bs) n =
      (tapeSession shape limit (bs.take n) >>= fun _ => .done false) := by
  let c := completeCoins numberCodec 128 shape bs
  let f := fun ms => checkBits C s least (c,ms)
  rw [tapeVerifier_eq C s least limit bs len,projectedVerifier,← tapeSession_eq shape limit bs len]
  change limitSends (f none) (tapeSession shape limit bs >>= fun ms => .done (f ms)) n = _
  rw [limitSends_return,tapeSession_prefix]
  exact (projectedSession_sends shape limit _ (zeroCoins_fit shape)).short none (bs.take n)
    (by rw [List.length_take];omega) f (by rintro (_|m) <;> simp)

theorem tapeVerifier_causal (limit : Nat) (bs cs : Message) (hb : bs.length = challengeBits shape)
    (hc : cs.length = challengeBits shape) (n : Nat) (same : bs.take n = cs.take n) :
    limitSends false (tapeVerifier C s least limit bs) n =
      limitSends false (tapeVerifier C s least limit cs) n := by
  by_cases few : n < challengeBits shape
  · rw [tapeVerifier_prefix C s least limit bs hb n few,tapeVerifier_prefix C s least limit cs hc n few,same]
  · rw [List.take_of_length_le (by omega : bs.length ≤ n),List.take_of_length_le (by omega : cs.length ≤ n)] at same
    rw [same]

/-- The prover sees a prefix of the verifier's random tape. Whenever
the verifier returns true every bit has crossed the channel in order. -/
theorem tapeVerifier_delivers {A : Type} (limit : Nat) (bs : Message) (peer : Endpoint Party Bool A) :
    let v := tapeVerifier C s least limit bs
    let seen := incoming prover verifier peer v
    seen <+: bs ∧ (∀ rest, runAgainst verifier prover v peer = some (true,rest) → seen = bs) := by
  by_cases len : bs.length = challengeBits shape
  · let c := completeCoins numberCodec 128 shape bs
    let f := fun ms => checkBits C s least (c,ms)
    let p := projectedSession shape limit (zeroCoins shape)
    have sends : Sends (fun x => x = true) (p >>= fun ms => .done (f ms)) bs.length := by
      rw [len]
      exact (projectedSession_sends shape limit _ (zeroCoins_fit shape)).return_map f
        (by rintro (_|m) <;> simp [f,checkBits])
    have eq : tapeVerifier C s least limit bs =
        supply (f none) (p >>= fun ms => .done (f ms)) bs := by
      rw [tapeVerifier_eq C s least limit bs len,projectedVerifier,
        ← tapeSession_eq shape limit bs len,supply_return]
      rfl
    rw [eq]
    obtain ⟨pre,all⟩ := sends.delivered (a := verifier) (b := prover) (by decide) _ peer (f none) bs
    exact ⟨pre,fun r h => all true r h rfl⟩
  · cases peer <;> simp [tapeVerifier,len,incoming,connect,sentValues,runAgainst]

end Deployed
end Constructions.FlockTyped
