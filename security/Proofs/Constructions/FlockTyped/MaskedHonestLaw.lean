module

public import Proofs.Constructions.FlockTyped.ChannelView
public import Proofs.Constructions.FlockTyped.MaskedStops
public import Proofs.Constructions.FlockTyped.MaskedConversationLaw

/-! The reference conversation and the whole-message endpoint consume
the same challenge prefix. Both expose exactly the replies preceding
the first refusal. The triggering challenge remains visible. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section run
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

local notation "deliveredReplies" => fun s a tape (c : MaskedSessionCoins E (constraints s)) =>
  List.take (sentBefore (maskedSessionTurns (constraints s) numberBits)
    (MaskedSessionCoins.stopsAt pinned packing (slot s) numberBits c))
    (maskedSessionMessages coin numberBits digest digestBits (constraints s)
      (Prod.fst (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
        tauLeaf saltBits point low s a tape c)))

theorem maskedReplies_agree (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (codecs : Codecs coin numberBits digest digestBits)
    (c d : MaskedSessionCoins E (constraints s)) (fc : c.Fit) (fd : d.Fit) :
    Agrees (maskedSessionTurns (constraints s) numberBits)
      (maskedSessionDraws coin numberBits c) (maskedSessionDraws coin numberBits d)
      ((deliveredReplies) s a tape c) ((deliveredReplies) s a tape d) :=
  agrees_take (maskedSession_agrees coin numberBits digest digestBits lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low D commit constraints encode slot codecs.long codecs.back s a tape c d fc fd)
    (sentBefore_agrees _ (fun t h => MaskedSessionCoins.stopsAt_fixed coin numberBits
      pinned packing (slot s) codecs.long codecs.back c d fc fd t h))

/-- On two well-shaped challenge tapes the bits already delivered
determine both the next reply and whether the prover refuses it. -/
theorem maskedReply_prefix (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (codecs : Codecs coin numberBits digest digestBits)
    (c d : MaskedSessionCoins E (constraints s)) (fc : c.Fit) (fd : d.Fit) (i : Nat) :
    let ts := maskedSessionTurns (constraints s) numberBits
    let n := ((drawWidths ts).take (drawsBeforeSend ts i)).sum
    (maskedSessionDraws coin numberBits c).flatten.take n =
      (maskedSessionDraws coin numberBits d).flatten.take n →
    ((deliveredReplies) s a tape c)[i]? = ((deliveredReplies) s a tape d)[i]? := by
  intro ts n same
  have widths := maskedSessionDraws_widths coin numberBits codecs.long codecs.back (constraints s)
  exact ChallengePrefix.reply_prefix (maskedSessionDraws coin numberBits)
    (fun x => ((deliveredReplies) s a tape x)[i]?) (drawsBeforeSend ts i) (widths c fc) (widths d fd) same
    (maskedReplies_agree coin numberBits digest digestBits D commit constraints encode slot lagrange skip
      pinned packing ω padding node leaf tauLeaf saltBits point low s a tape codecs c d fc fd i)

/-- Both the message prover and its bit implementation complete just the
challenges preceding this reply. This also covers the first refusal. -/
theorem maskedReply_take (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (codecs : Codecs coin numberBits digest digestBits)
    (c : MaskedSessionCoins E (constraints s)) (fit : c.Fit) (i : Nat) :
    let ts := maskedSessionTurns (constraints s) numberBits
    let ds := maskedSessionDraws coin numberBits c
    maskedHonestReply coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low s a tape i (ds.take (drawsBeforeSend ts i)).flatten =
      ((deliveredReplies) s a tape c)[i]? := by
  intro ts ds
  unfold maskedHonestReply
  rw [← List.getElem?_take]
  obtain ⟨u,fu,eq,read⟩ := completeMaskedCoins_mixed coin numberBits codecs.long codecs.back
    (constraints s) c fit (drawsBeforeSend ts i)
  rw [read]
  apply maskedReplies_agree coin numberBits digest digestBits D commit constraints encode slot lagrange skip
    pinned packing ω padding node leaf tauLeaf saltBits point low s a tape codecs u c fu fit i
  have size : drawCount ts = ds.length := by
    rw [← length_drawWidths,← maskedSessionDraws_widths coin numberBits codecs.long codecs.back _ c fit,
      List.length_map]
  rw [eq]
  exact List.take_left' (List.length_take_of_le ((drawsBeforeSend_le ts i).trans_eq size))

/-- The verifier sees the exact prefix through the last delivered challenge,
including on tapes where parsing the entire response would return none. -/
theorem masked_transcript (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s))
    (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    let ts := maskedSessionTurns (constraints s) numberBits
    let ds := maskedSessionDraws coin numberBits c
    let ms := maskedSessionMessages coin numberBits digest digestBits (constraints s)
      (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low s a tape c).1
    let n := sentBefore ts (c.stopsAt pinned packing (slot s) numberBits)
    let F := maskedHonestReply coin numberBits digest digestBits D commit constraints encode slot lagrange
      skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape
    (Endpoint.connect prover verifier (Endpoint.answerTo verifier
      (fun i cs => (F i cs.flatten).map (fun m => [m])) (Phase.blankRequest ts [([] : Message)]) 0 []) (Phase.request ts ds)).1 =
      Phase.transcript ts (ms.take n) ds := by
  intro ts ds ms n F
  have hm := length_maskedSessionMessages coin numberBits digest digestBits lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low D commit constraints encode slot s a tape c fit
  have widths := maskedSessionDraws_widths coin numberBits codecs.long codecs.back (constraints s) c fit
  have hd : ds.length = drawCount ts := by
    unfold ds ts
    rw [← length_drawWidths, ← widths, List.length_map]
  refine Phase.answerTo_transcript F ts 0 [] ms ds n hm.ge hd.ge ?_
  intro i _ _
  rw [Nat.zero_add,List.nil_append]
  exact maskedReply_take coin numberBits digest digestBits D commit constraints encode slot lagrange skip
    pinned packing ω padding node leaf tauLeaf saltBits point low s a tape codecs c fit i

/-- The honest prover stops exactly on the designated challenges. Otherwise the
parser recovers its response, even when the verifier will reject that response. -/
theorem maskedRunResponse_honest (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s))
    (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    maskedRunResponse coin numberBits digest digestBits D commit constraints s
        (maskedHonestProver coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned
          packing ω padding node leaf tauLeaf saltBits point low s a tape) c =
      if c.stops packing pinned (slot s) then none
      else some (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
        tauLeaf saltBits point low s a tape c).1 := by
  have long := codecs.long
  have back := codecs.back
  set ts := maskedSessionTurns (constraints s) numberBits
  let msgs := fun c : MaskedSessionCoins E (constraints s) => maskedSessionMessages coin numberBits digest digestBits (constraints s)
    (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s a tape c).1
  set ds := maskedSessionDraws coin numberBits c
  set n := sentBefore ts (c.stopsAt pinned packing (slot s) numberBits)
  have hm : (msgs c).length = sendCount ts :=
    length_maskedSessionMessages coin numberBits digest digestBits lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low D commit constraints encode slot s a tape c fit
  have widths := maskedSessionDraws_widths coin numberBits long back (constraints s) c fit
  have hd : ds.length = drawCount ts := by rw [← length_drawWidths, ← widths, List.length_map]
  have takes : Takes (readMaskedSession coin numberBits digest digestBits (constraints s)) (sendCount ts) :=
    (maskedSessionPhase coin numberBits digest digestBits (constraints s)).takes
  let F := maskedHonestReply coin numberBits digest digestBits D commit constraints encode slot lagrange skip
    pinned packing ω padding node leaf tauLeaf saltBits point low s a tape
  have run := Phase.parsed (fun k xs => F k (split ts xs.tail).2.flatten) ts ((msgs c).take n) ds _ takes
    ((List.length_take_le' _ _).trans_eq hm) hd (widths_at widths) (by
      intro u v e le
      have hs := split_weave_prefix u (.send :: v) ((msgs c).take n) ds le
        (by rw [hd,e,drawCount_append]; omega)
      rw [← e] at hs
      rw [List.tail_cons,hs,← show drawsBeforeSend ts (sendCount u) = drawCount u by rw [e,drawsBeforeSend_at]]
      exact maskedReply_take coin numberBits digest digestBits D commit constraints encode slot lagrange skip
        pinned packing ω padding node leaf tauLeaf saltBits point low s a tape codecs c fit (sendCount u))
  unfold maskedRunResponse maskedHonestProver
  rw [run]
  by_cases st : c.stops packing pinned (slot s) = true
  · rw [ite_eq_left st]
    obtain ⟨t, lt, ht⟩ := (stopsAt_iff pinned packing (slot s) numberBits c).mpr st
    have cut : n < sendCount ts := sentBefore_lt ts _ t lt ht (by
      rw [show ts = _ from maskedSessionTurns_eq .., show ∀ a b : List Move, a ++ (b ++ [.send, .send]) =
        (a ++ b ++ [.send]) ++ [.send] by simp]
      exact List.getLast?_concat)
    unfold Replies.all
    split
    · next h => exact False.elim (Nat.not_le.mpr ((List.length_take_le n (msgs c)).trans_lt cut) (takes _ _ _ h).1)
    · rfl
  · rw [ite_eq_right st]
    have all : n = sendCount ts := sentBefore_full pinned packing (slot s) numberBits c st
    rw [List.take_of_length_le (by omega)]
    exact readMaskedSession_back coin numberBits digest digestBits long back codecs.longDigest codecs.backDigest _ _
      (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit).1
      (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit).2

end run

end Constructions.FlockTyped
