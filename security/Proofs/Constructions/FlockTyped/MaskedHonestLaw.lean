module

import constructions.Common.Count
public import Proofs.Constructions.FlockTyped.ChannelView
public import Proofs.Constructions.FlockTyped.MaskedStops
public import Proofs.Constructions.FlockTyped.MaskedConversationLaw

/-! **The masked honest run** (`maskedRunResponse_honest`): at each turn the masked honest prover sends the masked
session's answer at the coins it completes from the draws so far, where it has not stopped; both are the coins drawn's
(`maskedSession_agrees`, `stopsAt_fixed`, at the mixed coins of `completeMaskedCoins_mixed`). So where the coins do not
stop it its run is the answer's messages and the draws woven, read back as the answer (`readMaskedSession_back`); where
they do, a message is missing (`chain_stop`). -/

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
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

local notation "deliveredReplies" => fun s a tape (c : MaskedSessionCoins E (constraints s)) =>
  List.take (sentBefore (maskedSessionTurns (constraints s) numberBits)
    (MaskedSessionCoins.stopsAt pinned packing (slot s) numberBits c))
    (maskedSessionMessages coin numberBits digest digestBits (constraints s)
      (Prod.fst (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
        tauLeaf saltBits point low s a tape c)))

omit [DecidableEq Digest] in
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

omit [DecidableEq Digest] in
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

omit [DecidableEq Digest] in
private theorem masked_turn (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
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
    ∀ u v, ts = u ++ .send :: v →
      F (sendCount u) ([] :: weave u ms ds) = (ms.take n)[sendCount u]? := by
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
  let F := fun (k : Nat) (xs : List Message) =>
    let c := completeMaskedCoins coin numberBits (constraints s) (split ts xs.tail).2.flatten
    if k < sentBefore ts (c.stopsAt pinned packing (slot s) numberBits) then (msgs c)[k]? else none
  have answer : ∀ a' b', ts = a' ++ .send :: b' → F (sendCount a') ([] :: weave a' (msgs c) ds) =
      ((msgs c).take n)[sendCount a']? := by
    intro a' b' e
    have hs := split_weave_prefix a' (.send :: b') (msgs c) ds
      (by rw [hm, e, sendCount_append, sendCount_send]; omega) (by rw [hd, e, drawCount_append, drawCount_send]; omega)
    rw [← e] at hs
    obtain ⟨c'', f'', e'', cc⟩ := completeMaskedCoins_mixed coin numberBits long back (constraints s) c fit (drawCount a')
    have j : drawCount a' ≤ ds.length := by rw [hd, e, drawCount_append, drawCount_send]; omega
    have same : (maskedSessionDraws coin numberBits c'').take (drawsBeforeSend ts (sendCount a')) =
        ds.take (drawsBeforeSend ts (sendCount a')) := by
      rw [e, drawsBeforeSend_at, e'']
      exact List.take_left' (List.length_take_of_le j)
    have cc' : completeMaskedCoins coin numberBits (constraints s) (ds.take (drawCount a')).flatten = c'' := cc
    show (if sendCount a' < sentBefore ts _ then _ else none) = _
    simp only [List.tail_cons, hs, cc']
    rw [← List.getElem?_take]
    exact maskedReplies_agree coin numberBits digest digestBits D commit constraints encode slot lagrange skip
      pinned packing ω padding node leaf tauLeaf saltBits point low s a tape codecs c'' c f'' fit (sendCount a') same
  exact answer

omit [DecidableEq Digest] in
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
    (Endpoint.connect prover verifier (Phase.serve F ts 0 [[]]) (Phase.request ts ds)).1 =
      Phase.transcript ts (ms.take n) ds := by
  intro ts ds ms n F
  have hm := length_maskedSessionMessages coin numberBits digest digestBits lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low D commit constraints encode slot s a tape c fit
  have widths := maskedSessionDraws_widths coin numberBits codecs.long codecs.back (constraints s) c fit
  have hd : ds.length = drawCount ts := by
    unfold ds ts
    rw [← length_drawWidths, ← widths, List.length_map]
  refine Phase.serve_transcript F ts 0 [[]] ms ds n hm.ge hd.ge ?_
  intro u v e _
  simpa only [Nat.zero_add,List.singleton_append] using
    masked_turn coin numberBits digest digestBits D commit constraints encode slot
    lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape c codecs fit u v e

omit [DecidableEq Digest] in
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
  let F := fun (k : Nat) (xs : List Message) =>
    let c := completeMaskedCoins coin numberBits (constraints s) (split ts xs.tail).2.flatten
    if k < sentBefore ts (c.stopsAt pinned packing (slot s) numberBits) then (msgs c)[k]? else none
  have σ : maskedHonestProver coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low s a tape = Strategy.turns F := rfl
  have answer : ∀ a' b', ts = a' ++ .send :: b' → F (sendCount a') ([] :: weave a' (msgs c) ds) =
      ((msgs c).take n)[sendCount a']? :=
    masked_turn coin numberBits digest digestBits D commit constraints encode slot
    lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape c codecs fit
  have sized := fun a' b' bits (e : ts = a' ++ .draw bits :: b') => widths_at widths a' b' bits e
  unfold maskedRunResponse
  rw [σ]
  by_cases st : c.stops packing pinned (slot s) = true
  · rw [ite_eq_left st]
    obtain ⟨t, lt, ht⟩ := (stopsAt_iff pinned packing (slot s) numberBits c).mpr st
    have cut : n < sendCount ts := sentBefore_lt ts _ t lt ht (by
      rw [show ts = _ from maskedSessionTurns_eq .., show ∀ a b : List Move, a ++ (b ++ [.send, .send]) =
        (a ++ b ++ [.send]) ++ [.send] by simp]
      exact List.getLast?_concat)
    obtain ⟨a', b', e, na⟩ := exists_send ts n cut
    have miss := chain_stop F (msgs c) ds a' b' (by rw [hm, e, sendCount_append, sendCount_send]; omega)
      (by rw [hd, e, drawCount_append, drawCount_send]; omega)
      (fun a'' b'' e' => by
        rw [answer a'' (b'' ++ .send :: b') (by rw [e, e']; simp), List.getElem?_take, ite_eq_left (by
          rw [← na, e', sendCount_append, sendCount_send]; omega)])
      (fun a'' b'' bits e' => sized a'' (b'' ++ .send :: b') bits (by rw [e, e']; simp))
      (by rw [answer a' b' e, List.getElem?_take, na, ite_eq_right (Nat.lt_irrefl n)])
    rw [← e] at miss
    have none_mapM : (chainMessages ts (Strategy.turns F) ds).mapM id = none := by
      cases h : (chainMessages ts (Strategy.turns F) ds).mapM id with
      | none => rfl
      | some xs =>
        have := eq_map_some h
        rw [this] at miss
        simp at miss
    rw [none_mapM, Option.bind_none]
  · rw [ite_eq_right st]
    have all : n = sendCount ts := sentBefore_full pinned packing (slot s) numberBits c st
    have answer' : ∀ a' b', ts = a' ++ .send :: b' → F (sendCount a') ([] :: weave a' (msgs c) ds) =
        (msgs c)[sendCount a']? := fun a' b' e => by
      rw [answer a' b' e, List.take_of_length_le (by omega)]
    have run := (chain_weave F ts (msgs c) ds hm.ge hd.ge answer' sized ts [] [] rfl (by simp [said, weave])
      (by simp [delivered]; rfl)).1
    have run' : chainMessages ts (Strategy.turns F) ds = (weave ts (msgs c) ds).map some := run
    rw [run', mapM_map_some, Option.bind_some, split_weave _ _ _ hm hd]
    exact readMaskedSession_back coin numberBits digest digestBits long back codecs.longDigest codecs.backDigest _ _
      (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit).1
      (maskedResponse_shaped _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s a tape c fit).2

omit [DecidableEq Digest] in
/-- A masked peer refuses at the prescribed challenge stops. Whether the
returned equations hold remains a separate verifier check. -/
theorem exchange_masked (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s))
    (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    let phase := maskedSessionPhase coin numberBits digest digestBits (constraints s)
    let reply := maskedHonestReply coin numberBits digest digestBits D commit constraints encode slot
      lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape
    phase.exchange (phase.peer reply) c =
      if c.stops packing pinned (slot s) then none
      else some (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding
        node leaf tauLeaf saltBits point low s a tape c).1 := by
  intro phase reply
  exact (phase.exchange_peer reply c
    (maskedSessionPhase_backs coin numberBits digest digestBits codecs.long codecs.back False nofun _)
    ((maskedSessionPhase_fits ..).mpr fit)).trans
      (maskedRunResponse_honest coin numberBits digest digestBits D commit constraints encode slot lagrange
        skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape c codecs fit)

/-- The masked endpoints preserve exactly the completeness of the
conversation. A verifier counts a refusal as a failed trial in both runs. -/
theorem exchange_masked_complete_iff (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : DecidedStatement D commit) (codecs : Codecs coin numberBits digest digestBits)
    (draws : List (MaskedTape E (constraints s) × MaskedSessionCoins E (constraints s)))
    (fits : ∀ d ∈ draws, d.2.Fit) (ε : Nat) :
    let phase := maskedSessionPhase coin numberBits digest digestBits (constraints s)
    Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a)
      (fun _ a t => phase.peer (maskedHonestReply coin numberBits digest digestBits D commit constraints
        encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a t)) id
      (fun p c _ => (phase.exchange p c).any fun m => maskedFlock D commit constraints lagrange skip
        pinned packing ω padding node leaf tauLeaf saltBits point low s m c)
      (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ ε) ↔
    MaskedConversationCompleteness coin numberBits digest digestBits D eval commit constraints encode slot
      lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s draws ε := by
  intro phase
  unfold MaskedConversationCompleteness Complete
  refine forall_congr' fun x => forall_congr' fun a => imp_congr_right fun _ => ?_
  apply iff_of_eq
  apply congrArg (fun n : Nat => n ≤ ε)
  refine hits_congr draws fun d mem => not_congr ?_
  dsimp only [id]
  rw [phase.exchange_peer _ d.2
    (maskedSessionPhase_backs coin numberBits digest digestBits codecs.long codecs.back False nofun _)
    ((maskedSessionPhase_fits ..).mpr (fits d mem))]
  exact (maskedVerdictAt_iff coin numberBits digest digestBits D commit constraints lagrange skip pinned packing
    ω padding node leaf tauLeaf saltBits point low s _ d.2 codecs (fits d mem)).symm

end run

end Constructions.FlockTyped
