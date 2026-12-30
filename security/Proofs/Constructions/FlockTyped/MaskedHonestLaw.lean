import Proofs.Constructions.FlockTyped.MaskedStops
import Proofs.Constructions.FlockTyped.MaskedConversationLaw

/-! **The masked honest run** (`masked_honest_law`): at each turn the masked honest prover sends the masked
session's answer at the coins it completes from the draws so far, where it has not stopped; both are the coins drawn's
(`maskedSession_agrees`, `stopsAt_fixed`, at the mixed coins of `completeMaskedCoins_mixed`). So where the coins do not
stop it its run is the answer's messages and the draws woven, read back as the answer (`readMaskedSession_back`); where
they do, a message is missing (`chain_stop`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- The moves at their k-th message: those before it, and those after. -/
theorem exists_send : ∀ (ts : List Move) (k : Nat), k < sendCount ts →
    ∃ a b, ts = a ++ .send :: b ∧ sendCount a = k
  | [], _, h => by simp [sendCount] at h
  | .send :: ts, 0, _ => ⟨[], ts, rfl, rfl⟩
  | .send :: ts, k + 1, h => by
    rw [sendCount_send] at h
    obtain ⟨a, b, e, n⟩ := exists_send ts k (by omega)
    exact ⟨.send :: a, b, by rw [e]; rfl, by rw [sendCount_send, n]⟩
  | .draw bits :: ts, k, h => by
    rw [sendCount_draw] at h
    obtain ⟨a, b, e, n⟩ := exists_send ts k h
    exact ⟨.draw bits :: a, b, by rw [e]; rfl, by rw [sendCount_draw, n]⟩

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

omit [DecidableEq Digest] in
/-- **The masked honest run** (`MaskedHonestLaw`). -/
theorem masked_honest_law : MaskedHonestLaw coin numberBits digest digestBits D commit constraints encode slot lagrange skip
    pinned packing ω padding node leaf tauLeaf saltBits point low := by
  intro s a tape c codecs _ _ fit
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
    have ag : (msgs c'')[sendCount a']? = (msgs c)[sendCount a']? :=
      maskedSession_agrees coin numberBits digest digestBits lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low long back D commit constraints encode slot s a tape c'' c f'' fit (sendCount a') same
    show (if sendCount a' < sentBefore ts _ then _ else none) = _
    simp only [List.tail_cons, hs, cc']
    rw [List.getElem?_take, ag]
    by_cases lt : sendCount a' < n
    · rw [ite_eq_left lt, ite_eq_left ((sentBefore_agrees ts (fun t h => MaskedSessionCoins.stopsAt_fixed coin numberBits long back
        pinned packing (slot s) c'' c f'' fit t h) _ same).mpr lt)]
    · rw [ite_eq_right lt, ite_eq_right (mt (sentBefore_agrees ts (fun t h => MaskedSessionCoins.stopsAt_fixed coin numberBits long
        back pinned packing (slot s) c'' c f'' fit t h) _ same).mp lt)]
  have sized := fun a' b' bits (e : ts = a' ++ .draw bits :: b') => widths_at widths a' b' bits e
  unfold maskedRunResponse
  rw [σ]
  by_cases st : c.stops packing pinned (slot s) = true
  · rw [ite_eq_left st]
    obtain ⟨t, lt, ht⟩ := (stopsAt_iff pinned packing (slot s) numberBits c).mpr st
    have cut : n < sendCount ts := sentBefore_lt ts _ t lt ht (by
      rw [show ts = ([.send, .draw (2 * (24 + (constraints s).blocksLog) * numberBits)] ++
          maskedRepetitionTurns (constraints s) numberBits ++ maskedRepetitionTurns (constraints s) numberBits ++ [.send]) ++
            [.send] by simp [ts, maskedSessionTurns]]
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
    have free : ∀ t < ts.length, c.stopsAt pinned packing (slot s) numberBits t = false := fun t h => by
      by_contra ne
      exact st ((stopsAt_iff pinned packing (slot s) numberBits c).mp ⟨t, h, by simpa using ne⟩)
    have all : n = sendCount ts := sentBefore_none ts _ free
    have answer' : ∀ a' b', ts = a' ++ .send :: b' → F (sendCount a') ([] :: weave a' (msgs c) ds) =
        (msgs c)[sendCount a']? := fun a' b' e => by
      rw [answer a' b' e, List.take_of_length_le (by omega)]
    have run := (chain_weave F ts (msgs c) ds hm.ge hd.ge answer' sized ts [] [] rfl (by simp [said, weave])
      (by simp [delivered]; rfl)).1
    have run' : chainMessages ts (Strategy.turns F) ds = (weave ts (msgs c) ds).map some := run
    rw [run', mapM_map_some, Option.bind_some, split_weave _ _ _ hm hd]
    exact readMaskedSession_back coin numberBits digest digestBits long back codecs.longDigest codecs.backDigest _ _
      (maskedRepetitionResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low _ _ _ _
        _ _ _ fit.1)
      (maskedRepetitionResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low _ _ _ _
        _ _ _ fit.2)

end run

end Constructions.FlockTyped
