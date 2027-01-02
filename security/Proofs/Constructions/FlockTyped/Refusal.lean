module

public import Proofs.Constructions.FlockTyped.MaskedStops
public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.WireMaskedRoute

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds
/-- The two final openings follow both repetitions. -/
theorem masked_session_split (S : Constraints) (bits : ℕ) :
    ∃ ts, maskedSessionTurns S bits = ts ++ [.send, .send] ∧
      sendCount ts = 1 + 2 * sendCount (maskedRepetitionTurns S bits) ∧
      ts.length = 2 + (maskedRepetitionTurns S bits).length + (maskedRepetitionTurns S bits).length := by
  let rep := maskedRepetitionTurns S bits
  let ts : List Move := [.send, .draw (2 * (24 + S.blocksLog) * bits)] ++ rep ++ rep
  have turns : maskedSessionTurns S bits = ts ++ [.send,.send] := by
    rw [maskedSessionTurns_eq, List.append_assoc (_ ++ _) rep]
  have n : sendCount ts = 1 + 2 * sendCount rep := by
    simp only [ts, sendCount_append, sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl]
    omega
  have len : ts.length = 2 + rep.length + rep.length := by simp [ts]; omega
  exact ⟨ts, turns, n, len⟩

/-- A public refusal occurs within one of the repetitions. Neither final
opening can be visible on that branch. -/
theorem stops_before_openings {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [DecidableEq F]
    (pinned : Fin 7 → F) (packing : Packing F) (sl : MaskSlot) (bits : ℕ)
    {S : Constraints} (c : MaskedSessionCoins F S) (stop : c.stops packing pinned sl = true) :
    sentBefore (maskedSessionTurns S bits) (c.stopsAt pinned packing sl bits) ≤
      1 + 2 * sendCount (maskedRepetitionTurns S bits) := by
  obtain ⟨ts, turns, n, len⟩ := masked_session_split S bits
  have found : ∃ t < ts.length, c.stopsAt pinned packing sl bits t = true := by
    rw [stops_staged, Bool.or_eq_true] at stop
    rw [len]
    rcases stop with h | h
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl bits _ _ h
      exact ⟨2 + u, by omega, by simp [MaskedSessionCoins.stopsAt, hu]⟩
    · obtain ⟨u, lt, hu⟩ := MaskedCoins.stopsAt_of_stopsAfter pinned packing sl bits _ _ h
      exact ⟨2 + (maskedRepetitionTurns S bits).length + u, by omega, by simp [MaskedSessionCoins.stopsAt, hu]⟩
  obtain ⟨t, lt, h⟩ := found
  apply Nat.le_of_not_lt
  intro many
  have le : sendCount ((maskedSessionTurns S bits).take t) ≤ sendCount ts := by
    rw [turns, List.take_append_of_le_length lt.le]
    exact List.Sublist.countP_le (List.take_sublist _ _)
  have off := ((lt_sentBefore_iff ..).mp many).2 t (le.trans_eq n)
  exact Bool.noConfusion (h.symm.trans off)

namespace Deployed
open _root_.Flock (F128)

section delivery
open Phase
variable (S : Constraints)
local notation "repTurns" => maskedRepetitionTurns S 128
local notation "front" => frontTurns S 128
local notation "hidden" => Phase.turns (hiddenOpeningPhase Codec.nothing 128 Codec.nothing 0 (Constraints.m S))
local notation "inside" => Phase.turns (innerPhase Codec.nothing 128 Codec.nothing 0)
local notation "lanes" => Phase.turns (lanesPhase Codec.nothing 128 (lanesAt (Constraints.m S) 0))

private theorem rep_layout : repTurns = .send :: (front ++ (hidden ++ inside)) := by
  rw [show repTurns = (Phase.append (.send (Format.fixed Codec.nothing 0)) (.append
    (frontPhase .nothing 128 S) (.append (hiddenOpeningPhase .nothing 128 .nothing 0 S.m)
      (innerPhase .nothing 128 .nothing 0)))).turns from rfl]
  simp only [Phase.turns_append,turns_send,List.singleton_append,frontTurns]

private theorem rep_count : sendCount (repTurns) = maskedRepetitionCount S := by
  have h := congrArg List.length (masked_session_frames S 0)
  simp only [Phase.frames,List.length_map,Phase.length_readers] at h
  obtain ⟨ts,turns,count,-⟩ := masked_session_split S 128
  change sendCount (maskedSessionTurns S 128) = _ at h
  rw [turns,sendCount_append,count] at h
  dsimp +instances only [maskedFraming,id,inferInstance,Format.Framed.map,Format.Framed.pair,
    Format.Framed.one] at h
  simp only [List.length_append,List.length_cons,List.length_nil,
    show sendCount [.send,.send] = 2 from rfl] at h
  unfold maskedRepetitionCount
  omega

private theorem front_count : sendCount (front) = (Network.frontLengths S).length := by
  have h := congrArg List.length (front_frames S 0)
  simp only [Phase.frames,List.length_map,Phase.length_readers,front_tests] at h
  exact h

/-- At the last lincheck challenge the ring switch has sent no slices. -/
def beforeRank := 1 + ((Network.frontLengths S).length - S.claims)

private theorem rank_count : sendCount ((repTurns).take (rankMove S 128)) = beforeRank S := by
  have last : ∃ ts, (lincheckPhase Codec.nothing 128 S).turns = ts ++ [.draw 128] := by
    simp only [lincheckPhase,turns_via,Phase.turns_append,turns_draw,turns_send,← List.append_assoc]
    exact ⟨_,rfl⟩
  obtain ⟨ts,last⟩ := last
  have count := front_count S
  have slices : sendCount (ringSwitchPhase Codec.nothing 128 S).turns = S.claims := by
    simp only [ringSwitchPhase,turns_via,Phase.turns_append,sendCount_append,turns_draw,
      Phase.rounds,turns_each,turns_send,List.singleton_append,flatten_rounds,sendCount_rounds,
      sendCount_draw,show sendCount [] = 0 from rfl,Nat.add_zero]
  simp only [frontTurns,frontPhase,Phase.turns_append,last,sendCount_append,slices,
    sendCount_draw,show sendCount [] = 0 from rfl] at count
  let z := (zerocheckPhase Codec.nothing 128 S).turns
  have offset : rankMove S 128 = ((.send :: z) ++ ts).length := by
    simp only [rankMove,z,last,List.length_append,List.length_cons,List.length_nil]
    omega
  rw [rep_layout,offset]
  simp only [frontTurns,frontPhase,Phase.turns_append,last,List.append_assoc]
  rw [← List.cons_append,← List.append_assoc (.send :: z) ts, List.take_left]
  rw [sendCount_append,sendCount_send,beforeRank]
  unfold z
  omega

private theorem pair_count : sendCount ((repTurns).take (pairMove S 128)) = beforeBlinding S := by
  have start : ∃ t, hidden = [.draw ((S.m - 7) * 128),.send,.draw 128,.send] ++
      (lanes ++ (.send :: .draw (2*128) :: .draw (2*128) :: t)) := by
    simp only [hiddenOpeningPhase,turns_via,Phase.turns_append,turns_draw,turns_send,List.singleton_append]
    exact ⟨_,rfl⟩
  obtain ⟨t,start⟩ := start
  have n : sendCount (lanes) = lanesAt (Constraints.m S) 0 - 1 := by
    simp only [lanesPhase, Phase.rounds, turns_via, Phase.turns_append, turns_draw, turns_each, turns_send,
      List.singleton_append, flatten_rounds, sendCount_draw, sendCount_rounds]
  have offset : pairMove S 128 = ((.send :: front).length + (4 + ((lanes).length + 2))) := by
    simp only [pairMove,List.length_cons]
    omega
  rw [rep_layout,offset,start,← List.cons_append,List.take_length_add_append]
  erw [List.append_assoc,List.take_length_add_append (l₁ := [Move.draw ((S.m - 7) * 128),.send,.draw 128,.send])]
  rw [List.append_assoc,List.take_length_add_append]
  simp only [sendCount_append,sendCount_send,sendCount_draw,front_count,n,show sendCount [] = 0 from rfl,
    List.cons_append,List.take_succ_cons,List.take_zero,beforeBlinding]
  omega

private theorem beta_count :
    sendCount ((repTurns).take (betaMove S 128)) = maskedRepetitionCount S - 1 := by
  have offset : betaMove S 128 = (.send :: front).length + ((hidden).length + 5) := by
    simp only [betaMove,List.length_cons]
    omega
  rw [← rep_count,rep_layout,offset,← List.cons_append,List.take_length_add_append,List.take_length_add_append]
  simp only [sendCount_append,sendCount_send,show sendCount ((inside).take 5) = 3 from rfl,
    show sendCount (inside) = 4 from rfl]
  omega

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]
    (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)

/-- Check each challenge only when the next reply requires it.
The index is global and base is the number of replies already sent
when this repetition starts. -/
def release (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S) (base k : Nat) : Bool :=
  (decide (k < base + 1) || !(List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) &&
  (decide (k < base + beforeRank S) || maskRanked packing pinned S sl (earlier ++ [c])) &&
  (decide (k < base + beforeBlinding S) || independent c.pair) &&
  (decide (k < base + (maskedRepetitionCount S - 1)) || !decide (c.inner.β = 0))

/-- The cap, two repetitions, and two openings. No reply can follow
the second opening or the first public refusal. -/
def releaseReply (c : MaskedSessionCoins E S) (k : Nat) : Bool :=
  decide (k < 1 + 2 * maskedRepetitionCount S + 2) &&
    (release S pinned packing sl [] c.first 1 k &&
      release S pinned packing sl [c.first] c.second (1 + maskedRepetitionCount S) k)

private theorem check_at (n : Nat → Nat) (j k : Nat) (bad : Bool) :
    (∀ t, n t ≤ k → ((t == j) && bad) = false) ↔
      (decide (k < n j) || !bad) = true := by
  cases bad
  · simp
  · simp only [Bool.and_true,Bool.not_true,Bool.or_false,decide_eq_true_eq]
    exact ⟨fun h => Nat.lt_of_not_ge (fun le => by simpa using h j le),
      fun h t le => beq_eq_false_iff_ne.mpr (fun e => Nat.not_le.mpr h (e ▸ le))⟩

private theorem shifted (ts : List Move) (k start : Nat) (stop : Nat → Bool) :
    (∀ t, sendCount (ts.take t) ≤ k → (decide (start ≤ t) && stop (t - start)) = false) ↔
    (∀ j, sendCount (ts.take (start + j)) ≤ k → stop j = false) := by
  constructor
  · intro h j le
    simpa using h (start + j) le
  · intro h t le
    by_cases e : start ≤ t
    · obtain ⟨j,rfl⟩ := Nat.exists_eq_add_of_le e
      simpa using h j le
    · simp [e]

private theorem release_iff (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (before after : List Move) (k : Nat) :
    (∀ j, sendCount ((before ++ (repTurns ++ after)).take (before.length + j)) ≤ k →
      c.stopsAt pinned packing sl 128 earlier j = false) ↔
      release S pinned packing sl earlier c (sendCount before) k = true := by
  let n := fun j => sendCount ((before ++ (repTurns ++ after)).take (before.length + j))
  have atMove (j : Nat) (h : j < (repTurns).length) :
      n j = sendCount before + sendCount ((repTurns).take j) := by
    unfold n
    rw [List.take_length_add_append,List.take_append_of_le_length h.le,sendCount_append]
  obtain ⟨o,r,p,b⟩ := stopMoves_lt S 128
  have pad : sendCount ((repTurns).take 1) = 1 := by rw [rep_layout]; rfl
  change (∀ j, n j ≤ k → _) ↔ _
  simp only [MaskedCoins.stopsAt,Bool.or_eq_false_iff,imp_and,forall_and,check_at,
    atMove _ o,atMove _ r,atMove _ p,atMove _ b,pad,rank_count,pair_count,beta_count,release,
    Bool.not_not,Bool.and_eq_true]

theorem releaseReply_eq (c : MaskedSessionCoins E S) (k : Nat) :
    k < sentBefore (maskedSessionTurns S 128) (c.stopsAt pinned packing sl 128) ↔
      releaseReply S pinned packing sl c k = true := by
  let head : List Move := [.send,.draw (2 * (24 + S.blocksLog) * 128)]
  let tail : List Move := [.send,.send]
  have one := release_iff S pinned packing sl [] c.first head (repTurns ++ tail) k
  have two := release_iff S pinned packing sl [c.first] c.second (head ++ repTurns) tail k
  rw [List.append_assoc head] at two
  rw [List.length_append,sendCount_append,rep_count] at two
  have count : sendCount (maskedSessionTurns S 128) = 1 + 2 * maskedRepetitionCount S + 2 := by
    obtain ⟨_,split,count,_⟩ := masked_session_split S 128
    rw [split,sendCount_append,count,rep_count]
    rfl
  rw [lt_sentBefore_iff,releaseReply,Bool.and_eq_true,decide_eq_true_eq,← count]
  apply and_congr_right
  intro _
  simp only [MaskedSessionCoins.stopsAt,Bool.or_eq_false_iff,imp_and,forall_and,shifted,Bool.and_eq_true]
  rw [maskedSessionTurns_eq,List.append_assoc head]
  exact and_congr one two

end delivery

end Deployed
end Constructions.FlockTyped
