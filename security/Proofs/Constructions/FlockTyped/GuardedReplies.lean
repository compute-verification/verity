module

public import Proofs.Constructions.FlockTyped.MaskedStops
public import Proofs.Constructions.FlockTyped.RingPrivacy

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

private theorem sends_append (a b : List Move) (j : ℕ) :
    sendCount ((a ++ b).take (a.length + j)) = sendCount a + sendCount (b.take j) := by
  rw [List.take_append, List.take_of_length_le (Nat.le_add_right _ _), Nat.add_sub_cancel_left,
    sendCount_append]

variable (S : Constraints) (bits : ℕ)
local notation "z" => Phase.turns (zerocheckPhase Codec.nothing bits S)
local notation "l" => Phase.turns (lincheckPhase Codec.nothing bits S)
local notation "lanes" => Phase.turns (lanesPhase Codec.nothing bits (lanesAt S.m 0))
local notation "front" => frontTurns S bits
local notation "hidden" => Phase.turns (hiddenOpeningPhase Codec.nothing bits Codec.nothing 0 S.m)
local notation "rep" => maskedRepetitionTurns S bits

private theorem rep_turns :
    rep = .send :: (front ++ (hidden ++ (innerPhase Codec.nothing bits Codec.nothing 0).turns)) := by
  rw [show rep = (Phase.append (.send (Format.fixed Codec.nothing 0)) (.append
    (frontPhase .nothing bits S) (.append (hiddenOpeningPhase .nothing bits .nothing 0 S.m)
      (innerPhase .nothing bits .nothing 0)))).turns from rfl]
  simp only [Phase.turns_append, Phase.turns_send, List.singleton_append, frontTurns]

/-- The rank test is at the final draw of lincheck. Counting the whole
lincheck suffices to bound every reply that precedes this test. -/
theorem sends_rank :
    sendCount ((rep).take (rankMove S bits)) ≤ 1 + sendCount (z) + sendCount (l) := by
  let next := (ringSwitchPhase Codec.nothing bits S).turns ++ (hidden ++
    (innerPhase Codec.nothing bits Codec.nothing 0).turns)
  have turns : rep = (.send :: (z ++ l)) ++ next := by
    simp only [rep_turns, frontTurns, frontPhase, Phase.turns_append, List.cons_append, List.append_assoc, next]
  rw [turns, List.take_append_of_le_length (by simp [rankMove])]
  have sub := List.take_prefix (rankMove S bits) (Move.send :: (z ++ l))
  apply le_trans (List.Sublist.countP_le sub.sublist (p := fun m => !m.isDraw))
  change sendCount (.send :: (z ++ l)) ≤ _
  rw [sendCount_send, sendCount_append]
  omega

theorem sends_pair :
    sendCount ((rep).take (pairMove S bits)) = 1 + sendCount (front) + (3 + sendCount (lanes)) := by
  rw [rep_turns, pairMove, show (front).length + (lanes).length + 7 =
    (front).length + ((lanes).length + 6) + 1 by omega, List.take_succ_cons, sendCount_send, sends_append]
  simp only [hiddenOpeningPhase, Phase.turns_via, Phase.turns_append, Phase.turns_send, Phase.turns_draw,
    List.nil_append, List.cons_append, List.take_succ_cons, sendCount_draw, sendCount_send, List.append_assoc]
  rw [sends_append]
  simp only [List.take_succ_cons, sendCount_send, sendCount_draw, List.take_zero]
  have : sendCount [] = 0 := rfl
  omega

theorem sends_beta :
    sendCount ((rep).take (betaMove S bits)) = 1 + sendCount (front) + sendCount (hidden) + 3 := by
  rw [rep_turns, betaMove, show (front).length + (hidden).length + 6 =
    (front).length + ((hidden).length + 5) + 1 by omega, List.take_succ_cons, sendCount_send, sends_append, sends_append]
  rw [show sendCount ((innerPhase Codec.nothing bits Codec.nothing 0).turns.take 5) = 3 from rfl]
  omega

variable {E D : Type} (coin : Codec E) (digest : Codec D) (width : ℕ)

/-- Before the pair check, the prover has sent the two sums but
neither the blinded word nor the start of the next level. -/
theorem hidden_before_pair (a b : HiddenResponse D E E)
    (v : a.value = b.value) (f : a.first = b.first) (ls : a.lanes = b.lanes)
    (h₀ : a.handOver.e0 = b.handOver.e0) (h₁ : a.handOver.e1 = b.handOver.e1) :
    let send := (hiddenOpeningPhase coin bits digest width S.m).messages
    (send a).take (3 + sendCount (lanes)) = (send b).take (3 + sendCount (lanes)) := by
  let p := lanesPhase coin bits (lanesAt S.m 0)
  let u := ((), fun i : Fin (lanesAt S.m 0 - 1) => b.lanes.getD i.val b.first)
  have len : (p.messages u).length = sendCount (lanes) :=
    p.length_messages u (by simp [p, phase])
  have trim (m : Message) (xs : List Message) :
      (p.messages u ++ m :: xs).take (sendCount (lanes) + 1) = p.messages u ++ [m] := by
    rw [List.take_append, List.take_of_length_le (by omega), len, Nat.add_sub_cancel_left]
    rfl
  simp only [p, u] at trim
  simp only [hiddenOpeningPhase, Phase.messages, List.nil_append, List.cons_append, v, f, ls, h₀, h₁,
    Nat.add_comm 3, List.take_succ_cons, trim]

private theorem take_after {α : Type} {n : ℕ} {a b u v : List α}
    (same : a = b) (rest : a.length < n → u.take (n - a.length) = v.take (n - a.length)) :
    (a ++ u).take n = (b ++ v).take n := by
  subst b
  rw [List.take_append, List.take_append]
  by_cases lt : a.length < n
  · rw [rest lt]
  · rw [Nat.sub_eq_zero_of_le (by omega : n ≤ a.length)]
    simp

/-- Exactly the components needed by the sending schedule. Fields after
a failed test can be arbitrary, including all the final openings. -/
structure GuardedReplies (passed : ℕ → Prop) (a b : MaskedResponse D E S) : Prop where
  pads : a.pads = b.pads
  zero : a.covered.zerocheck = b.covered.zerocheck
  lin : a.covered.lincheck = b.covered.lincheck
  ring : passed (rankMove S bits) → a.covered.ringSwitch = b.covered.ringSwitch
  value : a.covered.opening.value = b.covered.opening.value
  first : a.covered.opening.first = b.covered.opening.first
  lane : a.covered.opening.lanes = b.covered.opening.lanes
  e₀ : a.covered.opening.handOver.e0 = b.covered.opening.handOver.e0
  e₁ : a.covered.opening.handOver.e1 = b.covered.opening.handOver.e1
  opening : passed (pairMove S bits) → a.covered.opening = b.covered.opening
  c : a.inner.c = b.inner.c
  ρ : a.inner.ρ = b.inner.ρ
  σ : a.inner.σ = b.inner.σ
  sealed : a.inner.sealed = b.inner.sealed
  y : passed (betaMove S bits) → a.inner.y = b.inner.y

private theorem take_both {α : Type} {n : ℕ} {a b u v : List α}
    (len : a.length = b.length) (first : a.take n = b.take n)
    (rest : u.take (n - a.length) = v.take (n - a.length)) :
    (a ++ u).take n = (b ++ v).take n := by
  rw [List.take_append, List.take_append, first, rest, len]

theorem repetition_prefix {a b : MaskedResponse D E S}
    (ha : a.covered.opening.Shaped S.m) (hb : b.covered.opening.Shaped S.m)
    {n : ℕ} {passed : ℕ → Prop}
    (past : ∀ i < (rep).length, sendCount ((rep).take i) < n → passed i)
    (h : GuardedReplies S bits passed a b) :
    let send := (maskedRepetitionPhase coin bits digest width S).messages
    (send a).take n = (send b).take n := by
  let f := frontPhase coin bits S
  let pre := fun x : MaskedResponse D E S => (x.covered.zerocheck, x.covered.lincheck, x.covered.ringSwitch)
  let o := hiddenOpeningPhase coin bits digest width S.m
  let u := innerPhase coin bits digest width
  have lf (x : MaskedResponse D E S) : (f.messages (pre x)).length = sendCount (front) :=
    f.length_messages _ (front_shaped coin bits _)
  have lo (x : HiddenResponse D E E) (hx : x.Shaped S.m) : (o.messages x).length = sendCount (hidden) :=
    o.length_messages _ ((hiddenOpeningPhase_shaped ..).mpr hx)
  let msgs := fun x : MaskedResponse D E S => [(Format.fixed digest width).write x.pads] ++
    (f.messages (pre x) ++ (o.messages x.covered.opening ++ u.messages x.inner))
  change (msgs a).take n = (msgs b).take n
  unfold msgs
  apply take_after (by rw [h.pads])
  intro _
  simp only [List.length_singleton]
  refine take_both ((lf a).trans (lf b).symm) ?_ ?_
  · simp only [f, pre, frontPhase, Phase.messages, h.zero, h.lin]
    apply take_after rfl
    intro _
    apply take_after rfl
    intro more
    have shape := front_shaped coin bits (pre b)
    have lz : ((zerocheckPhase coin bits S).messages b.covered.zerocheck).length = sendCount (z) :=
      Phase.length_messages _ _ shape.1
    have ll : ((lincheckPhase coin bits S).messages b.covered.lincheck).length = sendCount (l) :=
      Phase.length_messages _ _ shape.2.1
    rw [h.ring (past _ (stopMoves_lt S bits).2.1 (by have := sends_rank S bits; omega))]
  rw [lf]
  refine take_both ((lo _ ha).trans (lo _ hb).symm) ?_ ?_
  · by_cases pass : passed (pairMove S bits)
    · rw [h.opening pass]
    · apply take_prefix _ (hidden_before_pair S bits coin digest width _ _ h.value h.first h.lane h.e₀ h.e₁)
      have bound := not_lt.mp (mt (past _ (stopMoves_lt S bits).2.2.1) pass)
      rw [sends_pair] at bound
      omega
  rw [lo _ ha]
  by_cases pass : passed (betaMove S bits)
  · simp only [u, innerPhase, Phase.messages, h.c, h.ρ, h.σ, h.sealed, h.y pass]
  · have bound := not_lt.mp (mt (past _ (stopMoves_lt S bits).2.2.2) pass)
    rw [sends_beta] at bound
    apply take_prefix (show n - 1 - sendCount (front) - sendCount (hidden) ≤ 3 by omega)
    simp only [u, innerPhase, Phase.messages, h.c, h.ρ, h.σ, h.sealed, List.nil_append,
      List.cons_append, List.take_succ_cons, List.take_zero]

variable [Field E] [DecidableEq E] (pinned : Fin 7 → E) (packing : Packing E) (sl : MaskSlot)
  (ch : MaskedSessionCoins E S)

local notation "sent" => sentBefore (maskedSessionTurns S bits) (ch.stopsAt pinned packing sl bits)
local notation "passedAt" => pastCheck pinned packing S sl ch bits

/-- No equality of the final openings is needed, even if every check passes. -/
theorem session_prefix {a b : MaskedSessionResponse D E S}
    (ha : a.first.covered.opening.Shaped S.m ∧ a.second.covered.opening.Shaped S.m)
    (hb : b.first.covered.opening.Shaped S.m ∧ b.second.covered.opening.Shaped S.m)
    (root : a.root = b.root)
    (first : GuardedReplies S bits (passedAt 0) a.first b.first)
    (second : GuardedReplies S bits (passedAt 1) a.second b.second)
    {n : ℕ} (live : n ≤ sent) (early : n ≤ 1 + 2 * sendCount (rep)) :
    (maskedSessionMessages coin bits digest width S a).take n =
      (maskedSessionMessages coin bits digest width S b).take n := by
  let p := maskedRepetitionPhase coin bits digest width S
  have len (x : MaskedResponse D E S) (h : x.covered.opening.Shaped S.m) :
      (p.messages x).length = sendCount (rep) := by
    apply Phase.length_messages
    simp only [p, maskedRepetitionPhase, innerPhase, Phase.Shaped, hiddenOpeningPhase_shaped, front_shaped,
      and_true, h]
  have pass (r : Fin 2) (i : ℕ) (hi : i < (rep).length)
      (lt : sendCount ((rep).take i) < n - 1 - r.val * sendCount (rep)) : passedAt r i := by
    have turns : maskedSessionTurns S bits =
        .send :: .draw (2 * (24 + S.blocksLog) * bits) :: (rep ++ (rep ++ [.send,.send])) := by
      rw [show maskedSessionTurns S bits = (twicePhase Codec.nothing bits Codec.nothing 0 S
        (maskedRepetitionPhase .nothing bits .nothing 0 S) (.maskedReply .nothing bits .nothing 0)).turns from rfl]
      simp only [twicePhase, Phase.turns_append, Phase.turns_send, Phase.turns_draw, List.singleton_append,
        maskedRepetitionTurns]
    unfold pastCheck
    dsimp only
    rw [turns]
    rw [turns] at live
    fin_cases r
    · simp only [zero_mul, Nat.add_zero, Nat.add_comm 2 i, List.take_succ_cons, sendCount_send,
        sendCount_draw, List.take_append_of_le_length hi.le] at lt ⊢
      omega
    · simp only [one_mul, show 2 + (rep).length + i = (rep).length + i + 2 by omega, List.take_succ_cons,
        sendCount_send, sendCount_draw, sends_append, List.take_append_of_le_length hi.le] at lt ⊢
      omega
  let msgs := fun x : MaskedSessionResponse D E S =>
    [(Format.fixedList digest width).write x.root] ++ (p.messages x.first ++ (p.messages x.second ++
      [ (Format.maskedReply coin bits digest width).write x.openings.1,
        (Format.maskedReply coin bits digest width).write x.openings.2 ]))
  change (msgs a).take n = (msgs b).take n
  unfold msgs
  apply take_after (by rw [root])
  intro _
  simp only [List.length_singleton]
  refine take_both ((len _ ha.1).trans (len _ hb.1).symm) ?_ ?_
  · exact repetition_prefix S bits coin digest width ha.1 hb.1 (by simpa using pass 0) first
  rw [len _ ha.1]
  refine take_both ((len _ ha.2).trans (len _ hb.2).symm) ?_ ?_
  · exact repetition_prefix S bits coin digest width ha.2 hb.2 (by simpa using pass 1) second
  rw [len _ ha.2, Nat.sub_eq_zero_of_le (by omega : n - 1 - sendCount (rep) ≤ sendCount (rep))]
  rfl

end Constructions.FlockTyped
