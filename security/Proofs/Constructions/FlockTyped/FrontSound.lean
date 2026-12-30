import Proofs.Constructions.FlockTyped.FrontCount
import Proofs.Constructions.FlockTyped.ConversationLaw
import Proofs.Constructions.FlockTyped.CausalTurns
import Proofs.Constructions.FlockTyped.SessionCausal

/-! The front's soundness at any prover's run of the conversation (`front_sound`, the skeleton's `FrontSound`): each of
repetition w's front messages, read from its move, is a function of the coins drawn before it (`frontOf`, `Causal` by
the order law `part_of_coinsBefore`), and is the value a response that reads was read from there (`front_response`);
so a run reached with the front's checks holding is one of `front_cover`'s events at those functions, which
`front_count` counts. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## The coins before a front move -/

section order
variable {E : Type} (coin : Codec E) (numberBits : Nat)
local notation "num" => Format.number coin numberBits

theorem fin2 (w : Fin 2) : w = 0 ∨ w = 1 := by fin_cases w <;> simp

theorem put_points {S : Constraints} (c : SessionCoins E S) (w : Fin 2) (rc : RepetitionCoins E S) :
    (c.put w rc).points = c.points := by
  unfold SessionCoins.put; split <;> rfl

theorem put_first {S : Constraints} (c : SessionCoins E S) (w : Fin 2) (rc : RepetitionCoins E S) (h : w = 1) :
    (c.put w rc).first = c.first := by
  subst h; rfl

theorem put_rep {S : Constraints} (c : SessionCoins E S) (w : Fin 2) (rc : RepetitionCoins E S) :
    (c.put w rc).rep w = rc := by
  fin_cases w <;> rfl

theorem sessionDraws_eq {S : Constraints} (c : SessionCoins E S) : sessionDraws coin numberBits c =
    (Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points :: (frontDraws coin numberBits c.first ++
      (openingDraws coin numberBits c.first.opening ++ (frontDraws coin numberBits c.second ++
        openingDraws coin numberBits c.second.opening))) := by
  simp [sessionDraws, repetitionDraws]

/-- Repetition w's front among the session's turns: after the cap, the link points and the repetitions before. -/
theorem session_front (S : Constraints) (w : Fin 2) : ∃ P Q : List Move,
    sessionTurns S numberBits = P ++ (frontTurns S numberBits ++ Q) ∧ P.length = repetitionMove S numberBits w ∧
      sendsIn P P.length = 1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length ∧
      drawCount P = 1 + w.val * drawCount (repetitionTurns S numberBits) := by
  fin_cases w
  · refine ⟨[.send, .draw (2 * (24 + S.blocksLog) * numberBits)],
      openingTurns S.m numberBits ++ repetitionTurns S numberBits ++ [.send, .send], ?_, ?_, ?_, ?_⟩
    · simp [sessionTurns, repetitionTurns]
    · simp [repetitionMove]
    · simp [sendsIn, Move.isDraw]
    · simp [drawCount, Move.isDraw]
  · refine ⟨[.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits,
      openingTurns S.m numberBits ++ [.send, .send], ?_, ?_, ?_, ?_⟩
    · simp [sessionTurns, repetitionTurns]
    · simp [repetitionMove]; omega
    · simp [sendsIn, Move.isDraw]; omega
    · simp [drawCount, Move.isDraw, List.countP_cons]; omega

/-- **A front move of the session**: where the front is X then a message of the prover's, repetition w's move after X
    is the prover's, its message after the cap, the repetitions before and X's, its draws theirs. -/
theorem session_move (S : Constraints) (w : Fin 2) (X Y : List Move) (shape : frontTurns S numberBits = X ++ .send :: Y) :
    let ts := sessionTurns S numberBits
    ts[repetitionMove S numberBits w + X.length]? = some .send ∧
      sendsIn ts (repetitionMove S numberBits w + X.length) =
        1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length + sendsIn X X.length ∧
      drawsIn ts (repetitionMove S numberBits w + X.length + 1) =
        1 + w.val * drawCount (repetitionTurns S numberBits) + drawCount X := by
  obtain ⟨P, Q, eq, len, sends, draws⟩ := session_front numberBits S w
  have whole : sessionTurns S numberBits = (P ++ X) ++ .send :: (Y ++ Q) := by rw [eq, shape]; simp
  obtain ⟨a, b, c⟩ := send_after (P ++ X) (Y ++ Q)
  have hT : repetitionMove S numberBits w + X.length = (P ++ X).length := by simp [len]
  refine ⟨by rw [hT, whole]; exact a, ?_, ?_⟩
  · rw [hT, whole, b, ← sends]; simp only [sendsIn, List.take_length, List.countP_append]
  · rw [hT, whole, c, ← draws, drawCount_append]

/-- **The coins before a front move** are the link points, the repetitions' before and the front's before the move:
    two coins that agree on those agree before it. Of the draws: at w = 1 the first repetition's opening coins have the
    schedule's lengths. -/
theorem front_coinsBefore (S : Constraints) (w : Fin 2) (X Y : List Move)
    (shape : frontTurns S numberBits = X ++ .send :: Y) (c c' : SessionCoins E S) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (same : (frontDraws coin numberBits (c.rep w)).take (drawCount X) =
      (frontDraws coin numberBits (c'.rep w)).take (drawCount X)) :
    coinsBefore coin numberBits c (repetitionMove S numberBits w + X.length + 1) =
      coinsBefore coin numberBits c' (repetitionMove S numberBits w + X.length + 1) := by
  obtain ⟨-, -, draws⟩ := session_move numberBits S w X Y shape
  have le : drawCount X ≤ drawCount (frontTurns S numberBits) := by rw [shape, drawCount_append]; omega
  have lenF := fun rc => length_frontDraws coin numberBits S rc numberBits
  unfold coinsBefore
  rw [draws, sessionDraws_eq, sessionDraws_eq, pts]
  rcases fin2 w with rfl | rfl
  · have same : (frontDraws coin numberBits c.first).take (drawCount X) =
        (frontDraws coin numberBits c'.first).take (drawCount X) := by simpa [SessionCoins.rep] using same
    rw [show 1 + (0 : Fin 2).val * drawCount (repetitionTurns S numberBits) + drawCount X = drawCount X + 1 by simp; omega,
      List.take_succ_cons, List.take_succ_cons, List.take_append_of_le_length (by rw [lenF]; exact le),
      List.take_append_of_le_length (by rw [lenF]; exact le), same]
  · have same : (frontDraws coin numberBits c.second).take (drawCount X) =
        (frontDraws coin numberBits c'.second).take (drawCount X) := by simpa [SessionCoins.rep] using same
    rw [← first rfl, drawCount_repetition coin numberBits S numberBits c.first (fit rfl), repetitionDraws,
      show 1 + (1 : Fin 2).val * (frontDraws coin numberBits c.first ++ openingDraws coin numberBits c.first.opening).length +
        drawCount X = ((frontDraws coin numberBits c.first).length + ((openingDraws coin numberBits c.first.opening).length +
          drawCount X)) + 1 by simp; omega,
      List.take_succ_cons, List.take_succ_cons, List.take_length_add_append, List.take_length_add_append,
      List.take_length_add_append, List.take_length_add_append, List.take_append_of_le_length (by rw [lenF]; exact le),
      List.take_append_of_le_length (by rw [lenF]; exact le), same]

end order

/-! ## The front's draws before each of its messages -/

section draws
variable {E : Type} (coin : Codec E) (numberBits : Nat)
local notation "num" => Format.number coin numberBits


variable {S : Constraints} (rc rc' : RepetitionCoins E S)

theorem frontDraws_outer (h : rc.zerocheck.outer = rc'.zerocheck.outer) :
    (frontDraws coin numberBits rc).take 1 = (frontDraws coin numberBits rc').take 1 := by
  simp [frontDraws, frontPhase, phase, h]

/-- The front's draws before zerocheck round i (a and b at i = S.m - 6). -/
theorem frontDraws_zerocheck (i : Nat) (hi : i ≤ S.m - 6) (ho : rc.zerocheck.outer = rc'.zerocheck.outer)
    (hz : rc.zerocheck.z = rc'.zerocheck.z) (hρ : ∀ j : Fin (S.m - 6), j.val < i → rc.zerocheck.ρ j = rc'.zerocheck.ρ j) :
    (frontDraws coin numberBits rc).take (2 + i) = (frontDraws coin numberBits rc').take (2 + i) := by
  obtain ⟨T, hT⟩ : ∃ T, frontDraws coin numberBits rc = [(Format.vector num (S.m - 13)).write rc.zerocheck.outer,
      (num).write rc.zerocheck.z] ++ (List.ofFn (fun i => (num).write (rc.zerocheck.ρ i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase]; rfl⟩
  obtain ⟨T', hT'⟩ : ∃ T, frontDraws coin numberBits rc' = [(Format.vector num (S.m - 13)).write rc.zerocheck.outer,
      (num).write rc.zerocheck.z] ++ (List.ofFn (fun i => (num).write (rc'.zerocheck.ρ i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase, ho, hz]; rfl⟩
  rw [hT, hT']
  exact take_block [(Format.vector num (S.m - 13)).write rc.zerocheck.outer, (num).write rc.zerocheck.z] _ _ _ _ i
    (by simpa using hi) (by simpa using hi)
    (take_ofFn_congr (fun i => (num).write (rc.zerocheck.ρ i)) (fun i => (num).write (rc'.zerocheck.ρ i)) i
      fun j hj => by rw [hρ j hj])

/-- The front's draws before lincheck round i (its row at i = S.kLog - 6). -/
theorem frontDraws_lincheck (i : Nat) (hi : i ≤ S.kLog - 6) (hz : rc.zerocheck = rc'.zerocheck)
    (hα : rc.lincheck.α = rc'.lincheck.α) (hβ : rc.lincheck.β = rc'.lincheck.β)
    (hr : ∀ j : Fin (S.kLog - 6), j.val < i → rc.lincheck.rounds j = rc'.lincheck.rounds j) :
    (frontDraws coin numberBits rc).take (4 + (S.m - 6) + i) =
      (frontDraws coin numberBits rc').take (4 + (S.m - 6) + i) := by
  let A := [(Format.vector num (S.m - 13)).write rc.zerocheck.outer, (num).write rc.zerocheck.z] ++
    (List.ofFn (fun i => (num).write (rc.zerocheck.ρ i)) ++ [(num).write rc.lincheck.α, (num).write rc.lincheck.β])
  obtain ⟨T, hT⟩ : ∃ T, frontDraws coin numberBits rc = A ++
      (List.ofFn (fun i => (num).write (rc.lincheck.rounds i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase, A]; rfl⟩
  obtain ⟨T', hT'⟩ : ∃ T, frontDraws coin numberBits rc' = A ++
      (List.ofFn (fun i => (num).write (rc'.lincheck.rounds i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase, A, hz, hα, hβ]; rfl⟩
  rw [hT, hT', show 4 + (S.m - 6) + i = A.length + i by simp [A]; omega]
  exact take_block _ _ _ _ _ i (by simpa using hi) (by simpa using hi)
    (take_ofFn_congr (fun i => (num).write (rc.lincheck.rounds i)) (fun i => (num).write (rc'.lincheck.rounds i)) i
      fun j hj => by rw [hr j hj])

/-- The front's draws before the ring switch's claim k. -/
theorem frontDraws_ringSwitch (k : Nat) (hk : k ≤ S.claims) (hz : rc.zerocheck = rc'.zerocheck)
    (hα : rc.lincheck.α = rc'.lincheck.α) (hβ : rc.lincheck.β = rc'.lincheck.β)
    (hr : rc.lincheck.rounds = rc'.lincheck.rounds) (hl : rc.lincheck.last = rc'.lincheck.last)
    (hp : ∀ j : Fin S.claims, j.val < k → rc.ringSwitch.points j = rc'.ringSwitch.points j) :
    (frontDraws coin numberBits rc).take (5 + (S.m - 6) + (S.kLog - 6) + k) =
      (frontDraws coin numberBits rc').take (5 + (S.m - 6) + (S.kLog - 6) + k) := by
  let A := [(Format.vector num (S.m - 13)).write rc.zerocheck.outer, (num).write rc.zerocheck.z] ++
    (List.ofFn (fun i => (num).write (rc.zerocheck.ρ i)) ++ ([(num).write rc.lincheck.α, (num).write rc.lincheck.β] ++
      (List.ofFn (fun i => (num).write (rc.lincheck.rounds i)) ++ [(num).write rc.lincheck.last])))
  obtain ⟨T, hT⟩ : ∃ T, frontDraws coin numberBits rc = A ++
      (List.ofFn (fun i => (Format.vector num 7).write (rc.ringSwitch.points i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase, A]; rfl⟩
  obtain ⟨T', hT'⟩ : ∃ T, frontDraws coin numberBits rc' = A ++
      (List.ofFn (fun i => (Format.vector num 7).write (rc'.ringSwitch.points i)) ++ T) :=
    ⟨_, by simp only [frontDraws, frontPhase, phase, A, hz, hα, hβ, hr, hl]; rfl⟩
  rw [hT, hT', show 5 + (S.m - 6) + (S.kLog - 6) + k = A.length + k by simp [A]; omega]
  exact take_block _ _ _ _ _ k (by simpa using hk) (by simpa using hk)
    (take_ofFn_congr (fun i => (Format.vector num 7).write (rc.ringSwitch.points i))
      (fun i => (Format.vector num 7).write (rc'.ringSwitch.points i)) k fun j hj => by rw [hp j hj])

end draws

/-! ## The front read back from the prover's messages -/

section parse
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits

/-- **Where the front's values are read**: each from its message, one a message, in the order `readFront` reads them. -/
theorem readFront_reads (S : Constraints) (ms rest : List Message)
    (r : ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S)
    (h : readFront coin numberBits S ms = some (r, rest)) :
    (ms[0]?).bind ((Format.vector num 64).pair (Format.vector num 64)).codec.decode = some (r.1.rowAB, r.1.rowC) ∧
    (∀ i : Fin (S.m - 6), (ms[1 + i.val]?).bind ((num).pair num).codec.decode = some (r.1.rounds i)) ∧
    (ms[1 + (S.m - 6)]?).bind ((num).pair num).codec.decode = some (r.1.a, r.1.b) ∧
    (∀ i : Fin (S.kLog - 6), (ms[2 + (S.m - 6) + i.val]?).bind ((num).pair num).codec.decode = some (r.2.1.rounds i)) ∧
    (ms[2 + (S.m - 6) + (S.kLog - 6)]?).bind (Format.vector num 64).codec.decode = some r.2.1.row ∧
    (∀ k : Fin S.claims, (ms[3 + (S.m - 6) + (S.kLog - 6) + k.val]?).bind (Format.vector num 128).codec.decode =
      some (r.2.2.slices k)) := by
  have after : ∀ {X : Type 1} {n : Nat} (f : Fin n → X) (t : List X) k, (List.ofFn f ++ t)[n + k]? = t[k]? :=
    fun f t k => by simp [List.getElem?_append_right]
  have at_ := fun k {X : Type} (f : Format X) x => (frontPhase coin numberBits S).reads_at h k ⟨f, x⟩
  simp only [phase] at at_
  refine ⟨at_ _ _ _ rfl, fun i => ?_, ?_, fun i => ?_, ?_, fun k => ?_⟩
  · rw [Nat.add_comm]; exact at_ _ ((num).pair num) _ (by simp [List.getElem?_append])
  · rw [Nat.add_comm]; exact at_ _ ((num).pair num) _ (after _ _ 0)
  · rw [show 2 + (S.m - 6) + i.val = S.m - 6 + (i + 1) + 1 by omega]
    exact at_ _ ((num).pair num) _ ((after ..).trans (by simp [List.getElem?_append]))
  · rw [show 2 + (S.m - 6) + (S.kLog - 6) = S.m - 6 + (S.kLog - 6 + 0 + 1) + 1 by omega]
    exact at_ _ (Format.vector num 64) _ ((after ..).trans (List.getElem?_cons_succ.trans (after _ _ 0)))
  · rw [show 3 + (S.m - 6) + (S.kLog - 6) + k.val = S.m - 6 + (S.kLog - 6 + (k + 1) + 1) + 1 by omega]
    exact at_ _ (Format.vector num 128) _ ((after ..).trans ((after ..).trans (by simp)))

theorem takes_readOpening (m : Nat) :
    ∃ N, Takes (readOpening coin numberBits digest digestBits m : Replies (OpeningResponse Digest E)) N := by
  obtain ⟨F, hF⟩ := takes_mapM (readFold coin numberBits digest digestBits m) (fun l => by
    apply Exists.intro
    unfold readFold
    repeat takes_step) (List.range (levelsAt m - 1))
  apply Exists.intro
  unfold readOpening
  repeat (first | exact hF | takes_step)

theorem takes_readRepetition (S : Constraints) :
    ∃ N, Takes (readRepetition coin numberBits digest digestBits S : Replies (RepetitionResponse Digest E E S)) N := by
  obtain ⟨K, hK⟩ := takes_readOpening coin numberBits digest digestBits (Digest := Digest) S.m
  apply Exists.intro
  unfold readRepetition
  apply takes_bind (frontPhase coin numberBits S).takes
  · intro x
    rcases x with ⟨_, _, _⟩
    exact takes_bind hK fun _ => takes_pure _

theorem readRepetition_front (S : Constraints) (ms rest : List Message) (r : RepetitionResponse Digest E E S)
    (h : readRepetition coin numberBits digest digestBits S ms = some (r, rest)) :
    ∃ rest', readFront coin numberBits S ms = some ((r.zerocheck, r.lincheck, r.ringSwitch), rest') := by
  unfold readRepetition at h
  obtain ⟨⟨z, l, rs⟩, ms', e₁, h₁⟩ := bind_reads h
  dsimp only at h₁
  obtain ⟨op, ms'', e₂, h₂⟩ := bind_reads h₁
  obtain ⟨rfl, -⟩ := pure_reads h₂
  exact ⟨ms', e₁⟩

/-- **Where repetition w is read**: past the cap and the repetitions before, each of their messages one. -/
theorem readSession_rep (S : Constraints) (sends : List Message) (m : SessionResponse Digest E E S)
    (h : (readSession coin numberBits digest digestBits S).all sends = some m)
    (len : sends.length = sendsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length) (w : Fin 2) :
    ∃ rest, readRepetition coin numberBits digest digestBits S
      (sends.drop (1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length)) =
        some (m.rep w, rest) := by
  unfold Replies.all at h
  obtain ⟨⟨m', rest⟩, e⟩ : ∃ p, readSession coin numberBits digest digestBits S sends = some p := by
    cases e : readSession coin numberBits digest digestBits S sends with
    | none => rw [e] at h; simp at h
    | some p => exact ⟨p, rfl⟩
  rw [e] at h
  obtain rfl : rest = [] := by cases rest <;> simp_all
  obtain rfl : m' = m := by simpa using h
  unfold readSession at e
  obtain ⟨root, s₁, e₁, h₁⟩ := bind_reads e
  obtain ⟨first, s₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨second, s₃, e₃, h₃⟩ := bind_reads h₂
  obtain ⟨o₁, s₄, e₄, h₄⟩ := bind_reads h₃
  obtain ⟨o₂, s₅, e₅, h₅⟩ := bind_reads h₄
  obtain ⟨hm, rfl⟩ := pure_reads h₅
  subst hm
  obtain ⟨N, hN⟩ := takes_readRepetition coin numberBits digest digestBits (Digest := Digest) (E := E) S
  obtain ⟨rfl, -⟩ := next_drop (p := 0) (by simpa using e₁)
  obtain ⟨l₂, rfl⟩ := hN _ _ _ e₂
  obtain ⟨l₃, rfl⟩ := hN _ _ _ e₃
  obtain ⟨m₄, h₄', -⟩ := next_reads e₄
  obtain ⟨m₅, rfl, -⟩ := next_reads e₅
  have count : sendsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length =
      1 + 2 * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length + 2 := by
    simp only [sendsIn, List.take_length, sessionTurns, List.countP_append]
    simp [Move.isDraw]; omega
  have l₄ := congrArg List.length h₄'
  simp only [List.length_drop, List.length_cons, List.length_nil] at l₂ l₃ l₄
  have hNR : N = sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length := by omega
  subst hNR
  rcases fin2 w with rfl | rfl
  · exact ⟨_, by simpa [SessionResponse.rep] using e₂⟩
  · exact ⟨_, by simpa [SessionResponse.rep, List.drop_drop, Nat.add_comm] using e₃⟩

/-- **Where repetition w's front is read**: past the cap and the repetitions before, each of their messages one. -/
theorem readSession_front (S : Constraints) (sends : List Message) (m : SessionResponse Digest E E S)
    (h : (readSession coin numberBits digest digestBits S).all sends = some m)
    (len : sends.length = sendsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length) (w : Fin 2) :
    ∃ rest, readFront coin numberBits S
      (sends.drop (1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length)) =
        some (((m.rep w).zerocheck, (m.rep w).lincheck, (m.rep w).ringSwitch), rest) := by
  obtain ⟨rest, e⟩ := readSession_rep coin numberBits digest digestBits S sends m h len w
  exact readRepetition_front coin numberBits digest digestBits S _ _ _ e

end parse

/-! ## The front of any prover's run -/

/-- Move T's message of a run, read by f; dflt where it is missing or does not read. -/
def readAt {X : Type} (f : Format X) (dflt : X) (T : Nat) (ms : List (Option Message)) : X :=
  (((ms[T]?).join).bind f.codec.decode).getD dflt

theorem readAt_take {X : Type} (f : Format X) (dflt : X) (T : Nat) (ms : List (Option Message)) :
    readAt f dflt T (ms.take (T + 1)) = readAt f dflt T ms := by
  simp [readAt, List.getElem?_take_of_lt]

/-- The front's moves before its prover's messages: the outer coins; the zerocheck to round i; the lincheck to round i;
    the ring switch to claim k. -/
def rowsBefore (S : Constraints) (bits : Nat) : List Move := [.draw ((S.m - 13) * bits)]
def zerocheckBefore (S : Constraints) (bits i : Nat) : List Move :=
  [.draw ((S.m - 13) * bits), .send, .draw bits] ++ rounds i bits
def lincheckBefore (S : Constraints) (bits i : Nat) : List Move :=
  zerocheckBefore S bits (S.m - 6) ++ [.send, .draw bits, .draw bits] ++ rounds i bits
def ringSwitchBefore (S : Constraints) (bits k : Nat) : List Move :=
  lincheckBefore S bits (S.kLog - 6) ++ [.send, .draw bits] ++ rounds k (7 * bits)

section shapes
variable (S : Constraints) (bits : Nat)

theorem shape_rows : ∃ Y, frontTurns S bits = rowsBefore S bits ++ .send :: Y := ⟨_, rfl⟩

theorem shape_zerocheck (i : Nat) (hi : i ≤ S.m - 6) : ∃ Y, frontTurns S bits = zerocheckBefore S bits i ++ .send :: Y := by
  rcases Nat.lt_or_eq_of_le hi with h | rfl
  · apply Exists.intro
    simp only [frontTurns, frontPhase, phase]
    rw [rounds_split bits _ i h, zerocheckBefore]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    rfl
  · apply Exists.intro
    simp only [frontTurns, frontPhase, phase]
    rw [zerocheckBefore]
    simp only [List.cons_append, List.nil_append]
    rfl

theorem shape_lincheck (i : Nat) (hi : i ≤ S.kLog - 6) : ∃ Y, frontTurns S bits = lincheckBefore S bits i ++ .send :: Y := by
  rcases Nat.lt_or_eq_of_le hi with h | rfl
  · apply Exists.intro
    simp only [frontTurns, frontPhase, phase]
    rw [rounds_split bits _ i h, lincheckBefore, zerocheckBefore]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    rfl
  · apply Exists.intro
    simp only [frontTurns, frontPhase, phase]
    rw [lincheckBefore, zerocheckBefore]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    rfl

theorem shape_ringSwitch (k : Nat) (hk : k < S.claims) :
    ∃ Y, frontTurns S bits = ringSwitchBefore S bits k ++ .send :: Y := by
  apply Exists.intro
  simp only [frontTurns, frontPhase, phase]
  rw [rounds_split (7 * bits) _ k hk, ringSwitchBefore, lincheckBefore, zerocheckBefore]
  simp only [List.append_assoc, List.cons_append, List.nil_append]
  rfl

theorem counts_zerocheck (i : Nat) : (zerocheckBefore S bits i).length = 3 + 2 * i ∧
    sendsIn (zerocheckBefore S bits i) (zerocheckBefore S bits i).length = 1 + i ∧
    drawCount (zerocheckBefore S bits i) = 2 + i := by
  have : (rounds i bits).countP (fun t => !t.isDraw) = i := sendCount_rounds i bits
  refine ⟨?_, ?_, ?_⟩
  · simp [zerocheckBefore, length_rounds]; omega
  · simp only [zerocheckBefore, sendsIn, List.take_length, List.countP_append, this]; simp [Move.isDraw]
  · simp only [zerocheckBefore, drawCount_append, drawCount_rounds]; simp [drawCount, Move.isDraw, List.countP_cons]

theorem counts_lincheck (i : Nat) : (lincheckBefore S bits i).length = 6 + 2 * (S.m - 6) + 2 * i ∧
    sendsIn (lincheckBefore S bits i) (lincheckBefore S bits i).length = 2 + (S.m - 6) + i ∧
    drawCount (lincheckBefore S bits i) = 4 + (S.m - 6) + i := by
  obtain ⟨l, s', d⟩ := counts_zerocheck S bits (S.m - 6)
  have : (rounds i bits).countP (fun t => !t.isDraw) = i := sendCount_rounds i bits
  simp only [sendsIn, List.take_length] at s'
  refine ⟨?_, ?_, ?_⟩
  · simp [lincheckBefore, length_rounds, l]; omega
  · simp only [lincheckBefore, sendsIn, List.take_length, List.countP_append, this, s']; simp [Move.isDraw]; omega
  · simp only [lincheckBefore, drawCount_append, drawCount_rounds, d]; simp [drawCount, Move.isDraw, List.countP_cons]; omega

theorem counts_ringSwitch (k : Nat) :
    (ringSwitchBefore S bits k).length = 8 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 2 * k ∧
    sendsIn (ringSwitchBefore S bits k) (ringSwitchBefore S bits k).length = 3 + (S.m - 6) + (S.kLog - 6) + k ∧
    drawCount (ringSwitchBefore S bits k) = 5 + (S.m - 6) + (S.kLog - 6) + k := by
  obtain ⟨l, s', d⟩ := counts_lincheck S bits (S.kLog - 6)
  have : (rounds k (7 * bits)).countP (fun t => !t.isDraw) = k := sendCount_rounds k (7 * bits)
  simp only [sendsIn, List.take_length] at s'
  refine ⟨?_, ?_, ?_⟩
  · simp [ringSwitchBefore, length_rounds, l]; omega
  · simp only [ringSwitchBefore, sendsIn, List.take_length, List.countP_append, this, s']; simp [Move.isDraw]; omega
  · simp only [ringSwitchBefore, drawCount_append, drawCount_rounds, d]; simp [drawCount, Move.isDraw, List.countP_cons]; omega

end shapes

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
local notation "num" => Format.number coin numberBits
local notation "ts" => sessionTurns (constraints s) numberBits
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)


variable (w : Fin 2) (c₀ : SessionCoins E (constraints s))

omit [Field E] in
/-- **The order at a front move**: two coins agreeing before repetition w, and on the front's draws before the move,
    give the same message there. Of the draws: at w = 1 the first repetition's opening coins have the schedule's lengths. -/
theorem front_order {X : Type} (f : Format X) (dflt : X) (Xs Ys : List Move)
    (shape : frontTurns (constraints s) numberBits = Xs ++ .send :: Ys) (T : Nat) (hT : T = repetitionMove (constraints s) numberBits w + Xs.length)
    (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s))
    (same : (frontDraws coin numberBits (c.rep w)).take (drawCount Xs) =
      (frontDraws coin numberBits (c'.rep w)).take (drawCount Xs)) :
    readAt f dflt T (run c) = readAt f dflt T (run c') := by
  subst hT
  have := part_of_coinsBefore coin numberBits (constraints s) σ (fun l => some (readAt f dflt (repetitionMove (constraints s) numberBits w + Xs.length) l))
    c c' _ (front_coinsBefore coin numberBits (constraints s) w Xs Ys shape c c' pts first fit same)
  simpa only [readAt_take, Option.some.injEq] using this

/-- σ's messages at c₀ with repetition w's coins the front draw t's. -/
def frontRun (t : FrontDraw E (constraints s)) : List (Option Message) :=
  run (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t))

/-- Two front draws agreeing before a front move give the same message there. -/
theorem frontRun_order (fit : w = 1 → c₀.first.opening.Fit (constraints s)) {X : Type} (f : Format X) (dflt : X)
    (Xs Ys : List Move) (shape : frontTurns (constraints s) numberBits = Xs ++ .send :: Ys) (T : Nat)
    (hT : T = repetitionMove (constraints s) numberBits w + Xs.length) (t t' : FrontDraw E (constraints s))
    (same : (frontDraws coin numberBits (frontCoins (zeroOpeningCoins (constraints s).m) t)).take (drawCount Xs) =
      (frontDraws coin numberBits (frontCoins (zeroOpeningCoins (constraints s).m) t')).take (drawCount Xs)) :
    readAt f dflt T (frontRun coin numberBits D commit constraints s σ w c₀ t) =
      readAt f dflt T (frontRun coin numberBits D commit constraints s σ w c₀ t') :=
  front_order coin numberBits D commit constraints s σ w f dflt Xs Ys shape T hT
    (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t)) (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t'))
    (by rw [put_points, put_points]) (fun h => by rw [put_first _ _ _ h, put_first _ _ _ h])
    (fun h => by rw [put_first _ _ _ h]; exact fit h) (by rw [put_rep, put_rep]; exact same)

/-- **The front's messages of any prover σ** at repetition w, the other coins c₀'s: each read from its move, at the
    coins before it, the front's coins after it 0. -/
def frontOf : FrontMoves E (constraints s) where
  rows o := readAt ((Format.vector num 64).pair (Format.vector num 64)) (0, 0)
    (repetitionMove (constraints s) numberBits w + 1) (frontRun coin numberBits D commit constraints s σ w c₀ (o, 0, 0, 0, 0, 0, 0, 0))
  rounds o z r i := readAt ((num).pair num) (0, 0) (repetitionMove (constraints s) numberBits w + (3 + 2 * i.val))
    (frontRun coin numberBits D commit constraints s σ w c₀ (o, z, r, 0, 0, 0, 0, 0))
  ab o z r := readAt ((num).pair num) (0, 0) (repetitionMove (constraints s) numberBits w + (3 + 2 * ((constraints s).m - 6)))
    (frontRun coin numberBits D commit constraints s σ w c₀ (o, z, r, 0, 0, 0, 0, 0))
  lrounds o z r ab lr i := readAt ((num).pair num) (0, 0)
    (repetitionMove (constraints s) numberBits w + (6 + 2 * ((constraints s).m - 6) + 2 * i.val))
    (frontRun coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, 0, 0, 0))
  row o z r ab lr := readAt (Format.vector num 64) 0
    (repetitionMove (constraints s) numberBits w + (6 + 2 * ((constraints s).m - 6) + 2 * ((constraints s).kLog - 6)))
    (frontRun coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, 0, 0, 0))
  slices o z r ab lr last p k := readAt (Format.vector num 128) 0
    (repetitionMove (constraints s) numberBits w + (8 + 2 * ((constraints s).m - 6) + 2 * ((constraints s).kLog - 6) + 2 * k.val))
    (frontRun coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, last, p, 0))

/-- **Any prover's front messages read only the coins before them** (`Causal`). Of the draws: at w = 1 the first
    repetition's opening coins have the schedule's lengths. -/
theorem frontOf_causal (fit : w = 1 → c₀.first.opening.Fit (constraints s)) :
    (frontOf coin numberBits D commit constraints s σ w c₀).Causal := by
  refine ⟨fun o z r r' i agree => ?_, fun o z ρ ab r r' i agree => ?_, fun o z ρ ab lr last p p' k agree => ?_⟩
  · obtain ⟨Y, shape⟩ := shape_zerocheck (constraints s) numberBits i.val i.isLt.le
    obtain ⟨l, -, d⟩ := counts_zerocheck (constraints s) numberBits i.val
    dsimp only [frontOf]
    exact frontRun_order coin numberBits D commit constraints s σ w c₀ fit ((num).pair num) (0, 0) _ Y shape _
      (by rw [l]) (o, z, r, 0, 0, 0, 0, 0) (o, z, r', 0, 0, 0, 0, 0)
      (by rw [d]; exact frontDraws_zerocheck coin numberBits _ _ i.val i.isLt.le rfl rfl agree)
  · obtain ⟨Y, shape⟩ := shape_lincheck (constraints s) numberBits i.val i.isLt.le
    obtain ⟨l, -, d⟩ := counts_lincheck (constraints s) numberBits i.val
    dsimp only [frontOf]
    exact frontRun_order coin numberBits D commit constraints s σ w c₀ fit ((num).pair num) (0, 0) _ Y shape _
      (by rw [l]) (o, z, ρ, ab, r, 0, 0, 0) (o, z, ρ, ab, r', 0, 0, 0)
      (by rw [d]; exact frontDraws_lincheck coin numberBits _ _ i.val i.isLt.le rfl rfl rfl agree)
  · obtain ⟨Y, shape⟩ := shape_ringSwitch (constraints s) numberBits k.val k.isLt
    obtain ⟨l, -, d⟩ := counts_ringSwitch (constraints s) numberBits k.val
    dsimp only [frontOf]
    exact frontRun_order coin numberBits D commit constraints s σ w c₀ fit (Format.vector num 128) 0 _ Y shape _
      (by rw [l]) (o, z, ρ, ab, lr, last, p, 0) (o, z, ρ, ab, lr, last, p', 0)
      (by rw [d]; exact frontDraws_ringSwitch coin numberBits _ _ k.val k.isLt.le rfl rfl rfl rfl rfl agree)

/-- **A front message of any prover, read**: at a coin c' agreeing with c₀ before repetition w, and on the front's draws
    before the move with the front draw t, σ's message there is the one c''s response, where it reads, was read from. -/
theorem front_move (fit : w = 1 → c₀.first.opening.Fit (constraints s)) {X : Type} (f : Format X) (dflt : X)
    (Xs Ys : List Move) (shape : frontTurns (constraints s) numberBits = Xs ++ .send :: Ys) (T : Nat)
    (hT : T = repetitionMove (constraints s) numberBits w + Xs.length) (t : FrontDraw E (constraints s))
    (c' : SessionCoins E (constraints s)) (pts : c'.points = c₀.points) (first : w = 1 → c'.first = c₀.first)
    (same : (frontDraws coin numberBits (frontCoins (zeroOpeningCoins (constraints s).m) t)).take (drawCount Xs) =
      (frontDraws coin numberBits (c'.rep w)).take (drawCount Xs))
    (sends : List Message) (hs : ∀ T, (ts)[T]? = some .send → ((run c')[T]?).join = sends[sendsIn ts T]?) :
    readAt f dflt T (frontRun coin numberBits D commit constraints s σ w c₀ t) =
      (((sends.drop (1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
        (repetitionTurns (constraints s) numberBits).length))[sendsIn Xs Xs.length]?).bind f.codec.decode).getD dflt := by
  unfold frontRun
  rw [front_order coin numberBits D commit constraints s σ w f dflt Xs Ys shape T hT
    (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t)) c' (by rw [put_points, pts])
    (fun h => by rw [put_first _ _ _ h, first h]) (fun h => by rw [put_first _ _ _ h]; exact fit h)
    (by rw [put_rep]; exact same)]
  obtain ⟨slot, hj, -⟩ := session_move numberBits (constraints s) w Xs Ys shape
  subst hT
  unfold readAt
  rw [hs _ slot, hj, List.getElem?_drop]

/-- **Any prover's front, as messages of the coins before them**: where the run at c' reads, with c' agreeing with c₀
    before repetition w and repetition w's coins the front draw t's (any opening coins), its repetition w's front is
    `frontOf`'s at t. Of the draws: at w = 1 the first repetition's opening coins have the schedule's lengths. -/
theorem front_response (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (t : FrontDraw E (constraints s))
    (oc : OpeningCoins E) (c' : SessionCoins E (constraints s)) (pts : c'.points = c₀.points)
    (first : w = 1 → c'.first = c₀.first) (rep : c'.rep w = frontCoins oc t)
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c' = some m)
    (op : OpeningResponse Digest E) :
    let f := (frontOf coin numberBits D commit constraints s σ w c₀).response op t
    (m.rep w).zerocheck = f.zerocheck ∧ (m.rep w).lincheck = f.lincheck ∧ (m.rep w).ringSwitch = f.ringSwitch := by
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m hm
  obtain ⟨rest, hf⟩ := readSession_front coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨r₀, r₁, r₂, r₃, r₄, r₅⟩ := readFront_reads coin numberBits _ _ _ _ hf
  have move := fun {X : Type} (f : Format X) (dflt : X) (Xs Ys : List Move) shape T hT t same =>
    front_move coin numberBits D commit constraints s σ w c₀ fit (X := X) f dflt Xs Ys shape T hT t c'
      pts first same sends hs
  have hrows : (frontOf coin numberBits D commit constraints s σ w c₀).rows t.1 =
      ((m.rep w).zerocheck.rowAB, (m.rep w).zerocheck.rowC) := by
    obtain ⟨Y, shape⟩ := shape_rows (constraints s) numberBits
    dsimp only [frontOf]
    rw [move _ _ _ Y shape (repetitionMove (constraints s) numberBits w + 1) rfl _
      (by rw [rep]; exact frontDraws_outer coin numberBits _ _ rfl)]
    rw [show sendsIn (rowsBefore (constraints s) numberBits) (rowsBefore (constraints s) numberBits).length = 0 from rfl,
      r₀]
    rfl
  have hrounds : ∀ i, (frontOf coin numberBits D commit constraints s σ w c₀).rounds t.1 t.2.1 t.2.2.1 i =
      (m.rep w).zerocheck.rounds i := fun i => by
    obtain ⟨Y, shape⟩ := shape_zerocheck (constraints s) numberBits i.val i.isLt.le
    obtain ⟨l, sc, d⟩ := counts_zerocheck (constraints s) numberBits i.val
    dsimp only [frontOf]
    rw [move _ _ _ Y shape (repetitionMove (constraints s) numberBits w + (3 + 2 * i.val)) (by rw [l]) _
      (by rw [rep, d]; exact frontDraws_zerocheck coin numberBits _ _ i.val i.isLt.le rfl rfl fun _ _ => rfl), sc,
      r₁ i]
    rfl
  have hab : (frontOf coin numberBits D commit constraints s σ w c₀).ab t.1 t.2.1 t.2.2.1 =
      ((m.rep w).zerocheck.a, (m.rep w).zerocheck.b) := by
    obtain ⟨Y, shape⟩ := shape_zerocheck (constraints s) numberBits ((constraints s).m - 6) le_rfl
    obtain ⟨l, sc, d⟩ := counts_zerocheck (constraints s) numberBits ((constraints s).m - 6)
    dsimp only [frontOf]
    rw [move _ _ _ Y shape (repetitionMove (constraints s) numberBits w + (3 + 2 * ((constraints s).m - 6))) (by rw [l]) _
      (by rw [rep, d]; exact frontDraws_zerocheck coin numberBits _ _ _ le_rfl rfl rfl fun _ _ => rfl), sc, r₂]
    rfl
  have hlrounds : ∀ i, (frontOf coin numberBits D commit constraints s σ w c₀).lrounds t.1 t.2.1 t.2.2.1 t.2.2.2.1
      t.2.2.2.2.1 i = (m.rep w).lincheck.rounds i := fun i => by
    obtain ⟨Y, shape⟩ := shape_lincheck (constraints s) numberBits i.val i.isLt.le
    obtain ⟨l, sc, d⟩ := counts_lincheck (constraints s) numberBits i.val
    dsimp only [frontOf]
    rw [move _ _ _ Y shape (repetitionMove (constraints s) numberBits w + (6 + 2 * ((constraints s).m - 6) + 2 * i.val))
      (by rw [l]) _
      (by rw [rep, d]; exact frontDraws_lincheck coin numberBits _ _ i.val i.isLt.le rfl rfl rfl fun _ _ => rfl), sc,
      r₃ i]
    rfl
  have hrow : (frontOf coin numberBits D commit constraints s σ w c₀).row t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2.1 =
      (m.rep w).lincheck.row := by
    obtain ⟨Y, shape⟩ := shape_lincheck (constraints s) numberBits ((constraints s).kLog - 6) le_rfl
    obtain ⟨l, sc, d⟩ := counts_lincheck (constraints s) numberBits ((constraints s).kLog - 6)
    dsimp only [frontOf]
    rw [move _ _ _ Y shape
      (repetitionMove (constraints s) numberBits w + (6 + 2 * ((constraints s).m - 6) + 2 * ((constraints s).kLog - 6)))
      (by rw [l]) _
      (by rw [rep, d]; exact frontDraws_lincheck coin numberBits _ _ _ le_rfl rfl rfl rfl fun _ _ => rfl), sc, r₄]
    rfl
  have hslices : ∀ k, (frontOf coin numberBits D commit constraints s σ w c₀).slices t.1 t.2.1 t.2.2.1 t.2.2.2.1
      t.2.2.2.2.1 t.2.2.2.2.2.1 t.2.2.2.2.2.2.1 k = (m.rep w).ringSwitch.slices k := fun k => by
    obtain ⟨Y, shape⟩ := shape_ringSwitch (constraints s) numberBits k.val k.isLt
    obtain ⟨l, sc, d⟩ := counts_ringSwitch (constraints s) numberBits k.val
    dsimp only [frontOf]
    rw [move _ _ _ Y shape
      (repetitionMove (constraints s) numberBits w +
        (8 + 2 * ((constraints s).m - 6) + 2 * ((constraints s).kLog - 6) + 2 * k.val)) (by rw [l]) _
      (by rw [rep, d]; exact frontDraws_ringSwitch coin numberBits _ _ k.val k.isLt.le rfl rfl rfl rfl rfl fun _ _ => rfl),
      sc, r₅ k]
    rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [FrontMoves.response, hrows, hab, funext hrounds]
  · simp only [FrontMoves.response, hrow, funext hlrounds]
  · simp only [FrontMoves.response, funext hslices]

omit [Field E] in
theorem agree_rep {S : Constraints} {w : Fin 2} {c c' : SessionCoins E S} {rc : RepetitionCoins E S}
    (agree : Agree w (c.put w rc) c') : c'.points = c.points ∧ (w = 1 → c'.first = c.first) ∧ c'.rep w = rc := by
  obtain ⟨pts, first, second⟩ := agree
  refine ⟨pts.trans (put_points _ _ _), fun h => first.trans (put_first _ _ _ h), ?_⟩
  rcases fin2 w with rfl | rfl
  · simpa [SessionCoins.rep, SessionCoins.put] using first
  · simpa [SessionCoins.rep, SessionCoins.put] using second rfl

theorem frontEvent_congr [DecidableEq Digest] (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
    {S : Constraints} (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m m' : RepetitionResponse Digest E E S) (c c' : RepetitionCoins E S) (hz : m.zerocheck = m'.zerocheck)
    (hl : m.lincheck = m'.lincheck) (hr : m.ringSwitch = m'.ringSwitch) (cz : c.zerocheck = c'.zerocheck)
    (cl : c.lincheck = c'.lincheck) (cr : c.ringSwitch = c'.ringSwitch) :
    FrontEvent lagrange skip pinned packing S z links m c ↔ FrontEvent lagrange skip pinned packing S z links m' c' := by
  unfold FrontEvent
  rw [hz, hl, hr, cz, cl, cr]

/-- **FrontSound at any prover's run of the conversation.** Over the front's draws from `elements` paired with any
    opening coins, a run is reached with its front's checks holding and its claim out true of z on at most
    `frontBound` draws per opening coins. Hypotheses by kind. Of the parameters: `hm`, `none`, `indep`, `P` and `facts`,
    `front_count`'s. No assumption on the prover. -/
theorem front_sound [CharP E 2] [Extension E] [DecidableEq E] [DecidableEq Digest] (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
    (elements : List E) (nodup : elements.Nodup) (openings : List (OpeningCoins E))
    (hm : 13 ≤ (constraints s).m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → E) (W O V : Fin 64 → Polynomial E) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) :
    FrontSound lagrange skip pinned packing (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t)
      (frontBound (constraints s) elements.length * openings.length) := by
  intro w c₀ z fit false
  rw [hits_map]
  let f := frontOf coin numberBits D commit constraints s σ w c₀
  let op : OpeningResponse Digest E := ⟨0, (⟨0, 0⟩, ⟨0, 0⟩), [], [], []⟩
  let oc₀ := zeroOpeningCoins (E := E) (constraints s).m
  refine (hits_pairs_left _ _ _ (fun t => FrontEvent lagrange skip pinned packing (constraints s) z
      (link (constraints s) c₀.points) (f.response op t) (frontCoins oc₀ t)) fun t oc reached => ?_).trans
    (Nat.mul_le_mul_right _ (front_count elements nodup lagrange skip pinned packing (constraints s) z _ f hm none indep
      d W O V P facts (frontOf_causal coin numberBits D commit constraints s σ w c₀ fit) op oc₀))
  obtain ⟨c', agree, m, ran, holds⟩ := reached
  obtain ⟨pts, first, rep⟩ := agree_rep agree
  have ev := front_cover lagrange skip pinned packing facts (constraints s) z _ (m.rep w) (c'.rep w) false holds
  rw [rep] at ev
  obtain ⟨hz, hl, hr⟩ := front_response coin numberBits digest digestBits D commit constraints s σ w c₀ fit t oc c' pts
    first rep m ran op
  exact (frontEvent_congr lagrange skip pinned packing z _ _ _ _ _ hz hl hr rfl rfl rfl).mp ev

end bridge

end Constructions.FlockTyped
