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

/-! ## The front read back from the prover's messages -/

section parse
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits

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
/-- **The order at the front's message k**: two coins agreeing before repetition w, and on the front's draws before
    message k, give the same message there. Of the draws: at w = 1 the first repetition's opening coins have the
    schedule's lengths. -/
theorem front_order (k : Nat) (lt : k < sendCount (frontTurns (constraints s) numberBits))
    (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s))
    (same : (frontDraws coin numberBits (c.rep w)).take (drawsBeforeSend (frontTurns (constraints s) numberBits) k) =
      (frontDraws coin numberBits (c'.rep w)).take (drawsBeforeSend (frontTurns (constraints s) numberBits) k)) :
    ((run c)[repetitionMove (constraints s) numberBits w + sendAt (frontTurns (constraints s) numberBits) k]?).join =
      ((run c')[repetitionMove (constraints s) numberBits w +
        sendAt (frontTurns (constraints s) numberBits) k]?).join := by
  obtain ⟨shape, -, d, l⟩ := send_shape _ k lt
  have before :=
    front_coinsBefore coin numberBits (constraints s) w _ _ shape c c' pts first fit (by rw [d]; exact same)
  rw [List.length_take_of_le l.le] at before
  have := part_of_coinsBefore coin numberBits (constraints s) σ
    (fun l => some
      (l[repetitionMove (constraints s) numberBits w + sendAt (frontTurns (constraints s) numberBits) k]?).join)
    c c' _ before
  simpa only [List.getElem?_take_of_lt (Nat.lt_succ_self _), Option.some.injEq] using this

/-- σ's messages at c₀ with repetition w's coins the front draw t's. -/
def frontRun (t : FrontDraw E (constraints s)) : List (Option Message) :=
  run (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t))

/-- **The front's messages of any prover σ** at repetition w, the other coins c₀'s, at the front draw t: each read
    from its move, zero where it does not read. -/
def frontAt (t : FrontDraw E (constraints s)) :
    ZerocheckResponse E (constraints s) × LincheckResponse E (constraints s) × RingSwitchResponse E (constraints s) :=
  (frontPhase coin numberBits (constraints s)).fill (⟨0, 0, 0, 0, 0⟩, ⟨0, 0⟩, ⟨0⟩) fun k =>
    ((frontRun coin numberBits D commit constraints s σ w c₀ t)[repetitionMove (constraints s) numberBits w +
      sendAt (frontTurns (constraints s) numberBits) k]?).join

/-- **Any prover's front follows the coins**: each message a function of the front's coins before it. Of the draws: at
    w = 1 the first repetition's opening coins have the schedule's lengths. -/
theorem frontAt_follows (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (t t' : FrontDraw E (constraints s)) :
    (frontPhase coin numberBits (constraints s)).Follows
      (⟨t.1, t.2.1, t.2.2.1⟩, ⟨t.2.2.2.1.1, t.2.2.2.1.2, t.2.2.2.2.2.1, t.2.2.2.2.1⟩, ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩)
      (⟨t'.1, t'.2.1, t'.2.2.1⟩, ⟨t'.2.2.2.1.1, t'.2.2.2.1.2, t'.2.2.2.2.2.1, t'.2.2.2.2.1⟩,
        ⟨t'.2.2.2.2.2.2.1, t'.2.2.2.2.2.2.2⟩)
      (frontAt coin numberBits D commit constraints s σ w c₀ t)
      (frontAt coin numberBits D commit constraints s σ w c₀ t') :=
  Phase.fill_follows _ _ _ _ (front_fits ..) (front_fits ..) fun k lt same => front_order coin numberBits D commit constraints s σ w k lt _ _
    (by rw [put_points, put_points]) (fun h => by rw [put_first _ _ _ h, put_first _ _ _ h])
    (fun h => by rw [put_first _ _ _ h]; exact fit h) (by rw [put_rep, put_rep]; exact same)

/-- **The front's messages of any prover σ**, each a function of the coins before it: `frontAt` with the coins after
    it 0. -/
def frontOf : FrontMoves E (constraints s) where
  rows o :=
    let f := frontAt coin numberBits D commit constraints s σ w c₀ (o, 0, 0, 0, 0, 0, 0, 0); (f.1.rowAB, f.1.rowC)
  rounds o z r := (frontAt coin numberBits D commit constraints s σ w c₀ (o, z, r, 0, 0, 0, 0, 0)).1.rounds
  ab o z r := let f := frontAt coin numberBits D commit constraints s σ w c₀ (o, z, r, 0, 0, 0, 0, 0); (f.1.a, f.1.b)
  lrounds o z r ab lr :=
    (frontAt coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, 0, 0, 0)).2.1.rounds
  row o z r ab lr := (frontAt coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, 0, 0, 0)).2.1.row
  slices o z r ab lr last p :=
    (frontAt coin numberBits D commit constraints s σ w c₀ (o, z, r, ab, lr, last, p, 0)).2.2.slices

/-- **Any prover's front messages read only the coins before them** (`Causal`). Of the draws: at w = 1 the first
    repetition's opening coins have the schedule's lengths. -/
theorem frontOf_causal (fit : w = 1 → c₀.first.opening.Fit (constraints s)) :
    (frontOf coin numberBits D commit constraints s σ w c₀).Causal := by
  have F := frontAt_follows coin numberBits D commit constraints s σ w c₀ fit
  refine ⟨fun o z r r' i agree => ?_, fun o z ρ ab r r' i agree => ?_, fun o z ρ ab lr last p p' k agree => ?_⟩
  · have := F (o, z, r, 0, 0, 0, 0, 0) (o, z, r', 0, 0, 0, 0, 0)
    simp only [phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [frontOf]
    exact this.1.2.1 i (before_congr agree)
  · have := F (o, z, ρ, ab, r, 0, 0, 0) (o, z, ρ, ab, r', 0, 0, 0)
    simp only [phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [frontOf]
    exact this.2.1.1 i (before_congr agree)
  · have := F (o, z, ρ, ab, lr, last, p, 0) (o, z, ρ, ab, lr, last, p', 0)
    simp only [phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [frontOf]
    exact this.2.2 k (before_congr agree)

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
  have read : frontAt coin numberBits D commit constraints s σ w c₀ t =
      ((m.rep w).zerocheck, (m.rep w).lincheck, (m.rep w).ringSwitch) :=
    Phase.fill_reads _ _ _ (front_shaped ..) hf fun k lt => by
      change k < sendCount (frontTurns (constraints s) numberBits) at lt
      obtain ⟨shape, sc, -, l⟩ := send_shape _ k lt
      have hX := List.length_take_of_le l.le
      have sk : sendsIn _ _ = k := (congrArg (List.countP _) (List.take_length (l := List.take _ _))).trans sc
      obtain ⟨slot, hj, -⟩ := session_move numberBits (constraints s) w _ _ shape
      rw [hX] at slot hj sk
      unfold frontRun
      rw [front_order coin numberBits D commit constraints s σ w k lt _ c' (by rw [put_points, pts])
        (fun h => by rw [put_first _ _ _ h, first h]) (fun h => by rw [put_first _ _ _ h]; exact fit h)
        (by rw [put_rep, rep]; rfl), hs _ slot, hj, sk, List.getElem?_drop]
  have F := frontAt_follows coin numberBits D commit constraints s σ w c₀ fit
  have z := F (t.1, 0, 0, 0, 0, 0, 0, 0) t
  have zr := F (t.1, t.2.1, t.2.2.1, 0, 0, 0, 0, 0) t
  have l := F (t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2.1, 0, 0, 0) t
  have r := F (t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2.1, t.2.2.2.2.2.1, t.2.2.2.2.2.2.1, 0) t
  simp only [phase, read, true_and, and_true, implies_true, forall_const] at z zr l r
  simp only [FrontMoves.response, frontOf]
  obtain ⟨e₁, e₂⟩ := Prod.mk.inj z.1.1
  obtain ⟨e₃, e₄⟩ := Prod.mk.inj zr.1.2.2
  exact ⟨by rw [e₁, e₂, funext zr.1.2.1, e₃, e₄], by rw [funext l.2.1.1, l.2.1.2], by rw [funext r.2.2]⟩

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
