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

/-- Repetition w among the session's turns: after the cap, the link points and the repetitions before. -/
theorem session_rep (S : Constraints) (w : Fin 2) : ∃ P Q : List Move,
    sessionTurns S numberBits = P ++ (repetitionTurns S numberBits ++ Q) ∧ P.length = repetitionMove S numberBits w ∧
      sendCount P = 1 + w.val * sendCount (repetitionTurns S numberBits) ∧
      drawCount P = 1 + w.val * drawCount (repetitionTurns S numberBits) := by
  fin_cases w
  · refine ⟨[.send, .draw (2 * (24 + S.blocksLog) * numberBits)], repetitionTurns S numberBits ++ [.send, .send],
      by simp [sessionTurns], by simp [repetitionMove], by simp [sendCount, Move.isDraw], by simp [drawCount, Move.isDraw]⟩
  · refine ⟨[.send, .draw (2 * (24 + S.blocksLog) * numberBits)] ++ repetitionTurns S numberBits, [.send, .send],
      by simp [sessionTurns], by simp [repetitionMove]; omega, ?_, ?_⟩
    · rw [sendCount_append]; simp [sendCount, Move.isDraw]
    · rw [drawCount_append]; simp [drawCount, Move.isDraw]

/-- **The coins before a move of repetition w** are the link points, the repetitions' before and its own before the
    move: two coins that agree on those agree before it. Of the draws: at w = 1 the first repetition's opening coins
    have the schedule's lengths, and each repetition w's draws reach the move. -/
theorem rep_coinsBefore (S : Constraints) (w : Fin 2) (X Y : List Move) (shape : repetitionTurns S numberBits = X ++ Y)
    (c c' : SessionCoins E S) (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit S) (len : drawCount X ≤ (repetitionDraws coin numberBits (c.rep w)).length)
    (len' : drawCount X ≤ (repetitionDraws coin numberBits (c'.rep w)).length)
    (same : (repetitionDraws coin numberBits (c.rep w)).take (drawCount X) =
      (repetitionDraws coin numberBits (c'.rep w)).take (drawCount X)) :
    coinsBefore coin numberBits c (repetitionMove S numberBits w + X.length) =
      coinsBefore coin numberBits c' (repetitionMove S numberBits w + X.length) := by
  obtain ⟨P, Q, eq, lenP, -, draws⟩ := session_rep numberBits S w
  have whole : sessionTurns S numberBits = (P ++ X) ++ (Y ++ Q) := by rw [eq, shape]; simp
  unfold coinsBefore
  rw [← lenP, ← List.length_append, whole, drawsIn_prefix, drawCount_append, draws]
  simp only [sessionDraws, pts, List.append_assoc]
  rcases fin2 w with rfl | rfl
  · change drawCount X ≤ (repetitionDraws coin numberBits c.first).length at len
    change drawCount X ≤ (repetitionDraws coin numberBits c'.first).length at len'
    change (repetitionDraws coin numberBits c.first).take _ = (repetitionDraws coin numberBits c'.first).take _ at same
    simp only [Fin.val_zero, Nat.zero_mul, List.singleton_append, Nat.add_comm 1, List.take_succ_cons]
    rw [List.take_append_of_le_length len, List.take_append_of_le_length len', same]
  · rw [← first rfl, drawCount_repetition coin numberBits S c.first (fit rfl)]
    simp only [Fin.val_one, Nat.one_mul, List.singleton_append]
    rw [show 1 + (repetitionDraws coin numberBits c.first).length + drawCount X =
      (repetitionDraws coin numberBits c.first).length + drawCount X + 1 by omega, List.take_succ_cons,
      List.take_succ_cons, List.take_length_add_append, List.take_length_add_append]
    exact congrArg _ (congrArg _ same)

end order

/-! ## The front read back from the prover's messages -/

section parse
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits

theorem takes_readRepetition (S : Constraints) :
    Takes (readRepetition coin numberBits digest digestBits S : Replies (RepetitionResponse Digest E E S))
      (sendCount (repetitionTurns S numberBits)) := by
  rw [repetitionTurns, sendCount_append]
  exact takes_bind (frontPhase coin numberBits S).takes fun _ =>
    takes_bind (b := 0) (openingPhase coin numberBits digest digestBits S.m).takes fun _ => takes_pure _

/-- **Where repetition w is read**: past the cap and the repetitions before, each of their messages one. -/
theorem readSession_rep (S : Constraints) (sends : List Message) (m : SessionResponse Digest E E S)
    (h : (readSession coin numberBits digest digestBits S).all sends = some m) (w : Fin 2) :
    ∃ rest, readRepetition coin numberBits digest digestBits S
      (sends.drop (1 + w.val * sendCount (repetitionTurns S numberBits))) = some (m.rep w, rest) := by
  unfold Replies.all at h
  cases e : readSession coin numberBits digest digestBits S sends with
  | none => rw [e] at h; simp at h
  | some p =>
    obtain ⟨m', rest⟩ := p
    rw [e] at h
    obtain rfl : m' = m := by cases rest <;> simp_all
    unfold readSession at e
    obtain ⟨root, s₁, e₁, h₁⟩ := bind_reads e
    obtain ⟨first, s₂, e₂, h₂⟩ := bind_reads h₁
    obtain ⟨second, s₃, e₃, h₃⟩ := bind_reads h₂
    obtain ⟨o₁, s₄, -, h₄⟩ := bind_reads h₃
    obtain ⟨o₂, s₅, -, h₅⟩ := bind_reads h₄
    obtain ⟨rfl, -⟩ := pure_reads h₅
    obtain ⟨rfl, -⟩ := next_drop (p := 0) (by simpa using e₁)
    obtain ⟨-, rfl⟩ := takes_readRepetition coin numberBits digest digestBits S _ _ _ e₂
    rcases fin2 w with rfl | rfl
    · exact ⟨_, by simpa [SessionResponse.rep] using e₂⟩
    · exact ⟨_, by simpa [SessionResponse.rep, List.drop_drop, Nat.add_comm] using e₃⟩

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

section sent
variable {R C : Type} (q : Phase R C) (d : R) (w : Fin 2)

omit [Field E] in
/-- **The messages of the phase q that starts repetition w, of any prover σ** at the coins c: each read from its move,
    d's where it does not read. -/
def sentAt (c : SessionCoins E (constraints s)) : R :=
  q.fill d fun k => ((run c)[repetitionMove (constraints s) numberBits w + sendAt q.turns k]?).join

variable (Y : List Move) (shape : repetitionTurns (constraints s) numberBits = q.turns ++ Y)
include shape

omit [Field E] in
/-- **They follow the coins**: at two coins agreeing before repetition w. Of the draws: at w = 1 the first repetition's
    opening coins have the schedule's lengths. -/
theorem sentAt_follows (c c' : SessionCoins E (constraints s)) (pts : c.points = c'.points)
    (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s)) (x x' : C) (fx : q.Fits x)
    (fx' : q.Fits x') (ds ds' : List Message) (ex : repetitionDraws coin numberBits (c.rep w) = q.draws x ++ ds)
    (ex' : repetitionDraws coin numberBits (c'.rep w) = q.draws x' ++ ds') :
    q.Follows x x' (sentAt coin numberBits D commit constraints s σ q d w c)
      (sentAt coin numberBits D commit constraints s σ q d w c') :=
  q.fill_follows _ _ _ fx fx' fun k lt same => by
    obtain ⟨e, -, dr, l⟩ := send_shape _ k lt
    have le := (drawsBeforeSend_le q.turns k)
    have count : drawCount (q.turns.take (sendAt q.turns k) ++ [.send]) = drawsBeforeSend q.turns k := by
      rw [drawCount_append, dr]; simp [drawCount, Move.isDraw]
    have before := rep_coinsBefore coin numberBits (constraints s) w (q.turns.take (sendAt q.turns k) ++ [.send])
      (q.turns.drop (sendAt q.turns k + 1) ++ Y) (by rw [shape]; conv_lhs => rw [e]
                                                     simp) c c' pts first fit
      (by rw [count, ex, List.length_append, q.length_draws _ fx]; omega)
      (by rw [count, ex', List.length_append, q.length_draws _ fx']; omega)
      (by rw [count, ex, ex', List.take_append_of_le_length (by rw [q.length_draws _ fx]; exact le),
        List.take_append_of_le_length (by rw [q.length_draws _ fx']; exact le), same])
    rw [List.length_append, List.length_take_of_le l.le, List.length_singleton, ← Nat.add_assoc] at before
    have := part_of_coinsBefore coin numberBits (constraints s) σ
      (fun l => some (l[repetitionMove (constraints s) numberBits w + sendAt q.turns k]?).join) c c' _ before
    simpa only [List.getElem?_take_of_lt (Nat.lt_succ_self _), Option.some.injEq] using this

omit [Field E] in
/-- **Where the run reads, they are the response's.** -/
theorem sentAt_reads (sd : q.Shaped d) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m) (x : R)
    (read : ∀ ms rest, readRepetition coin numberBits digest digestBits (constraints s) ms = some (m.rep w, rest) →
      ∃ rest', q.reply ms = some (x, rest')) :
    sentAt coin numberBits D commit constraints s σ q d w c = x := by
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨rest, e⟩ := readSession_rep coin numberBits digest digestBits _ sends m hall w
  obtain ⟨rest', e⟩ := read _ _ e
  refine q.fill_reads _ _ sd e fun k lt => ?_
  obtain ⟨e, sc, -, l⟩ := send_shape _ k lt
  obtain ⟨P, Q, eq, lenP, sends', -⟩ := session_rep numberBits (constraints s) w
  have whole : sessionTurns (constraints s) numberBits = (P ++ q.turns.take (sendAt q.turns k)) ++
      .send :: (q.turns.drop (sendAt q.turns k + 1) ++ Y ++ Q) := by
    rw [eq, shape]; conv_lhs => rw [e]
    simp
  obtain ⟨a, b, -⟩ := send_after (P ++ q.turns.take (sendAt q.turns k)) (q.turns.drop (sendAt q.turns k + 1) ++ Y ++ Q)
  rw [← whole, List.length_append, lenP, List.length_take_of_le l.le] at a b
  rw [hs _ a, b, sendsIn, List.take_of_length_le (by simp [lenP, List.length_take_of_le l.le]), List.getElem?_drop]
  exact congrArg (sends[·]?) ((sendCount_append ..).trans (by rw [sends', sc]))

end sent

variable (w : Fin 2) (c₀ : SessionCoins E (constraints s))

/-- **The front's messages of any prover σ** at repetition w, the other coins c₀'s, at the front draw t: each read
    from its move, zero where it does not read. -/
def frontAt (t : FrontDraw E (constraints s)) :
    ZerocheckResponse E (constraints s) × LincheckResponse E (constraints s) × RingSwitchResponse E (constraints s) :=
  sentAt coin numberBits D commit constraints s σ (frontPhase coin numberBits (constraints s))
    (⟨0, 0, 0, 0, 0⟩, ⟨0, 0⟩, ⟨0⟩) w (c₀.put w (frontCoins (zeroOpeningCoins (constraints s).m) t))

/-- **Any prover's front follows the coins**: each message a function of the front's coins before it. Of the draws: at
    w = 1 the first repetition's opening coins have the schedule's lengths. -/
theorem frontAt_follows (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (t t' : FrontDraw E (constraints s)) :
    (frontPhase coin numberBits (constraints s)).Follows
      (⟨t.1, t.2.1, t.2.2.1⟩, ⟨t.2.2.2.1.1, t.2.2.2.1.2, t.2.2.2.2.2.1, t.2.2.2.2.1⟩, ⟨t.2.2.2.2.2.2.1, t.2.2.2.2.2.2.2⟩)
      (⟨t'.1, t'.2.1, t'.2.2.1⟩, ⟨t'.2.2.2.1.1, t'.2.2.2.1.2, t'.2.2.2.2.2.1, t'.2.2.2.2.1⟩,
        ⟨t'.2.2.2.2.2.2.1, t'.2.2.2.2.2.2.2⟩)
      (frontAt coin numberBits D commit constraints s σ w c₀ t)
      (frontAt coin numberBits D commit constraints s σ w c₀ t') :=
  sentAt_follows coin numberBits D commit constraints s σ (frontPhase coin numberBits _) _ w _ rfl _ _
    (by rw [put_points, put_points])
    (fun h => by rw [put_first _ _ _ h, put_first _ _ _ h]) (fun h => by rw [put_first _ _ _ h]; exact fit h) _ _
    (front_fits ..) (front_fits ..) _ _ (by rw [put_rep]; rfl) (by rw [put_rep]; rfl)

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
  have read : frontAt coin numberBits D commit constraints s σ w c₀ t =
      ((m.rep w).zerocheck, (m.rep w).lincheck, (m.rep w).ringSwitch) := by
    refine Eq.trans ?_ (sentAt_reads coin numberBits digest digestBits D commit constraints s σ
      (frontPhase coin numberBits (constraints s)) (⟨0, 0, 0, 0, 0⟩, ⟨0, 0⟩, ⟨0⟩) w (openingTurns _ numberBits) rfl
      (front_shaped ..) c' m hm ((m.rep w).zerocheck, (m.rep w).lincheck, (m.rep w).ringSwitch) fun ms rest e => ?_)
    · exact Phase.follows_self _ (front_fits ..) (front_shaped ..) (front_shaped ..)
        (sentAt_follows coin numberBits D commit constraints s σ (frontPhase coin numberBits (constraints s)) _ w _ rfl
          _ _ (by rw [put_points, pts]) (fun h => by rw [put_first _ _ _ h, first h])
          (fun h => by rw [put_first _ _ _ h]; exact fit h) _ _ (front_fits ..) (front_fits ..) _ _
          (by rw [put_rep]; rfl) (by rw [rep]; rfl))
    · obtain ⟨⟨z, l, rs⟩, ms', e₁, h₁⟩ := bind_reads e
      obtain ⟨op, ms'', -, h₂⟩ := bind_reads h₁
      obtain ⟨h, -⟩ := pure_reads h₂
      exact ⟨ms', by rw [← h]; exact e₁⟩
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
