import Proofs.Constructions.FlockTyped.HonestRun

/-! A prover that stops: the messages before the first move at which a stop holds (`sentBefore`) are fixed by the draws
before each of them where the stop at each move reads only the draws by then (`sentBefore_agrees`); and the run of a
prover that answers by its turn and refuses at a send has a message missing (`chain_stop`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-! ## The messages before the stop -/

theorem take_prefix {X : Type} {d d' : List X} {i j : Nat} (le : i ≤ j) (h : d.take j = d'.take j) :
    d.take i = d'.take i := by
  rw [← Nat.min_eq_left le, ← List.take_take, h, List.take_take]

/-- **Message k comes before the stop** exactly where k is a message and the stop holds at no move up to it. -/
theorem lt_sentBefore_iff : ∀ (ts : List Move) (stop : Nat → Bool) (k : Nat),
    k < sentBefore ts stop ↔ k < sendCount ts ∧ ∀ t, sendCount (ts.take t) ≤ k → stop t = false
  | [], _, k => by simp [sentBefore, sendCount]
  | m :: ts, stop, k => by
    have ih := lt_sentBefore_iff ts (fun i => stop (i + 1))
    have shift : ∀ P : Nat → Prop, (∀ t, P t) ↔ P 0 ∧ ∀ t, P (t + 1) :=
      fun P => ⟨fun h => ⟨h 0, fun t => h (t + 1)⟩, fun h t => by cases t <;> simp_all⟩
    have nil : sendCount ([] : List Move) = 0 := rfl
    rw [shift]
    simp only [List.take_zero, List.take_succ_cons, nil, Nat.zero_le, true_implies]
    unfold sentBefore
    by_cases h0 : stop 0 = true
    · simp [h0]
    · rw [Bool.not_eq_true] at h0
      simp only [h0, Bool.false_eq_true, ite_false, true_and]
      cases m with
      | draw bits => simpa [Move.isDraw, sendCount_draw] using ih k
      | send =>
        simp only [Move.isDraw, Bool.false_eq_true, ite_false, sendCount_send]
        cases k with
        | zero => simp
        | succ k =>
          rw [show (k + 1 < 1 + sentBefore ts fun i => stop (i + 1)) ↔ k < sentBefore ts fun i => stop (i + 1) by
            omega, ih]
          simp only [Nat.add_lt_add_iff_right, Nat.add_le_add_iff_right]

/-- A move up to the k-th message: the draws by it are among those before the message. -/
theorem drawsIn_succ_le : ∀ (ts : List Move) (t k : Nat), sendCount (ts.take t) ≤ k → k < sendCount ts →
    drawsIn ts (t + 1) ≤ drawsBeforeSend ts k
  | [], _, _, _, h => by simp [sendCount] at h
  | .send :: ts, 0, k, _, _ => by cases k <;> simp [drawsIn, drawsBeforeSend, Move.isDraw]
  | .send :: ts, t + 1, k, h, lt => by
    cases k with
    | zero => simp [List.take_succ_cons, sendCount_send] at h
    | succ k =>
      simp only [List.take_succ_cons, sendCount_send, Nat.add_le_add_iff_right] at h
      rw [sendCount_send] at lt
      have := drawsIn_succ_le ts t k h (by omega)
      simpa [drawsIn, drawsBeforeSend, List.take_succ_cons, Move.isDraw] using this
  | .draw _ :: ts, 0, k, _, _ => by simp [drawsIn, drawsBeforeSend, Move.isDraw] <;> omega
  | .draw _ :: ts, t + 1, k, h, lt => by
    simp only [List.take_succ_cons, sendCount_draw] at h
    rw [sendCount_draw] at lt
    have := drawsIn_succ_le ts t k h lt
    simp only [drawsIn, List.take_succ_cons, List.countP_cons, Move.isDraw, ite_true, drawsBeforeSend] at this ⊢
    omega

/-- **The stop is fixed by the draws before each message**, where the stop at each move is fixed by the draws by it. -/
theorem sentBefore_agrees (ts : List Move) {stop stop' : Nat → Bool} {d d' : List Message}
    (fixed : ∀ t, d.take (drawsIn ts (t + 1)) = d'.take (drawsIn ts (t + 1)) → stop t = stop' t) (k : Nat)
    (same : d.take (drawsBeforeSend ts k) = d'.take (drawsBeforeSend ts k)) :
    k < sentBefore ts stop ↔ k < sentBefore ts stop' := by
  rw [lt_sentBefore_iff, lt_sentBefore_iff]
  refine and_congr_right fun lt => forall_congr' fun t => imp_congr_right fun le => ?_
  have short := drawsIn_succ_le ts t k le lt
  rw [fixed t (take_prefix short same)]

/-- **The messages before the stop agree** where all the messages do and the stop is fixed by the draws before each. -/
theorem agrees_take {ts : List Move} {d d' ms ms' : List Message} {n n' : Nat} (all : Agrees ts d d' ms ms')
    (cut : ∀ k, d.take (drawsBeforeSend ts k) = d'.take (drawsBeforeSend ts k) → (k < n ↔ k < n')) :
    Agrees ts d d' (ms.take n) (ms'.take n') := by
  intro k same
  rw [List.getElem?_take, List.getElem?_take]
  by_cases lt : k < n
  · rw [ite_eq_left lt, ite_eq_left ((cut k same).mp lt)]
    exact all k same
  · rw [ite_eq_right lt, ite_eq_right (mt (cut k same).mpr lt)]

theorem sentBefore_le : ∀ (ts : List Move) (stop : Nat → Bool), sentBefore ts stop ≤ sendCount ts
  | [], _ => Nat.le_refl _
  | m :: ts, stop => by
    have := sentBefore_le ts fun i => stop (i + 1)
    unfold sentBefore
    split
    · omega
    · cases m <;> simp [sendCount_send, sendCount_draw, Move.isDraw] <;> omega

/-- With no stop, every message. -/
theorem sentBefore_none : ∀ (ts : List Move) (stop : Nat → Bool), (∀ t < ts.length, stop t = false) →
    sentBefore ts stop = sendCount ts
  | [], _, _ => rfl
  | m :: ts, stop, free => by
    have := sentBefore_none ts (fun i => stop (i + 1)) fun t h => free (t + 1) (by simp; omega)
    simp only [sentBefore, free 0 (by simp), Bool.false_eq_true, ite_false, this]
    cases m <;> simp [sendCount_send, sendCount_draw, Move.isDraw] <;> omega

/-- **A stop before the last message** leaves it out: the moves end in a message, and the stop holds at a move. -/
theorem sentBefore_lt (ts : List Move) (stop : Nat → Bool) (t : Nat) (ht : t < ts.length) (hs : stop t = true)
    (last : ts.getLast? = some .send) : sentBefore ts stop < sendCount ts := by
  by_contra ge
  have all := (lt_sentBefore_iff ts stop (sendCount ts - 1)).mp (by
    have := sentBefore_le ts stop
    have pos : 0 < sendCount ts := by
      obtain ⟨a, e⟩ : ∃ a, ts = a ++ [.send] := ⟨ts.dropLast, (List.dropLast_append_getLast? _ last).symm⟩
      rw [e, sendCount_append, sendCount_send]; omega
    omega)
  have le : sendCount (ts.take t) ≤ sendCount ts - 1 := by
    obtain ⟨a, e⟩ : ∃ a, ts = a ++ [.send] := ⟨ts.dropLast, (List.dropLast_append_getLast? _ last).symm⟩
    subst e
    simp only [List.length_append, List.length_singleton] at ht
    rw [List.take_append_of_le_length (by omega), sendCount_append, sendCount_send]
    have : sendCount (a.take t) ≤ sendCount a := (List.take_sublist _ _).countP_le
    simp [sendCount] at this ⊢
    omega
  rw [all.2 t le] at hs
  cases hs

/-! ## The run of a prover that refuses -/

theorem length_actions : ∀ (r k : Nat) (ts : List Move), (actions r k ts).length = ts.length
  | _, _, [] => rfl
  | r, k, .send :: ts => congrArg (· + 1) (length_actions (r + 1) k ts)
  | r, k, .draw _ :: ts => congrArg (· + 1) (length_actions r (k + 1) ts)

theorem actions_append : ∀ (a b : List Move) (r k : Nat),
    actions r k (a ++ b) = actions r k a ++ actions (r + sendCount a) (k + drawCount a) b
  | [], _, _, _ => by simp [actions, sendCount, drawCount]
  | .send :: a, b, r, k => by
    simp only [List.cons_append, actions, actions_append a b (r + 1) k, sendCount_send, drawCount_send, List.cons.injEq,
      true_and]
    congr 2; omega
  | .draw _ :: a, b, r, k => by
    simp only [List.cons_append, actions, actions_append a b r (k + 1), sendCount_draw, drawCount_draw, List.cons.injEq,
      true_and]
    congr 2; omega

section stop
variable (f : Nat → List Message → Option Message) (ms ds : List Message)

/-- **A prover that refuses at a send leaves its message missing**: where it answers each send before the moves a with
the next of ms, each draw of ds has its move's width, and it refuses at the send after a. -/
theorem chain_stop (a b : List Move) (hm : sendCount a ≤ ms.length) (hd : drawCount a ≤ ds.length)
    (answer : ∀ a' b', a = a' ++ .send :: b' → f (sendCount a') ([] :: weave a' ms ds) = ms[sendCount a']?)
    (sized : ∀ a' b' bits, a = a' ++ .draw bits :: b' → (ds[drawCount a']?).map List.length = some bits)
    (refuse : f (sendCount a) ([] :: weave a ms ds) = none) :
    none ∈ chainMessages (a ++ .send :: b) (Strategy.turns f) ds := by
  obtain ⟨run, del⟩ := chain_weave f a ms ds hm hd answer sized a [] [] rfl (by simp [said, weave])
    (by simp [delivered]; rfl)
  simp only [sendCount, drawCount, List.countP_nil] at run del
  set h₁ := (actions 0 0 a).foldl (turn (Strategy.turns f) prover (coinInput ds) []) []
  have reply_none : reply (Strategy.turns f) prover (coinInput ds) [] h₁
      (fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ => some m) = none := by
    have args : (some ([] : Message) :: said h₁).mapM id = some ([] :: weave a ms ds) := by
      rw [run]; exact mapM_map_some ([] :: weave a ms ds)
    rw [reply, StateT.run, record_fst, args, Option.bind_some]
    simp only [beq_self_eq_true, ite_true, Strategy.turns, List.getLast?_append, List.getLast?_singleton,
      Option.some_or, Option.bind_some, List.length_append, List.length_singleton, Nat.add_sub_cancel]
    rw [show (delivered prover h₁).length = sendCount a from del]
    exact refuse
  unfold chainMessages
  rw [actions_append, List.foldl_append]
  simp only [Nat.zero_add, actions, List.foldl_cons]
  obtain ⟨t, eq, -⟩ := turns_append (Strategy.turns f) prover (coinInput ds) [] (actions (sendCount a + 1) (drawCount a) b)
    (turn (Strategy.turns f) prover (coinInput ds) [] h₁ fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ =>
      some m)
  rw [eq, said_append, said_turn, reply_none]
  simp

end stop

end Constructions.FlockTyped
