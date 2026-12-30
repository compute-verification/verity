import constructions.FlockTyped.Turns

/-! A conversation's run against any prover, on Common's chain: its first t + 1 messages read only the draws among its
first t + 1 moves (`order_law`); a prover's move carries its message after those before it (`slotAt_send`); and a
reader of messages reads a fixed number of them (`Takes`), each value from its message (`vectorM_drop`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-- Each turn of another party than the prover among the first m moves is a draw, of an index below the draws among
them. -/
theorem actions_draw : ∀ (ts : List Move) (r k m : Nat) (pre : List (∀ n, Local Ask n)) (a : ∀ n, Local Ask n),
    pre ++ [a] <+: (actions r k ts).take m → ∀ n, (a n).party ≠ prover →
      ∃ j bits, j < k + drawsIn ts m ∧ a n = Local.issue verifier (Ask.coins j, bits)
  | [], _, _, _, pre, a, sub, _, _ => by
    simp [actions] at sub
  | _ :: _, _, _, 0, pre, a, sub, _, _ => by
    simp at sub
  | t :: ts, r, k, m + 1, pre, a, sub, n, other => by
    cases t with
    | send =>
      rw [actions, List.take_succ_cons] at sub
      cases pre with
      | nil =>
        have := (List.cons_prefix_cons.mp sub).1
        subst this
        exact absurd rfl other
      | cons y pre =>
        obtain ⟨j, bits, lt, eq⟩ := actions_draw ts (r + 1) k m pre a (List.cons_prefix_cons.mp sub).2 n other
        exact ⟨j, bits, by simp only [drawsIn, List.take_succ_cons, List.countP_cons, Move.isDraw] at lt ⊢; omega, eq⟩
    | draw b =>
      rw [actions, List.take_succ_cons] at sub
      cases pre with
      | nil =>
        have := (List.cons_prefix_cons.mp sub).1
        subst this
        exact ⟨k, b, by simp [drawsIn, Move.isDraw], rfl⟩
      | cons y pre =>
        obtain ⟨j, bits, lt, eq⟩ := actions_draw ts r (k + 1) m pre a (List.cons_prefix_cons.mp sub).2 n other
        exact ⟨j, bits, by simp only [drawsIn, List.take_succ_cons, List.countP_cons, Move.isDraw] at lt ⊢; simp at lt ⊢; omega, eq⟩

/-- **(b) The order** (`OrderLaw`). -/
theorem order_law : OrderLaw := by
  intro ts σ d d' t same
  unfold chainMessages
  rw [said_take, said_take]
  congr 1
  refine turns_fixed _ fun pre a sub other xs => ?_
  obtain ⟨j, bits, lt, eq⟩ := actions_draw ts 0 0 (t + 1) pre a sub _ other
  rw [eq]
  have hj : j < drawsIn ts (t + 1) := by omega
  have at_ : d[j]? = d'[j]? := by
    rw [← List.getElem?_take_of_lt hj, same, List.getElem?_take_of_lt hj]
  simp only [Local.issue, Local.respond, PrivateInput.respond, coinInput, at_]

section run
variable (σ : Strategy) (d : List Message)

theorem said_eq_map_some {h : Log} {hs : List Message} {y : Option Message} {ms : List Message}
    (pre : said h = hs.map some) (all : said h ++ [y] ++ (ms.map some).tail = (hs ++ ms).map some) (ne : ms ≠ []) :
    y = ms.head? := by
  cases ms with
  | nil => exact absurd rfl ne
  | cons m ms => simp_all

/-- **Where every message comes, the draws are the inputs'**: the draws among the moves' messages are the verifier's
inputs from k on, one a draw move. -/
theorem split_draws : ∀ (ts : List Move) (r k : Nat) (h : Log) (hs ms : List Message),
    said h = hs.map some →
    said ((actions r k ts).foldl (turn σ prover (coinInput d) []) h) = (hs ++ ms).map some →
    (split ts ms).2 = ((d.drop k).take (drawsIn ts ts.length)) ∧ (split ts ms).2.length = drawsIn ts ts.length
  | [], _, _, h, hs, ms, pre, all => by
    have : ms = [] := by simpa [actions, pre] using all
    subst this
    simp [split, drawsIn]
  | t :: ts, r, k, h, hs, ms, pre, all => by
    obtain ⟨u, eq, len⟩ := turns_append σ prover (coinInput d) [] (actions r k (t :: ts)) h
    rw [eq, said_append, pre, List.map_append] at all
    have uall : said u = ms.map some := List.append_cancel_left all
    cases t with
    | send =>
      rw [actions, List.foldl_cons] at eq
      obtain ⟨u', eq', len'⟩ := turns_append σ prover (coinInput d) [] (actions (r + 1) k ts) (turn σ prover (coinInput d) [] h _)
      rw [eq'] at eq
      rw [turn_eq, List.append_assoc] at eq
      have hu := List.append_cancel_left eq
      rw [← hu, said_append] at uall
      cases ms with
      | nil => simp [said] at uall
      | cons m ms =>
        have rest : said u' = ms.map some := (by simpa [said] using uall : _ ∧ _).2
        have reply : reply σ prover (coinInput d) [] h _ = some m := (by simpa [said] using uall : _ ∧ _).1
        have st : said (turn σ prover (coinInput d) [] h (fun _ => .atParty prover (.ask (.reply r)) fun m _ => some m)) =
            (hs ++ [m]).map some := by rw [said_turn, pre, reply]; simp
        have ih := split_draws ts (r + 1) k _ (hs ++ [m]) ms st (by rw [eq', said_append, st, rest]; simp)
        simpa [split, drawsIn, List.countP_cons, Move.isDraw] using ih
    | draw b =>
      rw [actions, List.foldl_cons] at eq
      obtain ⟨u', eq', len'⟩ := turns_append σ prover (coinInput d) [] (actions r (k + 1) ts) (turn σ prover (coinInput d) [] h _)
      rw [eq'] at eq
      rw [turn_eq, List.append_assoc] at eq
      have hu := List.append_cancel_left eq
      rw [← hu, said_append] at uall
      cases ms with
      | nil => simp [said] at uall
      | cons m ms =>
        have rest : said u' = ms.map some := (by simpa [said] using uall : _ ∧ _).2
        have reply : reply σ prover (coinInput d) [] h (fun _ => .issue verifier (.coins k, b)) = some m :=
          (by simpa [said] using uall : _ ∧ _).1
        have drawn : d[k]? = some m := by
          rw [Common.reply, StateT.run, record_fst, pre] at reply
          have args : (some ([] : Message) :: hs.map some).mapM id = some ([] :: hs) := mapM_map_some ([] :: hs)
          rw [args] at reply
          simp only [Option.bind_some, Local.issue, Local.respond, PrivateInput.respond, coinInput] at reply
          have ne : (verifier == prover) = false := by decide
          simp only [ne, Bool.false_eq_true, ite_false] at reply
          cases hd : d[k]? with
          | none => exact absurd reply (by simp [hd, Functor.map])
          | some x =>
            have : (if x.length = b then some x else none) = some m := by simpa [hd, Message.sized, Functor.map] using reply
            split at this <;> simp_all
        have st : said (turn σ prover (coinInput d) [] h (fun _ => .issue verifier (.coins k, b))) =
            (hs ++ [m]).map some := by rw [said_turn, pre, reply]; simp
        have ih := split_draws ts r (k + 1) _ (hs ++ [m]) ms st (by rw [eq', said_append, st, rest]; simp)
        obtain ⟨i₁, i₂⟩ := ih
        refine ⟨?_, ?_⟩
        · simp only [split, drawsIn, List.take_length, List.countP_cons, Move.isDraw] at i₁ i₂ ⊢
          rw [i₁]
          have : d.drop k = m :: d.drop (k + 1) := by
            rw [List.drop_eq_getElem_cons (List.getElem?_eq_some_iff.mp drawn).1]
            congr 1
            exact (List.getElem?_eq_some_iff.mp drawn).2
          rw [this]
          simp
        · simp only [split, drawsIn, List.take_length, List.countP_cons, Move.isDraw] at i₂ ⊢
          simp [i₂]

/-- **The verdict is the test's**: a run is accepted exactly where every move's message comes and the decision on the
draws and the prover's messages accepts. -/
theorem verdict_true (ts : List Move) (decide : Message → List Message → Bool) :
    verdictRun ts decide σ d = some [true] ↔
      ∃ ms, chainMessages ts σ d = ms.map some ∧ decide (split ts ms).2.flatten (split ts ms).1 = true := by
  constructor
  · intro ok
    obtain ⟨ms, sent, pass⟩ := chain_accepted verifier_ne_prover (actions 0 0 ts) _ ok
    exact ⟨ms, sent, pass⟩
  · rintro ⟨ms, sent, pass⟩
    unfold verdictRun converse
    rw [chain_verdict verifier_ne_prover (actions 0 0 ts) _ sent]
    simp only [List.tail_cons, pass]

end run

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Rounds

/-- **The map is the split**: where move t carries the prover's k-th message, that message is message t; where it
carries the k-th draw, that draw is message t. -/
theorem split_slotAt : ∀ (ts : List Move) (ms : List Message) (t : Nat), ms.length = ts.length →
    match slotAt ts t with
    | some (.inl k) => (split ts ms).1[k]? = ms[t]?
    | some (.inr k) => (split ts ms).2[k]? = ms[t]?
    | none => True
  | [], _, _, _ => by simp [slotAt]
  | _ :: _, [], _, len => by simp at len
  | .send :: ts, m :: ms, 0, _ => by simp [slotAt, split]
  | .draw _ :: ts, m :: ms, 0, _ => by simp [slotAt, split]
  | .send :: ts, m :: ms, t + 1, len => by
    have ih := split_slotAt ts ms t (by simpa using len)
    simp only [slotAt]
    cases h : slotAt ts t with
    | none => simp
    | some x =>
      rw [h] at ih
      cases x <;> simpa [split] using ih
  | .draw _ :: ts, m :: ms, t + 1, len => by
    have ih := split_slotAt ts ms t (by simpa using len)
    simp only [slotAt]
    cases h : slotAt ts t with
    | none => simp
    | some x =>
      rw [h] at ih
      cases x <;> simpa [split] using ih

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-! ## The prover's messages among the moves -/

/-- The prover's messages among the first m moves. -/
def sendsIn (ts : List Move) (m : Nat) : Nat := (ts.take m).countP fun t => !t.isDraw

/-- **Where move u is the prover's, it carries its message after those before it.** -/
theorem slotAt_send : ∀ (ts : List Move) (u : Nat), ts[u]? = some .send → slotAt ts u = some (.inl (sendsIn ts u))
  | [], _, h => by simp at h
  | .send :: _, 0, _ => rfl
  | .draw _ :: _, 0, h => by simp at h
  | .send :: ts, u + 1, h => by
    rw [slotAt, slotAt_send ts u (by simpa using h)]
    simp [sendsIn, Move.isDraw]
  | .draw _ :: ts, u + 1, h => by
    rw [slotAt, slotAt_send ts u (by simpa using h)]
    simp [sendsIn, Move.isDraw]

theorem length_split : ∀ (ts : List Move) (ms : List Message), ms.length = ts.length →
    (split ts ms).1.length = sendsIn ts ts.length
  | [], _, _ => by simp [split, sendsIn]
  | _ :: _, [], len => by simp at len
  | .send :: ts, m :: ms, len => by
    have := length_split ts ms (by simpa using len)
    simp [split, sendsIn, Move.isDraw] at this ⊢; omega
  | .draw _ :: ts, m :: ms, len => by
    have := length_split ts ms (by simpa using len)
    simp [split, sendsIn, Move.isDraw] at this ⊢; omega

theorem length_actions : ∀ (ts : List Move) (r k : Nat), (actions r k ts).length = ts.length
  | [], _, _ => rfl
  | .send :: ts, r, k => by simp [actions, length_actions ts]
  | .draw _ :: ts, r, k => by simp [actions, length_actions ts]

theorem length_chainMessages (ts : List Move) (σ : Strategy) (d : List Message) :
    (chainMessages ts σ d).length = ts.length := by
  unfold chainMessages
  rw [length_said_turns, length_actions]

theorem rounds_succ (n b : Nat) : rounds (n + 1) b = [.send, .draw b] ++ rounds n b := by
  simp [rounds, List.replicate_succ]

theorem rounds_split (b : Nat) : ∀ (n i : Nat), i < n → rounds n b = rounds i b ++ .send :: .draw b :: rounds (n - i - 1) b
  | n + 1, 0, _ => by simp [rounds_succ, show rounds 0 b = [] from rfl]
  | n + 1, i + 1, h => by
    rw [rounds_succ, rounds_succ, rounds_split b n i (by omega)]
    simp

theorem length_rounds (n b : Nat) : (rounds n b).length = 2 * n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ]; simp [ih]; omega

theorem sendsIn_rounds (n b : Nat) : sendsIn (rounds n b) (rounds n b).length = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sendsIn, List.take_length] at ih ⊢
    rw [rounds_succ, List.countP_append, ih]; simp [Move.isDraw]; omega


/-! ## Readers -/

/-- **A reader that reads exactly k messages**, whatever they say. -/
def Takes {X : Type} (r : Replies X) (k : Nat) : Prop :=
  ∀ ms x rest, r ms = some (x, rest) → k ≤ ms.length ∧ rest = ms.drop k

section readers
variable {X Y : Type}

theorem bind_reads {r : Replies X} {g : X → Replies Y} {ms : List Message} {y : Y} {rest : List Message}
    (h : (r >>= g) ms = some (y, rest)) : ∃ x ms', r ms = some (x, ms') ∧ g x ms' = some (y, rest) := by
  cases e : r ms with
  | none => simp [bind, StateT.bind, e] at h
  | some p => exact ⟨p.1, p.2, rfl, by simpa [bind, StateT.bind, e] using h⟩

theorem pure_reads {x y : X} {ms rest : List Message} (h : (pure x : Replies X) ms = some (y, rest)) :
    x = y ∧ ms = rest := by
  simpa [pure, StateT.pure] using h

theorem next_reads {f : Format X} {ms : List Message} {x : X} {rest : List Message}
    (h : Replies.next f ms = some (x, rest)) : ∃ m, ms = m :: rest ∧ f.codec.decode m = some x := by
  cases ms with
  | nil => simp [Replies.next] at h
  | cons m ms =>
    simp only [Replies.next] at h
    cases e : f.codec.decode m with
    | none => simp [e] at h
    | some y => simp [e] at h; exact ⟨m, by rw [h.2], by rw [e, h.1]⟩

theorem takes_pure (x : X) : Takes (pure x : Replies X) 0 := fun _ _ _ h => by
  obtain ⟨_, rfl⟩ := pure_reads h; simp

theorem takes_bind {r : Replies X} {g : X → Replies Y} {a b : Nat} (hr : Takes r a) (hg : ∀ x, Takes (g x) b) :
    Takes (r >>= g) (a + b) := fun ms y rest h => by
  obtain ⟨x, ms', e₁, e₂⟩ := bind_reads h
  obtain ⟨l₁, rfl⟩ := hr _ _ _ e₁
  obtain ⟨l₂, rfl⟩ := hg x _ _ _ e₂
  simp only [List.length_drop, List.drop_drop] at l₂ ⊢
  exact ⟨by omega, trivial⟩

theorem takes_next (f : Format X) : Takes (Replies.next f) 1 := fun _ _ _ h => by
  obtain ⟨m, rfl, _⟩ := next_reads h; simp

theorem takes_vectorM {r : Replies X} {k : Nat} (h : Takes r k) : ∀ n, Takes (vectorM r n) (n * k)
  | 0 => by simpa [vectorM] using takes_pure _
  | n + 1 => by
    rw [vectorM, show (n + 1) * k = k + (n * k + 0) by rw [Nat.succ_mul, Nat.add_zero, Nat.add_comm]]
    exact takes_bind h fun _ => takes_bind (takes_vectorM h n) fun _ => takes_pure _

theorem takes_listM {r : Replies X} {k : Nat} (h : Takes r k) : ∀ n, Takes (listM r n) (n * k)
  | 0 => by simpa [listM] using takes_pure _
  | n + 1 => by
    rw [listM, show (n + 1) * k = k + (n * k + 0) by rw [Nat.succ_mul, Nat.add_zero, Nat.add_comm]]
    exact takes_bind h fun _ => takes_bind (takes_listM h n) fun _ => takes_pure _

theorem takes_mapM {A : Type} (g : A → Replies X) (h : ∀ a, ∃ k, Takes (g a) k) :
    ∀ xs : List A, ∃ k, Takes (xs.mapM g) k
  | [] => ⟨0, by simpa using takes_pure _⟩
  | a :: xs => by
    obtain ⟨k, hk⟩ := h a
    obtain ⟨k', hk'⟩ := takes_mapM g h xs
    rw [List.mapM_cons]
    exact ⟨_, takes_bind hk fun _ => takes_bind hk' fun _ => takes_pure _⟩

/-- **A value read at message p** is its message's, the rest after it. -/
theorem next_drop {f : Format X} {ms : List Message} {p : Nat} {x : X} {rest : List Message}
    (h : Replies.next f (ms.drop p) = some (x, rest)) :
    rest = ms.drop (p + 1) ∧ (ms[p]?).bind f.codec.decode = some x := by
  obtain ⟨m, e, d⟩ := next_reads h
  refine ⟨?_, ?_⟩
  · have := congrArg List.tail e
    rw [List.tail_drop] at this
    exact this.symm
  · have := congrArg (·[0]?) e
    simp only [List.getElem?_drop, Nat.add_zero, List.getElem?_cons_zero] at this
    rw [this]; exact d

/-- **n values read one a message from message p** are their messages', the rest after them. -/
theorem vectorM_drop (f : Format X) (ms : List Message) : ∀ (n p : Nat) (v : Fin n → X) (rest : List Message),
    vectorM (Replies.next f) n (ms.drop p) = some (v, rest) →
      rest = ms.drop (p + n) ∧ ∀ i : Fin n, (ms[p + i.val]?).bind f.codec.decode = some (v i)
  | 0, p, v, rest, h => by
    obtain ⟨-, rfl⟩ := pure_reads (by simpa [vectorM] using h)
    exact ⟨rfl, fun i => i.elim0⟩
  | n + 1, p, v, rest, h => by
    rw [vectorM] at h
    obtain ⟨x, ms', e₁, e₂⟩ := bind_reads h
    obtain ⟨xs, ms'', e₃, e₄⟩ := bind_reads e₂
    obtain ⟨hv, rfl⟩ := pure_reads e₄
    subst hv
    obtain ⟨rfl, d⟩ := next_drop e₁
    obtain ⟨rfl, ih⟩ := vectorM_drop f ms n (p + 1) xs ms'' e₃
    refine ⟨by rw [Nat.add_assoc, Nat.add_comm 1 n], fun i => ?_⟩
    cases i using Fin.cases with
    | zero => simpa using d
    | succ i => simpa [Nat.add_assoc, Nat.add_comm 1] using ih i

end readers

/-- Builds a `Takes` for a reader of `next`s, vectors, lists and pairs; leaves what it cannot. -/
macro "takes_step" : tactic => `(tactic| first
  | exact takes_pure _
  | exact takes_next _
  | exact takes_listM (takes_next _) _
  | exact takes_vectorM (takes_next _) _
  | apply takes_bind
  | (intro x; rcases x with ⟨_, _, _⟩; dsimp only)
  | (intro x; rcases x with ⟨_, _⟩; dsimp only)
  | intro _)

end Constructions.FlockTyped
