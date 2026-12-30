import constructions.FlockTyped.Turns

/-! A conversation's run against any prover, on Common's chain: its first t + 1 messages read only the draws among its
first t + 1 moves (`order_law`). -/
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
