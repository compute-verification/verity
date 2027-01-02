module

public import Proofs.Constructions.FlockTyped.TurnsLaw

/-! The run of a prover that answers each of its turns from the messages before it: where its answer at each send is the
next message and each draw has its move's width, every move's message comes, the prover's messages and the draws
woven in the moves' order (`chain_weave`), and they split back (`split_weave`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-- The moves' messages: each send the next of ms, each draw the next of ds. -/
def weave : List Move → List Message → List Message → List Message
  | .send :: ts, m :: ms, ds => m :: weave ts ms ds
  | .draw _ :: ts, ms, d :: ds => d :: weave ts ms ds
  | _, _, _ => []

theorem weave_append : ∀ (a b : List Move) (ms ds : List Message), sendCount a ≤ ms.length → drawCount a ≤ ds.length →
    weave (a ++ b) ms ds = weave a ms ds ++ weave b (ms.drop (sendCount a)) (ds.drop (drawCount a))
  | [], _, _, _, _, _ => by simp [weave, sendCount, drawCount]
  | .send :: a, b, m :: ms, ds, hm, hd => by
    rw [sendCount_send] at hm ⊢
    rw [drawCount_send] at hd ⊢
    simp only [List.cons_append, weave, List.drop_succ_cons]
    rw [weave_append a b ms ds (by simp at hm; omega) hd]
  | .send :: a, _, [], _, hm, _ => by rw [sendCount_send] at hm; simp at hm
  | .draw _ :: a, b, ms, d :: ds, hm, hd => by
    rw [sendCount_draw] at hm ⊢
    rw [drawCount_draw] at hd ⊢
    simp only [List.cons_append, weave, List.drop_succ_cons]
    rw [weave_append a b ms ds hm (by simp at hd; omega)]
  | .draw _ :: a, _, _, [], _, hd => by rw [drawCount_draw] at hd; simp at hd

/-- What a prefix of the woven messages splits into. -/
theorem split_weave_prefix : ∀ (a b : List Move) (ms ds : List Message), sendCount a ≤ ms.length →
    drawCount a ≤ ds.length → split (a ++ b) (weave a ms ds) = (ms.take (sendCount a), ds.take (drawCount a))
  | [], b, _, _, _, _ => by cases b <;> simp [weave, split, sendCount, drawCount]
  | .send :: a, b, m :: ms, ds, hm, hd => by
    rw [sendCount_send] at hm ⊢; rw [drawCount_send] at hd ⊢
    simp only [List.cons_append, weave, split, split_weave_prefix a b ms ds (by simpa using hm) hd,
      List.take_succ_cons]
  | .send :: a, _, [], _, hm, _ => by rw [sendCount_send] at hm; simp at hm
  | .draw _ :: a, b, ms, d :: ds, hm, hd => by
    rw [sendCount_draw] at hm ⊢; rw [drawCount_draw] at hd ⊢
    simp only [List.cons_append, weave, split, split_weave_prefix a b ms ds hm (by simpa using hd),
      List.take_succ_cons]
  | .draw _ :: a, _, _, [], _, hd => by rw [drawCount_draw] at hd; simp at hd

theorem split_weave (ts : List Move) (ms ds : List Message) (hm : ms.length = sendCount ts)
    (hd : ds.length = drawCount ts) : split ts (weave ts ms ds) = (ms, ds) := by
  simpa only [List.append_nil, ← hm, ← hd, List.take_length] using split_weave_prefix ts [] ms ds (Nat.le_of_eq hm.symm) (Nat.le_of_eq hd.symm)

theorem drawsBeforeSend_at (a b : List Move) : drawsBeforeSend (a ++ .send :: b) (sendCount a) = drawCount a := by
  have := drawsBeforeSend_append_ge a (.send :: b) 0
  simpa [drawsBeforeSend] using this

section run
variable (f : Nat → List Message → Option Message) (ts₀ : List Move) (ms ds : List Message)

variable (suffix : List Move)
local notation "peer" => fromChallenges (ts₀ ++ suffix) f

private theorem chain_prefix (hm : sendCount ts₀ ≤ ms.length) (hd : drawCount ts₀ ≤ ds.length)
    (answer : ∀ a b, ts₀ = a ++ .send :: b → f (sendCount a) (ds.take (drawCount a)) = ms[sendCount a]?)
    (sized : ∀ a b bits, ts₀ = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) :
    ∀ (b a : List Move) (h : Log), ts₀ = a ++ b → said h = (weave a ms ds).map some →
      (delivered prover h).length = sendCount a →
      said ((actions (sendCount a) (drawCount a) b).foldl (turn peer prover (coinInput ds) []) h) =
        (weave ts₀ ms ds).map some ∧
      (delivered prover ((actions (sendCount a) (drawCount a) b).foldl
        (turn peer prover (coinInput ds) []) h)).length = sendCount ts₀
  | [], a, h, e, s, del => by rw [List.append_nil] at e; subst e; exact ⟨s, del⟩
  | .send :: b, a, h, e, s, del => by
    have lt : sendCount a < ms.length := by
      have := hm; rw [e, sendCount_append, sendCount_send] at this; omega
    obtain ⟨y, hy⟩ : ∃ y, ms[sendCount a]? = some y := ⟨_, List.getElem?_eq_getElem lt⟩
    have made := answer a b e
    rw [hy] at made
    obtain ⟨s', -⟩ := said_next peer prover (coinInput ds) [] s
      (fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ => some m) (y := y) (by
        simp only [beq_self_eq_true, ite_true, fromChallenges, Strategy.turns, List.getLast?_append, List.getLast?_singleton,
          Option.some_or, Option.bind_some, List.length_append, List.length_singleton, Nat.add_sub_cancel, del]
        have le : drawCount a ≤ ds.length := by rw [e, drawCount_append] at hd; omega
        rw [List.tail_cons, e, List.append_assoc, split_weave_prefix _ _ _ _ (Nat.le_of_lt lt) le]
        exact made)
    have del' : (delivered prover (turn peer prover (coinInput ds) [] h
        (fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ => some m))).length = sendCount (a ++ [.send]) := by
      rw [turn_eq, s, show (some ([] : Message) :: (weave a ms ds).map some) = ([] :: weave a ms ds).map some from rfl,
        mapM_map_some]
      simp [delivered, List.filterMap_append, sendCount_append, sendCount_send, ← del, show sendCount [] = 0 from rfl]
    have w : weave a ms ds ++ [y] = weave (a ++ [.send]) ms ds := by
      rw [weave_append a [.send] ms ds (by omega) (by have := hd; rw [e, drawCount_append] at this; omega),
        List.drop_eq_getElem_cons lt, (List.getElem?_eq_some_iff.mp hy).2]
      simp [weave]
    have := chain_prefix hm hd answer sized b (a ++ [.send]) _ (by simp [e]) (by rw [s', w]) del'
    simpa [actions, sendCount_append, sendCount_send, drawCount_append, drawCount_send,
      show sendCount [] = 0 from rfl, show drawCount [] = 0 from rfl] using this
  | .draw bits :: b, a, h, e, s, del => by
    have lt : drawCount a < ds.length := by
      have := hd; rw [e, drawCount_append, drawCount_draw] at this; omega
    obtain ⟨x, hx⟩ : ∃ x, ds[drawCount a]? = some x := ⟨_, List.getElem?_eq_getElem lt⟩
    have size := sized a b bits e
    rw [hx] at size
    obtain ⟨s', -⟩ := said_next peer prover (coinInput ds) [] s
      (fun _ => .issue verifier (.coins (drawCount a), bits)) (y := x) (by
        have ne : (verifier == prover) = false := by decide
        simp only [Local.issue, ne, Bool.false_eq_true, ite_false, Local.respond, PrivateInput.respond, coinInput, hx]
        simp at size
        simp [Message.sized, size, Functor.map])
    have del' : (delivered prover (turn peer prover (coinInput ds) [] h
        (fun _ => .issue verifier (.coins (drawCount a), bits)))).length = sendCount (a ++ [.draw bits]) := by
      rw [turn_eq, s, show (some ([] : Message) :: (weave a ms ds).map some) = ([] :: weave a ms ds).map some from rfl,
        mapM_map_some]
      simp [delivered, List.filterMap_append, sendCount_append, sendCount_draw, ← del, show sendCount [] = 0 from rfl,
        Local.issue, verifier_ne_prover]
    have w : weave a ms ds ++ [x] = weave (a ++ [.draw bits]) ms ds := by
      rw [weave_append a [.draw bits] ms ds (by have := hm; rw [e, sendCount_append] at this; omega) (by omega),
        List.drop_eq_getElem_cons lt, (List.getElem?_eq_some_iff.mp hx).2]
      simp [weave]
    have := chain_prefix hm hd answer sized b (a ++ [.draw bits]) _ (by simp [e]) (by rw [s', w]) del'
    simpa [actions, sendCount_append, sendCount_draw, drawCount_append, drawCount_draw,
      show sendCount [] = 0 from rfl, show drawCount [] = 0 from rfl] using this

/-- Each reply sees exactly the earlier challenges. No hypothesis on
the reply function at any other history is required. -/
theorem chain_weave (hm : sendCount ts₀ ≤ ms.length) (hd : drawCount ts₀ ≤ ds.length)
    (answer : ∀ a b, ts₀ = a ++ .send :: b → f (sendCount a) (ds.take (drawCount a)) = ms[sendCount a]?)
    (sized : ∀ a b bits, ts₀ = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) :
    chainMessages ts₀ (fromChallenges ts₀ f) ds = (weave ts₀ ms ds).map some := by
  have run := (chain_prefix f ts₀ ms ds [] hm hd answer sized ts₀ [] [] rfl
    (by simp [said, weave]) (by simp [delivered]; rfl)).1
  rw [List.append_nil] at run
  exact run

end run

section replay
variable (σ : Strategy) (d : List Message)

/-- A turn of a run whose every message comes: its reply is the next message, and the log holds it. -/
theorem said_first {a : ∀ n, Local Ask n} {as : List (∀ n, Local Ask n)} {h : Log} {hs ms : List Message}
    (pre : said h = hs.map some)
    (all : said ((a :: as).foldl (turn σ prover (coinInput d) []) h) = (hs ++ ms).map some) :
    ∃ m ms', ms = m :: ms' ∧ reply σ prover (coinInput d) [] h a = some m ∧
      said (turn σ prover (coinInput d) [] h a) = (hs ++ [m]).map some := by
  obtain ⟨u, eq, -⟩ := turns_append σ prover (coinInput d) [] as (turn σ prover (coinInput d) [] h a)
  rw [List.foldl_cons, eq, said_append, said_turn, pre, List.append_assoc, List.map_append] at all
  have rest := List.append_cancel_left all
  cases ms with
  | nil => simp at rest
  | cons m ms' =>
    have first : reply σ prover (coinInput d) [] h a = some m := by
      simpa using congrArg List.head? rest
    exact ⟨m, ms', rfl, first, by rw [said_turn, pre, first]; simp⟩

theorem replay_from (sent : List Message) : ∀ (ts : List Move) (r k : Nat) (h : Log) (hs ms : List Message),
    said h = hs.map some → sent.drop (delivered prover h).length = (split ts ms).1 →
    said ((actions r k ts).foldl (turn σ prover (coinInput d) []) h) = (hs ++ ms).map some →
    (actions r k ts).foldl (turn (Strategy.turns fun i _ => sent[i]?) prover (coinInput d) []) h =
      (actions r k ts).foldl (turn σ prover (coinInput d) []) h
  | [], _, _, _, _, _, _, _, _ => rfl
  | t :: ts, r, k, h, hs, ms, pre, left, all => by
    have args : (some ([] : Message) :: said h).mapM id = some ([] :: hs) := by
      rw [pre]; exact mapM_map_some ([] :: hs)
    cases t with
    | send =>
      obtain ⟨m, ms, rfl, first, st⟩ := said_first σ d pre all
      have next : sent[(delivered prover h).length]? = some m := by
        have := congrArg List.head? left
        simpa [split] using this
      have same : turn (Strategy.turns fun i _ => sent[i]?) prover (coinInput d) [] h
          (fun _ => .atParty prover (.ask (.reply r)) fun m _ => some m) =
          turn σ prover (coinInput d) [] h (fun _ => .atParty prover (.ask (.reply r)) fun m _ => some m) := by
        rw [turn_eq, turn_eq, first, reply, StateT.run, record_fst, args]
        simp [Strategy.turns, next]
      simp only [actions, List.foldl_cons, same] at all ⊢
      refine replay_from sent ts (r + 1) k _ (hs ++ [m]) ms st ?_ (by rw [all]; simp)
      rw [turn_eq, Strategy.delivered_append, args]
      simp only [split] at left
      rw [List.length_append, ← List.drop_drop, left]
      simp [delivered]
    | draw bits =>
      obtain ⟨m, ms, rfl, first, st⟩ := said_first σ d pre all
      have same : turn (Strategy.turns fun i _ => sent[i]?) prover (coinInput d) [] h
          (fun _ => .issue verifier (.coins k, bits)) =
          turn σ prover (coinInput d) [] h (fun _ => .issue verifier (.coins k, bits)) := by
        rw [turn_eq, turn_eq, reply, reply, StateT.run, StateT.run, record_fst, record_fst]
        simp [Local.issue, verifier_ne_prover]
      simp only [actions, List.foldl_cons, same] at all ⊢
      refine replay_from sent ts r (k + 1) _ (hs ++ [m]) ms st ?_ (by rw [all]; simp)
      rw [turn_eq, Strategy.delivered_append, args]
      simpa [split, delivered, Local.issue, verifier_ne_prover] using left

/-- **A replayed run is the run**: where every message of σ's run comes, the prover that sends σ's messages of that run,
turn by turn, has the same messages, so the same response read from them, and the same verdict of any decision. A
candidate for `Common`. -/
theorem replay_run (ts : List Move) {ms : List Message} (run : chainMessages ts σ d = ms.map some) :
    let replayed := Strategy.turns fun i _ => (split ts ms).1[i]?
    chainMessages ts replayed d = chainMessages ts σ d ∧
      ∀ decide, verdictRun ts decide replayed d = verdictRun ts decide σ d := by
  have same : chainMessages ts (Strategy.turns fun i _ => (split ts ms).1[i]?) d = chainMessages ts σ d :=
    congrArg said (replay_from σ d (split ts ms).1 ts 0 0 [] [] ms rfl rfl run)
  refine ⟨same, fun decide => ?_⟩
  unfold verdictRun converse
  rw [chain_verdict verifier_ne_prover (actions 0 0 ts) _ run,
    chain_verdict verifier_ne_prover (actions 0 0 ts) _ (same.trans run)]

end replay

/-! ## The run of a prover that refuses -/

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

section stop
variable (f : Nat → List Message → Option Message) (ms ds : List Message)

/-- **A prover that refuses at a send leaves its message missing**: where it answers each send before the moves a with
the next of ms, each draw of ds has its move's width, and it refuses at the send after a. -/
theorem chain_stop (a b : List Move) (hm : sendCount a ≤ ms.length) (hd : drawCount a ≤ ds.length)
    (answer : ∀ a' b', a = a' ++ .send :: b' → f (sendCount a') (ds.take (drawCount a')) = ms[sendCount a']?)
    (sized : ∀ a' b' bits, a = a' ++ .draw bits :: b' → (ds[drawCount a']?).map List.length = some bits)
    (refuse : f (sendCount a) (ds.take (drawCount a)) = none) :
    (chainMessages (a ++ .send :: b) (fromChallenges (a ++ .send :: b) f) ds).mapM id = none := by
  let p := fromChallenges (a ++ .send :: b) f
  obtain ⟨run, del⟩ := chain_prefix f a ms ds (.send :: b) hm hd answer sized a [] [] rfl (by simp [said, weave])
    (by simp [delivered]; rfl)
  simp only [sendCount, drawCount, List.countP_nil] at run del
  let h₁ := (actions 0 0 a).foldl (turn p prover (coinInput ds) []) []
  have reply_none : reply p prover (coinInput ds) [] h₁
      (fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ => some m) = none := by
    have args : (some ([] : Message) :: said h₁).mapM id = some ([] :: weave a ms ds) := by
      rw [run]; exact mapM_map_some ([] :: weave a ms ds)
    rw [reply, StateT.run, record_fst, args, Option.bind_some]
    simp only [beq_self_eq_true, ite_true, p, fromChallenges, Strategy.turns, List.getLast?_append, List.getLast?_singleton,
      Option.some_or, Option.bind_some, List.length_append, List.length_singleton, Nat.add_sub_cancel]
    rw [show (delivered prover h₁).length = sendCount a from del, List.tail_cons,
      split_weave_prefix _ _ _ _ hm hd]
    exact refuse
  change (chainMessages _ p ds).mapM id = none
  unfold chainMessages
  rw [actions_append, List.foldl_append]
  simp only [Nat.zero_add, actions, List.foldl_cons]
  obtain ⟨t, eq, -⟩ := turns_append p prover (coinInput ds) [] (actions (sendCount a + 1) (drawCount a) b)
    (turn p prover (coinInput ds) [] h₁ fun _ => .atParty prover (.ask (.reply (sendCount a))) fun m _ =>
      some m)
  rw [eq, said_append, said_turn, reply_none]
  simp [List.mapM_append]

end stop

end Constructions.FlockTyped
