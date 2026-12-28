import Proofs.Flock.Argument.Spot.Strategy
import Proofs.Flock.Argument.Spot.Shape
import Proofs.Flock.Argument.Spot.Simulate

/-!
# A strategy of the composed graph as a stage-two message and session strategies

Statements about ONE execution, then the count. `session_heard`: Core's run of Flock's session against a strategy
writes the messages `ms` whenever each coins turn's coins are `ms`'s and the strategy's reply at each reply turn is
`ms`'s. `accepted_run`: an accepted run of the composed graph, message by message. `factored`: every strategy `τ` of
the composed graph is the stage-two message `stageReply` and the session strategies `sessionOf`, which replay `τ` on
a tape that holds what Flock's session has shown; a strategy reads no later coin (`reply_same`). What is asked of
Core's `normalize` is `Projects`. `two_stage_core_table_strategy` is the count for every strategy.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security

/-- One action of a graph with its wires named once, on a strategy's run. -/
theorem splay_readWired {I : Inputs} (σ : Strategy) (p : Party) (input : Nat → Provider I Id) {k : Nat}
    {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k) (act : Action I deps.length) (w : Fin k → S)
    (rest : Dataflow (Action I) WireFn (S ⊕ Unit) O) (x : S → Option Message) (h0 : Log) :
    (σ.play p input (readWired deps early act w rest) x).run h0 =
      (σ.play p input rest (Sum.elim x fun _ =>
          ((deps.map (look (x ∘ w))).mapM id).bind fun xs =>
            if act.party == p then σ (delivered p h0 ++ [xs]) else act.respond (input (nextTurn h0 act.party)) xs)).run
        (h0 ++ [.turn (nextTurn h0 act.party) act.party ((deps.map (look (x ∘ w))).mapM id)
          (((deps.map (look (x ∘ w))).mapM id).bind fun xs =>
            if act.party == p then σ (delivered p h0 ++ [xs]) else act.respond (input (nextTurn h0 act.party)) xs)]) := by
  have args : (List.ofFn fun j : Fin deps.length => x (w
      ((⟨(deps.attach.map fun j => (⟨j.1, early j.1 j.2⟩ : Fin k)).toArray, by simp⟩ :
        Vector (Fin k) deps.length).get j))) = deps.map (look (x ∘ w)) := by
    apply List.ext_getElem
    · simp
    · intro i h₁ h₂
      simp [Vector.get, look, early _ (List.getElem_mem _)]
  unfold Strategy.play readWired interactFlow
  simp only [Dataflow.foldM, Function.comp_def]
  rw [args]
  rfl

theorem results_concat (h : Log) (i : Nat) (q : Party) (args : Option (List Message)) (y : Option Message) :
    results (h ++ [.turn i q args y]) = results h ++ [y] := by
  simp [results]

/-- **ONE run of Flock's turns against a strategy writes `ms`**, from position `i` on a log and a scope that hold
`ms` up to `i`, whenever each coins turn's coins, at their width, and the strategy's reply at each reply turn are
`ms`'s. The coins are `coin` at every one of the verifier's turns. -/
theorem session_results (turns : List Turn) (check : List Message → Bool) (σ : Strategy) (coin : Nat → Option Message)
    (input : Nat → Provider Ask Id) (coins : ∀ k i, input k (Ask.coins i) = coin i) (ms : List Message)
    (len : ms.length = turns.length)
    (each : ∀ (j : Nat) (t : Turn), turns[j]? = some t → match t with
      | .coins bits => ((coin j).bind fun c => if c.length = bits then some c else none) = ms[j]?
      | .reply => σ (earlier turns (ms.take j) ++ [ms.take j]) = ms[j]?) :
    ∀ (ts : List Turn) (i : Nat) {S : Type} (w : Fin (0 + i) → S) (x : S → Option Message) (h0 : Log)
      (pre : List Turn), turns = pre ++ ts → pre.length = i →
      (List.range (0 + i)).map (look (x ∘ w)) = (ms.take i).map some → results h0 = (ms.take i).map some →
      delivered "prover" h0 = earlier turns (ms.take i) →
      (results ((σ.play "prover" input (turnsWired [] 0 (fun _ h => nomatch h) check i w ts) x).run h0).2).take
        ms.length = ms.map some
  | [], i, S, w, x, h0, pre, split, at_, wires, sofar, _ => by
    have full : i = ms.length := by rw [len, split, List.append_nil, at_]
    subst full
    unfold turnsWired
    rw [splay_readWired]
    change (results (h0 ++ [_])).take ms.length = _
    rw [results_concat, sofar, List.take_length, List.take_left']
    simp
  | t :: ts, i, S, w, x, h0, pre, split, at_, wires, sofar, sent => by
    have here : turns[i]? = some t := by rw [split, ← at_]; simp
    have lt : i < ms.length := by
      rw [len, split, List.length_append, at_]; simp
    obtain ⟨m, hm⟩ : ∃ m, ms[i]? = some m := ⟨_, List.getElem?_eq_getElem lt⟩
    have grow : ms.take (i + 1) = ms.take i ++ [m] := by rw [List.take_add_one, hm]; rfl
    have leni : (ms.take i).length = pre.length := by rw [List.length_take, at_]; omega
    unfold turnsWired
    rw [splay_readWired]
    have step := each i t here
    cases t with
    | reply =>
      have reads : Turn.reads [] 0 i .reply = List.range (0 + i) := by simp [Turn.reads, List.range_eq_range']
      have args : ((Turn.reads [] 0 i .reply).map (look (x ∘ w))).mapM id = some (ms.take i) := by
        rw [reads]; exact mapM_id_some.mpr wires
      have reply : Option.bind (((Turn.reads [] 0 i .reply).map (look (x ∘ w))).mapM id) (fun xs =>
          if (Turn.action 0 i .reply (k := (Turn.reads [] 0 i .reply).length)).party == "prover" then
            σ (delivered "prover" h0 ++ [xs])
          else (Turn.action 0 i .reply (k := (Turn.reads [] 0 i .reply).length)).respond
            (input (nextTurn h0 (Turn.action 0 i .reply (k := (Turn.reads [] 0 i .reply).length)).party)) xs) =
          some m := by
        rw [args]
        show σ (delivered "prover" h0 ++ [ms.take i]) = some m
        rw [sent]
        simpa [hm] using step
      rw [reply, args]
      refine session_results turns check σ coin input coins ms len each ts (i + 1) (wired w) _ _ (pre ++ [.reply])
        (by simp [split]) (by simp [at_]) ?_ ?_ ?_
      · change List.map (look ((Sum.elim x fun _ => some m) ∘ wired w)) (List.range ((0 + i) + 1)) = _
        rw [look_wired, wires, grow]; simp
      · rw [results_concat, sofar, grow]; simp
      · rw [Strategy.delivered_append, sent, grow, earlier_concat split leni m]
        simp [delivered, own, Turn.action]
    | coins bits =>
      have known : ∀ j, j < 0 + i → ∃ z, look (x ∘ w) j = some z := by
        intro j hj
        have := congrArg (fun l => l[j]?) wires
        simp only [List.getElem?_map, List.getElem?_range hj, Option.map_some] at this
        cases hz : (ms.take i)[j]? with
        | none => rw [hz] at this; simp at this
        | some z => exact ⟨z, by rw [hz] at this; simpa using this⟩
      have all : ∀ deps : List Nat, (∀ j ∈ deps, j < 0 + i) →
          ∃ zs, (deps.map (look (x ∘ w))).mapM id = some zs := by
        intro deps
        induction deps with
        | nil => exact fun _ => ⟨[], rfl⟩
        | cons j deps ih =>
          intro small
          obtain ⟨z, hz⟩ := known j (small j (by simp))
          obtain ⟨zs, hzs⟩ := ih fun j' mem => small j' (by simp [mem])
          exact ⟨z :: zs, by simp [List.mapM_cons, hz, hzs]⟩
      obtain ⟨zs, args⟩ := all _ (Turn.reads_lt (seen := []) (fun _ h => nomatch h) i (.coins bits))
      have reply : Option.bind (((Turn.reads [] 0 i (.coins bits)).map (look (x ∘ w))).mapM id) (fun xs =>
          if (Turn.action 0 i (.coins bits) (k := (Turn.reads [] 0 i (.coins bits)).length)).party == "prover" then
            σ (delivered "prover" h0 ++ [xs])
          else (Turn.action 0 i (.coins bits) (k := (Turn.reads [] 0 i (.coins bits)).length)).respond
            (input (nextTurn h0
              (Turn.action 0 i (.coins bits) (k := (Turn.reads [] 0 i (.coins bits)).length)).party)) xs) =
          some m := by
        rw [args]
        show ((input (nextTurn h0 "verifier") (Ask.coins (0 + i)) : Option Message).bind
          fun c => if c.length = bits then some c else none) = some m
        rw [coins]
        simpa [hm] using step
      rw [reply, args]
      refine session_results turns check σ coin input coins ms len each ts (i + 1) (wired w) _ _
        (pre ++ [.coins bits]) (by simp [split]) (by simp [at_]) ?_ ?_ ?_
      · change List.map (look ((Sum.elim x fun _ => some m) ∘ wired w)) (List.range ((0 + i) + 1)) = _
        rw [look_wired, wires, grow]; simp
      · rw [results_concat, sofar, grow]; simp
      · rw [Strategy.delivered_append, sent, grow, earlier_concat split leni m]
        change _ ++ delivered "prover" [.turn _ "verifier" _ _] = _
        rw [delivered_other (by decide)]
        rfl

theorem mapM_some {α β : Type} (f : α → Option β) (g : α → β) : ∀ l : List α, (∀ a ∈ l, f a = some (g a)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    simp [List.mapM_cons, h a (by simp), mapM_some f g l fun b mem => h b (by simp [mem])]

/-- **ONE run of a profile's graph against a strategy writes `ms`**: `heard` is `ms`'s entries whenever each coins
turn's coins, at their width, and the strategy's reply at each reply turn are `ms`'s. -/
theorem session_heard (o : Verity.Flock.Argument.Ops) (s : Setting) (φ : Message) (σ : Strategy) (ω : Live s)
    (ms : List Message) (len : ms.length = s.schedule.turns.length)
    (each : ∀ (j : Nat) (t : Turn), s.schedule.turns[j]? = some t → match t with
      | .coins bits => ((coinAt s φ ω j).bind fun c => if c.length = bits then some c else none) = ms[j]?
      | .reply => σ (earlier s.schedule.turns (ms.take j) ++ [ms.take j]) = ms[j]?) :
    heard o s φ σ ω = entries 0 s.schedule.turns ms := by
  have taken := session_results s.schedule.turns (fun ms => (decisionWith o s ms).isOk) σ (coinAt s φ ω)
    (fun _ => FlockArgument.coins s φ ω) (fun _ _ => rfl) ms len each s.schedule.turns 0 (fun j => j)
    (some ∘ Fin.elim0) [] [] rfl rfl (by simp) (by simp [results]) (by simp [delivered, earlier_nil])
  have run : playAtWith o s φ σ ω = (σ.play "prover" (fun _ => FlockArgument.coins s φ ω) (graphWith o s)
      (some ∘ Fin.elim0)).run [] := Strategy.play_answers σ "prover" _ _ _
  have all : (List.range s.schedule.turns.length).mapM
      (fun k => (results (playAtWith o s φ σ ω).2)[k]?.join) =
      some ((List.range s.schedule.turns.length).map fun k => ms[k]?.getD []) := by
    refine mapM_some _ _ _ fun k mem => ?_
    have lt : k < ms.length := by rw [len]; exact List.mem_range.mp mem
    have at_ := congrArg (fun l => l[k]?) taken
    simp only [List.getElem?_take, lt, ite_true, List.getElem?_map, List.getElem?_eq_getElem lt,
      Option.map_some] at at_
    have joined := congrArg Option.join at_
    rw [run]
    show ((results _)[k]?).join = some (ms[k]?.getD [])
    rw [List.getElem?_eq_getElem lt, Option.getD_some]
    exact joined
  have back : ((List.range s.schedule.turns.length).map fun k => ms[k]?.getD []) = ms := by
    apply List.ext_getElem
    · simp [len]
    · intro k h₁ h₂
      simp [List.getElem?_eq_getElem h₂]
  unfold heard
  rw [all, back]

/-! ## The verifier's tape and the session's turns, by position -/

/-- The position a request names. -/
def position : {q : Party} → {α : Type} → Ask q α → Nat
  | _, _, .reply i => i
  | _, _, .coins i => i

/-- A request of the verifier's is for coins. -/
theorem ask_coins (c : Ask "verifier" Message) : c = Ask.coins (position c) := by
  have all : ∀ {q : Party} {α : Type} (c : Ask q α), q = "verifier" → HEq c (Ask.coins (position c)) := by
    intro q α c
    cases c with
    | reply i => exact fun h => absurd h (by decide)
    | coins i => exact fun _ => HEq.rfl
  exact eq_of_heq (all c rfl)

theorem tape_zero (x y : Message) (coin : Nat → Option Message) (c : Ask "verifier" Message) :
    tape x y coin 0 c = some x := by
  rw [ask_coins c]; rfl

theorem tape_one (x y : Message) (coin : Nat → Option Message) (c : Ask "verifier" Message) :
    tape x y coin 1 c = some y := by
  rw [ask_coins c]; rfl

theorem tape_coins (x y : Message) (coin : Nat → Option Message) (k i : Nat) :
    tape x y coin (k + 2) (Ask.coins i) = coin i := rfl

theorem sized_some {c : Option Message} {w : Nat} {z : Message} (h : c.bind (Move.sized w) = some z) :
    c = some z ∧ z.length = w := by
  obtain ⟨m, rfl, sz⟩ := Option.bind_eq_some_iff.mp h
  unfold Move.sized at sz
  split at sz
  · cases sz; exact ⟨rfl, ‹_›⟩
  · cases sz

/-- The turn of the compiled graph a turn of Flock's session at position `pos` is. -/
def kindOf (pos : Nat) : Turn → Kind Ask "verifier"
  | .reply => none
  | .coins bits => some (Ask.coins pos, bits)

theorem kindsOf_get : ∀ (turns : List Turn) (i j : Nat), (kindsOf i turns)[j]? = turns[j]?.map (kindOf (i + j))
  | [], _, _ => by simp [kindsOf]
  | .reply :: turns, i, 0 => by simp [kindsOf, kindOf]
  | .coins bits :: turns, i, 0 => by simp [kindsOf, kindOf]
  | .reply :: turns, i, j + 1 => by
    simp only [kindsOf, List.getElem?_cons_succ, kindsOf_get turns (i + 1) j]
    rw [show i + 1 + j = i + (j + 1) by omega]
  | .coins bits :: turns, i, j + 1 => by
    simp only [kindsOf, List.getElem?_cons_succ, kindsOf_get turns (i + 1) j]
    rw [show i + 1 + j = i + (j + 1) by omega]

theorem kindsOf_length : ∀ (turns : List Turn) (i : Nat), (kindsOf i turns).length = turns.length
  | [], _ => rfl
  | .reply :: turns, i => by simp [kindsOf, kindsOf_length turns]
  | .coins bits :: turns, i => by simp [kindsOf, kindsOf_length turns]

/-- The deliveries before a turn that is delivered `xs` are as many as the replies among the turns before it. -/
theorem slots_length (xs : List Message) : ∀ (turns : List Turn) (start : Nat),
    ((turns.zipIdx start).filterMap (slot xs)).length =
      ((kindsOf start turns).take (xs.length - start)).countP Option.isNone
  | [], _ => by simp [kindsOf]
  | .coins bits :: turns, start => by
    rw [List.zipIdx_cons, List.filterMap_cons]
    simp only [slot, kindsOf]
    rw [slots_length xs turns (start + 1)]
    by_cases lt : start < xs.length
    · rw [show xs.length - start = (xs.length - (start + 1)) + 1 by omega, List.take_succ_cons]
      simp
    · rw [show xs.length - start = 0 by omega, show xs.length - (start + 1) = 0 by omega]
      simp
  | .reply :: turns, start => by
    rw [List.zipIdx_cons, List.filterMap_cons]
    simp only [slot, kindsOf]
    by_cases lt : start < xs.length
    · rw [ite_eq_left_of_eq_true _ _ (eq_true lt), List.length_cons, slots_length xs turns (start + 1),
        show xs.length - start = (xs.length - (start + 1)) + 1 by omega, List.take_succ_cons]
      simp
    · rw [ite_eq_right_of_eq_false _ _ (eq_false lt), slots_short (start + 1) turns (by omega), show xs.length - start = 0 by omega]
      simp

theorem earlier_length (turns : List Turn) (xs : List Message) :
    (earlier turns xs).length = ((kindsOf 0 turns).take xs.length).countP Option.isNone :=
  slots_length xs turns 0

/-! ## An accepted run of the composed graph -/

/-- The stage-two message of the strategy `τ` of the composed graph `g` after the first challenge message `x`: its
reply at its first turn, on a tape that holds `x` and nothing else. -/
def stageReply (g : Graph Ask 1) (d : Message) (τ : Strategy) (x : Message) : Message :=
  ((τ.answers "prover" (tape x [] fun _ => none) g fun _ => some d).reply 0).getD []

/-- The session strategy of `τ` after the challenge messages `x` and `y`: on the deliveries `D` of Flock's session,
its reply at its turn `D.length` of the composed graph, on a tape that holds `x`, `y` and the session's messages the
last delivery shows. -/
def sessionOf (g : Graph Ask 1) (d : Message) (τ : Strategy) (x y : Message) : Strategy := fun D =>
  (τ.answers "prover" (tape x y fun i => D.getLast?.bind (·[i]?)) g fun _ => some d).reply D.length

/-- **ONE accepted run of the composed graph, read message by message.** The source's turns are the first challenge,
a reply, the second challenge, Flock's turns, then any others. If Core's run of the graph against `τ`, on the tape of
`x`, `y` and `coin`, returns the verdict one, its padded transcript `xs` is canonical, starts with `x`, `τ`'s
stage-two message and `y`, and its next messages `ms`, one for each of Flock's turns, are the coins at each coins
turn and the session strategy's reply at each reply turn. -/
theorem accepted_run {src : Interaction Ask "prover" "verifier" (Fin 1) Unit} {g : Graph Ask 1}
    (prepared : (normalize src).graph = .ok g) {first second : Ask "verifier" Message × Nat} {turns : List Turn}
    {more : List (Kind Ask "verifier")}
    (shape : kinds src = some first :: none :: some second :: (kindsOf 0 turns ++ more))
    (τ : Strategy) (d x y : Message) (coin : Nat → Option Message)
    (yes : ((play (τ.answers "prover" (tape x y coin) g fun _ => some d) g fun _ => some d).run []).1 () =
      some [true]) :
    ∃ xs : List Message,
      Normalize.projected (normalize src)
          ((play (τ.answers "prover" (tape x y coin) g fun _ => some d) g fun _ => some d).run []).2 =
        some (d, (normalize src).project (d :: xs)) ∧
      (normalize src).canonical (d :: xs) = true ∧
      xs[0]? = some x ∧ xs[1]? = some (stageReply g d τ x) ∧ xs[2]? = some y ∧
      ((xs.drop 3).take turns.length).length = turns.length ∧
      ∀ (j : Nat) (t : Turn), turns[j]? = some t → match t with
        | .coins bits => ((coin j).bind fun c => if c.length = bits then some c else none) =
            ((xs.drop 3).take turns.length)[j]?
        | .reply => sessionOf g d τ x y (earlier turns (((xs.drop 3).take turns.length).take j) ++
            [((xs.drop 3).take turns.length).take j]) = ((xs.drop 3).take turns.length)[j]? := by
  obtain ⟨seg, vals, run, -, eq⟩ := graph_turns (p := "prover")
    (τ.answers "prover" (tape x y coin) g fun _ => some d) rfl (by decide) (normalize src) prepared (fun _ => some d)
  have one : List.ofFn (fun _ : Fin 1 => some d) = [some d] := by simp
  rw [one] at run eq
  have log := congrArg Prod.snd eq
  have out := congrFun (congrArg Prod.fst eq) ()
  simp only at log out
  rw [out] at yes
  obtain ⟨full, given, verdict⟩ := Option.map_eq_some_iff.mp yes
  have all := mapM_id_some.mp given
  cases full with
  | nil => simp at all
  | cons d' xs =>
    simp only [List.singleton_append, List.map_cons, List.cons.injEq, Option.some.injEq] at all
    obtain ⟨rfl, rfl⟩ := all
    have decided : (normalize src).decide (d :: xs) = true := by simpa using verdict
    have canonical : (normalize src).canonical (d :: xs) = true := (normalize src).canonical_of_decide _ decided
    have ne : ("prover" : Party) ≠ "verifier" := by decide
    have run' : Turns (τ.answers "prover" (tape x y coin) g fun _ => some d) "prover" "verifier"
        (some first :: none :: some second :: (kindsOf 0 turns ++ more)) [some d] [] seg (xs.map some) := by
      rw [← shape]; exact run
    refine ⟨xs, ?_, canonical, ?_⟩
    · have last : ((play (τ.answers "prover" (tape x y coin) g fun _ => some d) g fun _ => some d).run []).2.getLast? =
          some (.turn (nextTurn seg "verifier") "verifier" (some (d :: xs)) (some [true])) := by
        rw [log, given]; simp [decided]
      simp [Normalize.projected, last, guard, Normalized.canonical, (normalize src).canonical_of_decide _ decided]
    · obtain ⟨L, hL⟩ : ∃ L, L =
          ((play (τ.answers "prover" (tape x y coin) g fun _ => some d) g fun _ => some d).run []).2 := ⟨_, rfl⟩
      rw [← hL] at log
      have segL : ∀ (k : Nat) (e : Delivery), seg[k]? = some e → L[k]? = some e ∧ L.take k = seg.take k := by
        intro k e at_
        have lt := (List.getElem?_eq_some_iff.mp at_).1
        rw [log]
        exact ⟨by rw [List.getElem?_append_left lt]; exact at_, List.take_append_of_le_length (Nat.le_of_lt lt)⟩
      have total : xs.length = (kindsOf 0 turns ++ more).length + 3 := by
        have := run'.length
        simpa using this
      have mlen : ((xs.drop 3).take turns.length).length = turns.length := by
        rw [List.length_take, List.length_drop, total, List.length_append, kindsOf_length]; omega
      have kat : ∀ (j : Nat) (t : Turn), turns[j]? = some t →
          (some first :: none :: some second :: (kindsOf 0 turns ++ more))[j + 3]? = some (kindOf j t) := by
        intro j t is_
        have lt : j < (kindsOf 0 turns).length := by
          rw [kindsOf_length]; exact (List.getElem?_eq_some_iff.mp is_).1
        show (kindsOf 0 turns ++ more)[j]? = _
        rw [List.getElem?_append_left lt, kindsOf_get, is_]; simp
      have mat : ∀ j, j < turns.length → ((xs.drop 3).take turns.length)[j]? = xs[j + 3]? := by
        intro j lt
        rw [List.getElem?_take_of_lt lt, List.getElem?_drop, Nat.add_comm]
      have cnt : ∀ j, ((some first :: none :: some second :: (kindsOf 0 turns ++ more)).take (j + 3)).countP
          Option.isSome = ((kindsOf 0 turns ++ more).take j).countP Option.isSome + 2 := by
        intro j; simp [List.take_succ_cons]
      have cntN : ∀ j, ((some first :: none :: some second :: (kindsOf 0 turns ++ more)).take (j + 3)).countP
          Option.isNone = ((kindsOf 0 turns ++ more).take j).countP Option.isNone + 1 := by
        intro j; simp [List.take_succ_cons]
      have coinAt' : ∀ (j bits : Nat), turns[j]? = some (.coins bits) →
          ∃ z, xs[j + 3]? = some z ∧ coin j = some z ∧ z.length = bits := by
        intro j bits is_
        obtain ⟨z, vz, cz, -⟩ := run'.read_coins ne (k := j + 3) (slot := (Ask.coins j, bits)) (kat j _ is_)
        rw [cnt] at cz
        have h := sized_some cz
        exact ⟨z, vz, h.1, h.2⟩
      -- the stage messages
      obtain ⟨z0, v0, c0, -⟩ := run'.read_coins ne (k := 0) (slot := first) rfl
      have x0 : (tape x y coin 0 first.1 : Option Message) = some z0 := (sized_some c0).1
      rw [tape_zero] at x0
      obtain rfl := Option.some.inj x0
      obtain ⟨z2, v2, c2, -⟩ := run'.read_coins ne (k := 2) (slot := second) rfl
      have x2 : (tape x y coin 1 second.1 : Option Message) = some z2 := (sized_some c2).1
      rw [tape_one] at x2
      obtain rfl := Option.some.inj x2
      obtain ⟨i1, a1, z1, at1, v1, np1⟩ := run'.read_reply ne (k := 1) rfl
      have r1 := reply_same τ (p := "prover") (v := "verifier") (by decide) (normalize src) prepared
        (tape x y coin) (tape x [] fun _ => none) (fun _ => some d) (m := 1) (i := i1) (xs := a1) (y := some z1)
        (by rw [← hL]; exact (segL 1 _ at1).1)
        (by
          intro k slot klt is_
          obtain rfl : k = 0 := by omega
          exact (tape_zero _ _ _ _).trans (tape_zero _ _ _ _).symm)
      rw [← hL, (segL 1 _ at1).2, np1] at r1
      refine ⟨v0, ?_, v2, mlen, ?_⟩
      · rw [v1]
        have : (τ.answers "prover" (tape x [] fun _ => none) g fun _ => some d).reply 0 = some z1 := r1
        simp [stageReply, this]
      · intro j t is_
        have lt : j < turns.length := (List.getElem?_eq_some_iff.mp is_).1
        cases t with
        | coins bits =>
          obtain ⟨z, vz, cz, len⟩ := coinAt' j bits is_
          show ((coin j).bind fun c => if c.length = bits then some c else none) = _
          rw [mat j lt, vz, cz]
          simp [len]
        | reply =>
          obtain ⟨i, args, z, at_, vz, np⟩ := run'.read_reply ne (k := j + 3) (kat j _ is_)
          rw [cntN] at np
          have short : (((xs.drop 3).take turns.length).take j).length = j := by
            rw [List.length_take, mlen]; omega
          have seglen : j + 3 < seg.length := (List.getElem?_eq_some_iff.mp at_).1
          have rs := reply_same τ (p := "prover") (v := "verifier") (by decide) (normalize src) prepared
            (tape x y coin)
            (tape x y fun i => (some (((xs.drop 3).take turns.length).take j)).bind (·[i]?))
            (fun _ => some d) (m := j + 3) (i := i) (xs := args) (y := some z)
            (by rw [← hL]; exact (segL _ _ at_).1)
            (by
              intro k slot klt is_k
              rw [show kinds (normalize src).source = _ from shape] at is_k
              obtain ⟨zk, vk, ck, nvk⟩ := run'.read_coins ne is_k
              have tk : L.take k = seg.take k := by
                rw [log]; exact List.take_append_of_le_length (by omega)
              rw [← hL, tk, nvk]
              rcases k with _ | _ | _ | k
              · exact (tape_zero _ _ _ _).trans (tape_zero _ _ _ _).symm
              · simp at is_k
              · exact (tape_one _ _ _ _).trans (tape_one _ _ _ _).symm
              · have kj : k < j := by omega
                have inner : (kindsOf 0 turns ++ more)[k]? = some (some slot) := is_k
                rw [List.getElem?_append_left (by rw [kindsOf_length]; omega), kindsOf_get] at inner
                obtain ⟨t', ht', hk⟩ := Option.map_eq_some_iff.mp inner
                cases t' with
                | reply => simp [kindOf] at hk
                | coins bits' =>
                  simp only [kindOf, Option.some.injEq, Nat.zero_add] at hk
                  subst hk
                  obtain ⟨z', vz', cz', -⟩ := coinAt' k bits' ht'
                  rw [cnt]
                  show ((some (((xs.drop 3).take turns.length).take j)).bind (·[k]?)) = coin k
                  rw [cz']
                  simp [kj, mat k (by omega), vz'])
          rw [← hL, (segL _ _ at_).2, np, List.take_append_of_le_length (by rw [kindsOf_length]; omega)] at rs
          show sessionOf g d τ x y (earlier turns (((xs.drop 3).take turns.length).take j) ++
            [((xs.drop 3).take turns.length).take j]) = _
          rw [mat j lt, vz]
          unfold sessionOf
          rw [show (earlier turns (((xs.drop 3).take turns.length).take j) ++
              [((xs.drop 3).take turns.length).take j]).getLast? =
              some (((xs.drop 3).take turns.length).take j) by simp,
            show (earlier turns (((xs.drop 3).take turns.length).take j) ++
              [((xs.drop 3).take turns.length).take j]).length =
              ((kindsOf 0 turns).take j).countP Option.isNone + 1 by
                rw [List.length_append, earlier_length, short]; rfl]
          exact rs

/-! ## Every strategy of the composed graph is a stage-two message and session strategies -/

/-- **What the normalized `spot` projects**, a statement about Core's `normalize` alone: of a canonical padded
transcript `d :: xs`, the projection starts with the three stage messages, and where they make one request the rest
is the entries of the first argument's messages. -/
def Projects (N : Normalized Ask "prover" "verifier" 1) (first second : Ask "verifier" Message × Nat)
    (turns : List Turn) (requests : Message → Message → Message → Message → Option (List Message)) : Prop :=
  ∀ (d : Message) (xs : List Message), N.canonical (d :: xs) = true →
    ∃ tail, N.project (d :: xs) =
        (some first, xs[0]?.getD []) :: (none, xs[1]?.getD []) :: (some second, xs[2]?.getD []) :: tail ∧
      ((∃ q, requests d (xs[0]?.getD []) (xs[1]?.getD []) (xs[2]?.getD []) = some [q]) →
        tail = entries 0 turns ((xs.drop 3).take turns.length))

variable {Wit A R B : Type}

/-- **Every strategy of Core's composed graph is a stage-two message and session strategies.** For every strategy
`τ` of the graph Core compiles from `spot` with `moves` for each of `n ≥ 1` requests, `Factored` holds with the
stage-two message `stageReply` and the session strategies `sessionOf`, given what the normalized `spot` projects
(`Projects`). -/
theorem factored (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × Nat) (wide : Nat)
    (stage : Wit → A → List B → Option Message)
    (design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m))
    (decode₁ : Message → Option A) (decode₂ : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (widths : Nat → Nat) (turns : List Turn) (check : List Message → Bool) {n : Nat} (pos : 0 < n)
    {g : Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (projects : Projects (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)) first second turns
      (spotRequests design decode₁ decode₂ encode none))
    (d : Message) (msg₁ : A → Message) (msg₂ : R → Message) (inst : A → R → Argued) (τ : Strategy) :
    Factored (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none)) g d first second msg₁ msg₂ turns
      (spotRequests design decode₁ decode₂ encode none) inst τ
      (fun a => stageReply g d τ (msg₁ a)) (fun a r => sessionOf g d τ (msg₁ a) (msg₂ r)) := by
  intro a r ω ts yes found
  have shape : kinds (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none) =
      some first :: none :: some second ::
        (kindsOf 0 turns ++ (List.finRange (n - 1)).flatMap fun _ => kindsOf 0 turns) := by
    rw [kinds_spot]
    obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    simp [List.finRange_succ, List.flatMap_map]
  obtain ⟨xs, proj, canonical, h0, h1, h2, mlen, each⟩ :=
    accepted_run prepared shape τ d (msg₁ a) (msg₂ r) (coinAt (inst a r).setting (inst a r).first ω) yes
  have same : ts = (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).project (d :: xs) :=
    (Prod.mk.inj (Option.some.inj (found.symm.trans proj))).2
  obtain ⟨tail, form, session⟩ := projects d xs canonical
  rw [h0, h1, h2] at form session
  simp only [Option.getD_some] at form session
  refine ⟨tail, by rw [same, form], fun turns_eq single => ?_⟩
  rw [session single]
  subst turns_eq
  exact (session_heard _ _ _ _ ω _ mlen each).symm

/-! ## The count against any strategy, from what the normalized `spot` projects -/

section Headline

open Verity.Security.Sampled

variable {Q : Type} {F : Q → Argued}

open Classical in
/-- **Two-stage SPOT over Flock against any strategy of Core's composed graph, at a registered table: a COUNT.**
`two_stage_core_table_play` for every strategy `τ`, with `Factored` proved (`factored`): the stage-two message is
`stageReply` and the session strategies are `sessionOf`. What is asked of the composed graph is `Projects` and
`0 < n`. -/
theorem two_stage_core_table_strategy {t : Table} {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    {key : CircuitStatement (t.chain.circuit (2 * (t.population / 2))) rowCommitment → Q}
    (registered : t.layout = .ok L) (ok : L.check = true) (sixteen : t.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (t.population / 2) → ByteArray)
    (τ : Strategy)
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {wide : ℕ}
    {stage : Wit → Fin (t.population / 2) → List (Fin (t.population / 2)) → Option Message}
    {design : Message → Option ((m : Fin (t.population / 2) → ℕ) ×
      SPOT.SamplingDesign (Fin (t.population / 2)) (Fin 2) m)}
    {decode₁ : Message → Option (Fin (t.population / 2))} {decode₂ : Message → Option (Fin 2)}
    {encode : Message → Message → Fin (t.population / 2) → Fin (t.population / 2) → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
    (d : Message) (fixed : design d = some (layout t.chain (t.population / 2) (middle t)).design.sampler)
    (msg₁ : Fin (t.population / 2) → Message) (msg₂ : Fin 2 → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    {g : Rounds.Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (pos : 0 < n)
    (projects : Projects (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)) first second turns
      (Rounds.spotRequests design decode₁ decode₂ encode none))
    (sel : Selects F key (middle t) one two)
    (reads : ∀ (a : Fin (t.population / 2)) (r : Fin 2) (q : Message), encode d (stageReply g d τ (msg₁ a)) a a r.val = some q →
      Reads (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).ops
        (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).setting turns check q) :
    BoundOn (prover one two turns fun a r => sessionOf g d τ (msg₁ a) (msg₂ r))
      (reading (chain_of_table registered).1 (chain_of_table registered).2.1 sel) reruns
      fun u =>
        let k := key (selected (layout t.chain (t.population / 2) (middle t)) one (two u.1.1) u.1.1 u.1.2)
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F k) (u.2.1 k) :=
  two_stage_core_table_play registered ok sixteen reruns positive one two τ _ _ widths turns check n d fixed msg₁ msg₂
    read₁ read₂ prepared
    (factored witness first second wide stage design decode₁ decode₂ encode widths turns check pos prepared projects d
      msg₁ msg₂ _ τ) sel reads

end Headline

end FlockArgument.Spot
