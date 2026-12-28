import Proofs.Flock.Argument.Spot.Strategy
import Proofs.Flock.Argument.Spot.Shape
import Proofs.Flock.Argument.Spot.Simulate

/-!
# A strategy of the composed graph as a stage-two message and session strategies

Statements about ONE execution. `session_heard`: Core's run of Flock's session against a strategy writes the
messages `ms` whenever each coins turn's coins are `ms`'s and the strategy's reply at each reply turn is `ms`'s.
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
    have grow : ms.take (i + 1) = ms.take i ++ [m] := by rw [List.take_succ, hm]; rfl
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

end FlockArgument.Spot
