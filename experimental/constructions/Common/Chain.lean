module

public import constructions.Common.Words
public import security.Proofs.Dataflow
public import security.Proofs.Protocols.Strategy

/-! A protocol that is its turns one after another, as a graph of Core's, and its run against any prover:
    the log is the turns' replies in order, an accepted run's messages pass the closing test, and the
    log is fixed by the inputs its turns read. ONE execution each, or the executions of one prover as
    the other parties' inputs vary; no assumption. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Common
open Verity Rounds Rounds.Execution

variable {I : Inputs}

/-- A turn after k messages: the wires it reads, wire 0 the graph's input and then each message, and
    its action on them. -/
structure Turn (I : Inputs) where
  arity : Nat → Nat
  wires : ∀ k, Vector (Fin (k+1)) (arity k)
  action : ∀ k, Local I (arity k)

/-- The turns in order, each reading only its wires. The result is the last message. -/
def line : (k : Nat) → List (Turn I) → Protocol (Local I) (Fin (k+1)) Unit
  | k, [] => .ret fun _ => Fin.last k
  | k, t :: ts => .step (t.action k) (t.wires k) (line (k+1) ts)

/-- A chain of turns in which each reads every earlier message. Wire 0 is the graph's input. -/
def chain : (k : Nat) → List (∀ n, Local I n) → Protocol (Local I) (Fin (k+1)) Unit
  | k, [] => .ret fun _ => Fin.last k
  | k, a :: as => .step (a (k+1)) (Vector.ofFn id) (chain (k+1) as)

/-- A chain returning the input and all messages, in order. The final
    check is supplied separately, so both interpreters read the same wires. -/
def history {Op : Nat → Type 1} {out : Nat} : (k : Nat) → (xs : List (∀ n, Op n)) →
    k+1+xs.length = out → Dataflow.Program (Instruction Op WireFn) Empty (Fin (k+1)) (Fin out)
  | _, [], h => .ret (Fin.cast h.symm)
  | k, a :: as, h => .step (a (k+1)) (Vector.ofFn id)
      (history (k+1) as (by simp only [List.length_cons] at h; omega))

open Verity.Dataflow.Program in
/-- Supplying the final check as a separate program preserves the full
    execution, including every message seen by the prover. -/
theorem live_history {p v : Party} {R : Type} {out : Nat} (k : Nat)
    (xs : List (∀ n, Send I p v R n)) (h : k+1+xs.length = out) (check : List Message → Bool)
    (σ : Strategy) (q : Party) (input : Nat → Provider I Id) (x : Fin (k+1) → Option Message) :
    σ.play q input (Protocol.live (history k xs h) check) x =
    σ.play q input (chain k (xs.map (fun a n => (a n).native) ++ [fun _ => .test v check])) x := by
  unfold Strategy.play interactFlow Protocol.live
  induction xs generalizing k with
  | nil =>
    subst out
    have eq : (Vector.ofFn (id : Fin (k+1) → _)).get = id := by
      funext i
      simp [Vector.get]
      rfl
    simp only [history, mapActions_ret, List.map_nil, List.nil_append,
      chain, step, eq, foldActions_comp, foldActions_ret, pure_bind,
      foldActions_action, foldActions_rewire]
    simp [foldActions, runWith, dispatch, Fin.last, Function.comp_def]
  | cons a xs ih =>
    simp only [List.map_cons, List.cons_append, chain, history, mapActions_step] at ih ⊢
    simp only [
      foldActions_comp, step, foldActions_action, foldActions_rewire, bind_assoc] at ih ⊢
    exact congrArg (Bind.bind _) (funext fun y => ih _ _ _)

/-- The replies a log records, in order. -/
def said (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice .. => none

/-- What a turn is delivered after the log h: the messages on its wires, if every one is there. -/
def Turn.args (d : Message) (h : Log) (t : Turn I) : Option (List Message) :=
  (List.ofFn fun i => ((some d :: said h)[((t.wires h.length).get i).val]?).join).mapM id

variable (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (d : Message)

/-- A turn's reply computed on words: the messages after the graph's input are read, message i at width i,
    and `answer` of them is sent, at the width of the message it is. -/
def inWords (width : Nat → Nat) (answer : List (List Nat) → Option (List Nat)) (xs : List Message) : Option Message :=
  (answer (decs width xs.tail)).map (enc (width xs.tail.length))

/-- The prover that computes each reply on the words of the messages so far. -/
def answering (width : Nat → Nat) (answer : List (List Nat) → Option (List Nat)) : Strategy :=
  .turns fun _ => inWords width answer

theorem answering_last {width : Nat → Nat} {answer : List (List Nat) → Option (List Nat)} {d : List (List Message)}
    {xs : List Message} (last : d.getLast? = some xs) : answering width answer d = inWords width answer xs := by
  simp only [answering,Strategy.turns,last,Option.bind_some]

/-- No party has a private input. -/
def NoInput : Inputs := fun _ _ => Empty

/-- The verdict of a run on the graph's inputs xs: what the graph returns when party p replies by σ and
    every other party follows the graph. -/
def outcomeOf {n : Nat} (xs : Fin n → Message) (g : Protocol (Local I) (Fin n) Unit) : Option Message :=
  ((σ.play p input g fun i => some (xs i)).run []).1 ()

/-- The verdict of a run on a graph's one input d. -/
def outcome (g : Protocol (Local I) (Fin 1) Unit) : Option Message := outcomeOf σ p input (fun _ => d) g

/-- The reply of a line's turn after the log h, and the log with it. -/
def lineReply (h : Log) (t : Turn I) : Option Message :=
  ((σ.record p input (t.action h.length) (t.args d h)).run h).1
def lineTurn (h : Log) (t : Turn I) : Log := ((σ.record p input (t.action h.length) (t.args d h)).run h).2

/-- One turn of a chain against a prover: the action reads the graph's input and every reply so far. -/
def turn (h : Log) (a : ∀ n, Local I n) : Log :=
  ((σ.record p input (a (h.length + 1)) ((some d :: said h).mapM id)).run h).2

/-- The reply of a chain's turn. -/
def reply (h : Log) (a : ∀ n, Local I n) : Option Message :=
  ((σ.record p input (a (h.length + 1)) ((some d :: said h).mapM id)).run h).1

theorem record_fst {n : Nat} (op : Local I n) (args : Option (List Message)) (h : Log) :
    (σ.record p input op args h).1 = args.bind fun xs =>
      if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input (nextTurn h op.party)) xs := rfl

theorem turn_eq (h : Log) (a : ∀ n, Local I n) : turn σ p input d h a =
    h ++ [.turn (nextTurn h (a (h.length + 1)).party) (a (h.length + 1)).party
      ((some d :: said h).mapM id) (reply σ p input d h a)] := rfl

theorem said_append (h t : Log) : said (h ++ t) = said h ++ said t := List.filterMap_append ..

theorem said_turn (h : Log) (a : ∀ n, Local I n) :
    said (turn σ p input d h a) = said h ++ [reply σ p input d h a] := by rw [turn_eq,said_append]; rfl

/-- A turn delivered every message, whose reply is y, adds y and counts for its party. -/
theorem said_next {h : Log} {ms : List Message} (s : said h = ms.map some) (a : ∀ n, Local I n) {y : Message}
    (made : (if (a (h.length + 1)).party == p then σ (delivered p h ++ [d :: ms])
      else (a (h.length + 1)).respond (input (nextTurn h (a (h.length + 1)).party)) (d :: ms)) = some y) :
    said (turn σ p input d h a) = (ms ++ [y]).map some ∧
      ∀ q, nextTurn (turn σ p input d h a) q = nextTurn h q + if (a (h.length + 1)).party = q then 1 else 0 := by
  have args : (some d :: said h).mapM id = some (d :: ms) := by rw [s]; exact mapM_map_some (d :: ms)
  refine ⟨?_,fun q => by rw [turn_eq,args]; simp [nextTurn,List.countP_append,List.countP_cons]⟩
  rw [said_turn,s,reply,StateT.run,record_fst,args,Option.bind_some,made,List.map_append]
  rfl

theorem length_turn (h : Log) (a : ∀ n, Local I n) : (turn σ p input d h a).length = h.length + 1 := by
  simp [turn_eq]

theorem said_lineTurn (h : Log) (t : Turn I) :
    said (lineTurn σ p input d h t) = said h ++ [lineReply σ p input d h t] := said_append h _

theorem length_lineTurn (h : Log) (t : Turn I) : (lineTurn σ p input d h t).length = h.length + 1 :=
  List.length_append

private theorem run_step {k n : Nat} (op : Local I n) (wires : Vector (Fin (k+1)) n)
    (rest : Protocol (Local I) (Fin (k+1+1)) Unit) (x : Fin (k+1) → Option Message) (h : Log) :
    (σ.play p input (.step op wires rest) x).run h =
      let y := (σ.record p input op ((List.ofFn (x ∘ wires.get)).mapM id)).run h
      (σ.play p input rest (snoc x y.1)).run y.2 := by
  simp only [Strategy.play,interactFlow,Dataflow.Program.step,Verity.Dataflow.Program.foldActions_action,Verity.Dataflow.Program.foldActions_rewire]
  have env : ∀ y : Option Message, ((Sum.elim x fun _ => y) ∘ fun j : Fin (k + 1 + 1) =>
      if c : j.val < k + 1 then Sum.inl ⟨j.val,c⟩ else Sum.inr ()) = snoc x y :=
    elim_snoc x id
  simp only [StateT.run_bind,env]
  rfl

private theorem run_last {k : Nat} {h : Log} {x : Fin (k+1) → Option Message} (inv : List.ofFn x = some d :: said h) :
    (σ.play p input (.ret fun _ : Unit => Fin.last k) x).run h = (fun _ => (some d :: said h).getLast?.join, h) := by
  rw [← inv,List.getLast?_eq_getElem?,List.length_ofFn,List.getElem?_ofFn]
  simp [Strategy.play,interactFlow,Verity.Dataflow.Program.foldActions_ret,StateT.run,Fin.last]
  rfl

private theorem play_line_from (ts : List (Turn I)) : ∀ (k : Nat) (h : Log) (x : Fin (k+1) → Option Message),
    k = h.length → List.ofFn x = some d :: said h → (σ.play p input (line k ts) x).run h =
      (fun _ => (some d :: said (ts.foldl (lineTurn σ p input d) h)).getLast?.join, ts.foldl (lineTurn σ p input d) h) := by
  induction ts with
  | nil => exact fun k h x _ inv => run_last σ p input d inv
  | cons t ts ih =>
    intro k h x hk inv
    subst hk
    have given : (List.ofFn (x ∘ (t.wires h.length).get)).mapM id = t.args d h := by
      unfold Turn.args
      rw [← inv]
      congr 2
      funext i
      rw [List.getElem?_ofFn,dite_eq_left_of_eq_true (eq_true ((t.wires h.length).get i).isLt)]
      rfl
    rw [line,run_step,given]
    exact ih (h.length + 1) _ _ (length_lineTurn σ p input d h t).symm (by rw [ofFn_snoc,inv]; exact congrArg (some d :: ·) (said_lineTurn σ p input d h t).symm)

/-- **The run of a line is its turns one after another**, each delivered the messages on its wires; the
    result is the last reply. ONE execution, any prover, any private inputs. -/
theorem play_line (ts : List (Turn I)) : (σ.play p input (line 0 ts) fun _ => some d).run [] =
    (fun _ => (some d :: said (ts.foldl (lineTurn σ p input d) [])).getLast?.join, ts.foldl (lineTurn σ p input d) []) :=
  play_line_from σ p input d ts 0 [] _ rfl (by simp [said])

private theorem play_chain_from (as : List (∀ n, Local I n)) : ∀ (k : Nat) (h : Log) (x : Fin (k+1) → Option Message),
    k = h.length → List.ofFn x = some d :: said h → (σ.play p input (chain k as) x).run h =
      (fun _ => (some d :: said (as.foldl (turn σ p input d) h)).getLast?.join, as.foldl (turn σ p input d) h) := by
  induction as with
  | nil => exact fun k h x _ inv => run_last σ p input d inv
  | cons a as ih =>
    intro k h x hk inv
    subst hk
    rw [chain,run_step,show x ∘ (Vector.ofFn id).get = x from funext fun i => by simp [Vector.get]; rfl,inv]
    exact ih (h.length + 1) _ _ (length_turn σ p input d h a).symm (by rw [ofFn_snoc,inv]; exact congrArg (some d :: ·) (said_turn σ p input d h a).symm)

/-- **The run of a chain is its turns one after another.** ONE execution, any prover, any private inputs. -/
theorem play_chain (as : List (∀ n, Local I n)) : (σ.play p input (chain 0 as) fun _ => some d).run [] =
    (fun _ => (some d :: said (as.foldl (turn σ p input d) [])).getLast?.join, as.foldl (turn σ p input d) []) :=
  play_chain_from σ p input d as 0 [] _ rfl (by simp [said])

theorem length_turns (as : List (∀ n, Local I n)) : ∀ h : Log,
    (as.foldl (turn σ p input d) h).length = h.length + as.length := by
  induction as with
  | nil => intro h; rfl
  | cons a as ih => intro h; rw [List.foldl_cons,ih,length_turn,List.length_cons]; omega

/-- A chain's turns only add to the log, one reply each. -/
theorem turns_append (as : List (∀ n, Local I n)) : ∀ h : Log,
    ∃ t, as.foldl (turn σ p input d) h = h ++ t ∧ (said t).length = as.length := by
  induction as with
  | nil => intro h; exact ⟨[],(List.append_nil h).symm,rfl⟩
  | cons a as ih =>
    intro h
    obtain ⟨t,eq,len⟩ := ih (turn σ p input d h a)
    exact ⟨_ :: t,by rw [List.foldl_cons,eq,turn_eq,List.append_assoc]; rfl,congrArg (· + 1) len⟩

theorem length_said_turns (as : List (∀ n, Local I n)) :
    (said (as.foldl (turn σ p input d) [])).length = as.length := by
  obtain ⟨t,eq,len⟩ := turns_append σ p input d as []
  rw [eq]; exact len

/-- The first m messages of a run are those of its first m turns. -/
theorem said_take (as : List (∀ n, Local I n)) (m : Nat) :
    (said (as.foldl (turn σ p input d) [])).take m = said ((as.take m).foldl (turn σ p input d) []) := by
  conv => lhs; rw [← List.take_append_drop m as,List.foldl_append]
  obtain ⟨t,eq,len⟩ := turns_append σ p input d (as.drop m) ((as.take m).foldl (turn σ p input d) [])
  have first := length_said_turns σ p input d (as.take m)
  rw [eq,said_append]
  rw [List.length_take] at first
  rw [List.length_drop] at len
  by_cases le : m ≤ as.length
  · rw [List.take_append_of_le_length (by omega),List.take_of_length_le (by omega)]
  · rw [List.eq_nil_of_length_eq_zero (l := said t) (by omega),List.append_nil,List.take_of_length_le (by omega)]

/-- Message t of a run is the reply of turn t to the messages before it. -/
theorem said_at (as : List (∀ n, Local I n)) {t : Nat} (lt : t < as.length) :
    (said (as.foldl (turn σ p input d) []))[t]? =
      some (reply σ p input d ((as.take t).foldl (turn σ p input d) []) as[t]) := by
  have len := length_said_turns σ p input d (as.take t)
  rw [List.length_take,Nat.min_eq_left (Nat.le_of_lt lt)] at len
  rw [← List.getElem?_take_of_lt (Nat.lt_succ_self t),said_take,List.take_succ_eq_append_getElem lt,
    List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn,List.getElem?_append_right (by omega),len,Nat.sub_self]
  rfl

variable {σ p input d}

/-- Each message of a chain's run is there, and is its turn's: the prover's reply to all it was delivered, or
    the action's on the messages before. ONE execution, any prover, any inputs. -/
theorem message_at {as : List (∀ n, Local I n)}
    {ms : List Message} (all : said (as.foldl (turn σ p input d) []) = ms.map some) (t : Nat) (a : ∀ n, Local I n)
    (at_ : as[t]? = some a) : ∃ (g : Log) (m : Message), g.length = t ∧ ms[t]? = some m ∧
      (if (a (t+1)).party == p then σ (delivered p g ++ [d :: ms.take t])
        else (a (t+1)).respond (input (nextTurn g (a (t+1)).party)) (d :: ms.take t)) = some m := by
  obtain ⟨lt,rfl⟩ := List.getElem?_eq_some_iff.mp at_
  have get := said_at σ p input d as lt
  have before := said_take σ p input d as t
  have len := length_turns σ p input d (as.take t) []
  rw [List.length_nil,Nat.zero_add,List.length_take,Nat.min_eq_left (Nat.le_of_lt lt)] at len
  generalize (as.take t).foldl (turn σ p input d) [] = g at get before len
  have args : (some d :: said g).mapM id = some (d :: ms.take t) := by
    rw [← before,all,← List.map_take]; exact mapM_map_some (d :: ms.take t)
  rw [all,List.getElem?_map,reply,StateT.run,record_fst,args,len] at get
  obtain ⟨m,at_,eq⟩ := Option.map_eq_some_iff.mp get
  exact ⟨g,m,len,at_,eq.symm⟩

/-- **An accepted run's messages pass the closing test.** ONE execution, any prover, any private
    inputs: a chain closed by the verifier's test, whose run returns accept. -/
theorem chain_accepted {v : Party} (other : v ≠ p) (as : List (∀ n, Local I n)) (check : List Message → Bool)
    (ok : outcome σ p input d (chain 0 (as ++ [fun _ => .test v check])) = some [true]) :
    ∃ ms, said (as.foldl (turn σ p input d) []) = ms.map some ∧ check (d :: ms) = true := by
  unfold outcome outcomeOf at ok
  rw [play_chain,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn,← List.cons_append,
    List.getLast?_concat,Option.join_some,reply,StateT.run,record_fst] at ok
  generalize as.foldl (turn σ p input d) [] = L at ok ⊢
  have ne : (v == p) = false := beq_eq_false_iff_ne.mpr other
  cases all : (said L).mapM id with
  | none => simp [all] at ok
  | some ms =>
    refine ⟨ms,eq_map_some all,?_⟩
    simp [all,Local.test,Local.respond,PrivateInput.respond,ne] at ok
    have ok : some [check (d :: ms)] = some [true] := ok
    simpa using ok

/-- **The closing test decides the run**: where every turn sent its message, the run's verdict is the
    test's on them. ONE execution. -/
theorem chain_verdict {v : Party} (other : v ≠ p) (as : List (∀ n, Local I n)) (check : List Message → Bool)
    {ms : List Message} (sent : said (as.foldl (turn σ p input d) []) = ms.map some) :
    outcome σ p input d (chain 0 (as ++ [fun _ => .test v check])) = some [check (d :: ms)] := by
  have ne : (v == p) = false := beq_eq_false_iff_ne.mpr other
  rw [outcome,outcomeOf,play_chain,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn,← List.cons_append,
    List.getLast?_concat,Option.join_some,reply,StateT.run,record_fst,sent,
    show (some d :: ms.map some).mapM id = some (d :: ms) from mapM_map_some (d :: ms)]
  simp [Local.test,Local.respond,PrivateInput.respond,ne]
  rfl

/-- **An accepted run of the verifier's one test**: a graph whose one turn is a test of its inputs, whatever
    their number, accepts only inputs that pass it. ONE execution, any prover, any private inputs. -/
theorem test_accepted {m n : Nat} {v : Party} (other : v ≠ p) {check : List Message → Bool}
    {wires : Fin n → Fin m} {xs : Fin m → Message}
    (ok : outcomeOf σ p input xs (.letOp (.action (.test v check)) wires (.ret Sum.inr)) = some [true]) :
    check (List.ofFn (xs ∘ wires)) = true := by
  have ne : (v == p) = false := beq_eq_false_iff_ne.mpr other
  have given : (List.ofFn ((fun i => some (xs i)) ∘ wires)).mapM id = some (List.ofFn (xs ∘ wires)) := by
    rw [← mapM_map_some,List.map_ofFn]; rfl
  simpa [outcomeOf,Strategy.play,interactFlow,Verity.Dataflow.Program.foldActions_action,Verity.Dataflow.Program.foldActions_ret,Strategy.record,Local.test,Local.respond,
    PrivateInput.respond,ne,given,StateT.run,bind,StateT.bind,pure,StateT.pure] using ok

private theorem turns_fixed_from {u w : Nat → Provider I Id} (as : List (∀ n, Local I n)) : ∀ h : Log,
    (∀ (pre : List (∀ n, Local I n)) (a : ∀ n, Local I n), pre ++ [a] <+: as →
      ∀ n, n = h.length + pre.length + 1 → (a n).party ≠ p → ∀ xs,
        (a n).respond (u (nextTurn (pre.foldl (turn σ p u d) h) (a n).party)) xs =
          (a n).respond (w (nextTurn (pre.foldl (turn σ p u d) h) (a n).party)) xs) →
    as.foldl (turn σ p u d) h = as.foldl (turn σ p w d) h := by
  induction as with
  | nil => intro _ _; rfl
  | cons a as ih =>
    intro h same
    have first : turn σ p u d h a = turn σ p w d h a := by
      have here := same [] a (by simp) _ rfl
      rw [turn_eq,turn_eq,reply,reply,StateT.run,StateT.run,record_fst,record_fst]
      by_cases self : (a (h.length + 1)).party = p
      · simp [self]
      · simp_all
    rw [List.foldl_cons,List.foldl_cons,← first]
    exact ih _ fun pre b sub n eq => same (a :: pre) b (by simpa using sub) n (by
      rw [eq,length_turn,List.length_cons]; omega)

/-- **The log is fixed by the inputs its turns read.** Over the executions of one prover: if two
    families of private inputs give every turn of another party the same response, the logs are equal. -/
theorem turns_fixed {u w : Nat → Provider I Id} (as : List (∀ n, Local I n))
    (same : ∀ (pre : List (∀ n, Local I n)) (a : ∀ n, Local I n), pre ++ [a] <+: as →
      (a (pre.length + 1)).party ≠ p → ∀ xs,
        (a (pre.length + 1)).respond (u (nextTurn (pre.foldl (turn σ p u d) []) (a (pre.length + 1)).party)) xs =
          (a (pre.length + 1)).respond (w (nextTurn (pre.foldl (turn σ p u d) []) (a (pre.length + 1)).party)) xs) :
    as.foldl (turn σ p u d) [] = as.foldl (turn σ p w d) [] :=
  turns_fixed_from as [] fun pre a sub n eq => by
    obtain rfl : n = pre.length + 1 := by simpa using eq
    exact same pre a sub

end Constructions.Common
