import constructions.ForcedReads.Expiry
import security.Proofs.Dataflow
import security.Definitions.Causality
import security.Definitions.Complexity
import security.Definitions.Finite

/-! What acceptance establishes for any prover, on Core's execution. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-- The replies a log records, in order. -/
def said (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice .. => none

/-- One turn of a chain against a strategy: the action reads the graph's input and every reply so far. -/
def turn (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) : Log :=
  ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).2

private def snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) : Fin (k+2) → Option Message :=
  fun j => if h : j.val < k+1 then x ⟨j.val,h⟩ else y

private theorem ofFn_snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) :
    List.ofFn (snoc x y) = List.ofFn x ++ [y] := by
  rw [List.ofFn_succ_last]
  congr 1
  · congr 1; funext i; simp [snoc]
  · simp [snoc]

private theorem play_chain (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (acts : List (∀ n, Action I n)) : ∀ (k : Nat) (h : Log) (x : Fin (k+1) → Option Message),
    k = h.length → List.ofFn x = some [] :: said h →
    ((σ.play p input (chain k acts) x).run h).2 = acts.foldl (turn σ p input) h ∧
    ((σ.play p input (chain k acts) x).run h).1 () =
      ((some [] :: said (acts.foldl (turn σ p input) h))[h.length + acts.length]?).join := by
  induction acts with
  | nil =>
    intro k h x hk inv
    subst hk
    refine ⟨rfl,?_⟩
    simp only [List.foldl_nil,List.length_nil,Nat.add_zero]
    rw [← inv]
    show x (Fin.last _) = ((List.ofFn x)[h.length]?).join
    rw [List.getElem?_ofFn]
    simp [Fin.last]
  | cons a as ih =>
    intro k h x hk inv
    subst hk
    have args : (fun i => x ((Vector.ofFn id).get i)) = x := by funext i; simp [Vector.get]; rfl
    have step : ((σ.play p input (chain h.length (a :: as)) x).run h) =
        ((σ.play p input (chain (h.length + 1) as)
          (snoc x ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1)).run
            (turn σ p input h a)) := by
      simp only [Strategy.play,interactFlow,chain,Dataflow.step,Dataflow.foldM,Dataflow.foldM_rewire]
      rw [show (x ∘ (Vector.ofFn id).get) = x from args]
      have env : ∀ y : Option Message, ((Sum.elim x fun _ => y) ∘ fun j : Fin (h.length + 1 + 1) =>
          if c : j.val < h.length + 1 then Sum.inl ⟨j.val,c⟩ else Sum.inr ()) = snoc x y := by
        intro y; funext j
        simp only [snoc,Function.comp]
        split <;> rfl
      simp only [turn,inv,StateT.run_bind,env]
      rfl
    have len : (turn σ p input h a).length = h.length + 1 := by simp [turn,Strategy.record,StateT.run]
    have next := ih (h.length + 1) (turn σ p input h a)
      (snoc x ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1) len.symm (by
      rw [ofFn_snoc,inv]
      simp [turn,Strategy.record,StateT.run,said,List.filterMap_append])
    rw [step]
    refine ⟨next.1,?_⟩
    rw [next.2,len]
    simp [List.foldl_cons,Nat.add_assoc,Nat.add_comm 1]

/-- **The run of a chain is its turns one after another.** Each turn's action reads the graph's input
    and every earlier reply; the result is the last reply. For any strategy and any coins. -/
theorem play_eq_turns (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (acts : List (∀ n, Action I n)) :
    ((σ.play p input (chain 0 acts) (fun _ => some [])).run []).2 = acts.foldl (turn σ p input) [] ∧
    ((σ.play p input (chain 0 acts) (fun _ => some [])).run []).1 () =
      ((some [] :: said (acts.foldl (turn σ p input) []))[acts.length]?).join := by
  simpa using play_chain σ p input acts 0 [] (fun _ => some []) rfl (by simp [said])

theorem record_fst (σ : Strategy) (p : Party) (input : Nat → Provider I Id) {n : Nat} (op : Action I n)
    (args : Option (List Message)) (h : Log) : (σ.record p input op args h).1 = args.bind fun xs =>
      if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input (nextTurn h op.party)) xs := rfl

/-- The reply of a turn. -/
def reply (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    Option Message := ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1

theorem said_turn (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    said (turn σ p input h a) = said h ++ [reply σ p input h a] := by
  simp [turn,reply,Strategy.record,StateT.run,said,List.filterMap_append]

theorem length_said_turns (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (acts : List (∀ n, Action I n)) : ∀ h : Log,
    (said (acts.foldl (turn σ p input) h)).length = (said h).length + acts.length := by
  induction acts with
  | nil => intro h; rfl
  | cons a as ih => intro h; rw [List.foldl_cons,ih,said_turn]; simp; omega

/-- The protocol's turns before the verdict, for a sequence of senders. -/
def moves (S : Scheme) (events : List Event) (senders : List Bool) : List (∀ n, Action Ask n) :=
  senders.map fun prover => if prover then proverTurn S events "prover"
    else coinTurn (widths S.widths events) "verifier"

/-- The log of a strategy's run after its first m messages. -/
def logAt (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (moves S events ((turns events).take m)).foldl (turn σ "prover" (coins ω)) []

/-- The messages of a strategy's run, before the verdict. -/
def transcript (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (logAt S events σ ω (turns events).length)

/-- **An accepted run's messages pass the verifier's check.** One execution, any strategy; no
    assumption. -/
theorem accepted (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S events σ ω = some [true]) :
    ∃ ms, (transcript S events σ ω).mapM id = some ms ∧ accepts S events (decs (widths S.widths events) ms) = true := by
  have run := (play_eq_turns σ "prover" (coins ω) (moves S events (turns events) ++
    [fun _ => .test "verifier" fun xs => accepts S events (decs (widths S.widths events) xs.tail)])).2
  rw [show verdict S events σ ω = _ from run,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn] at ok
  have len := length_said_turns σ "prover" (coins ω) (moves S events (turns events)) []
  have at_ : (some [] :: (said ((moves S events (turns events)).foldl (turn σ "prover" (coins ω)) []) ++
      [reply σ "prover" (coins ω) ((moves S events (turns events)).foldl (turn σ "prover" (coins ω)) [])
        fun _ => .test "verifier" fun xs => accepts S events (decs (widths S.widths events) xs.tail)]))[
      (moves S events (turns events) ++ [fun _ => Action.test (I := Ask) "verifier" fun xs =>
        accepts S events (decs (widths S.widths events) xs.tail)]).length]? = some (reply σ "prover" (coins ω)
        ((moves S events (turns events)).foldl (turn σ "prover" (coins ω)) [])
        fun _ => .test "verifier" fun xs => accepts S events (decs (widths S.widths events) xs.tail)) := by
    have len' : (said ((moves S events (turns events)).foldl (turn σ "prover" (coins ω)) [])).length =
        (moves S events (turns events)).length := by simpa [said] using len
    rw [List.length_append,List.length_singleton,List.getElem?_cons_succ,
      List.getElem?_append_right (by rw [len']; exact Nat.le_refl _),len',Nat.sub_self]
    rfl
  rw [at_] at ok
  simp only [Option.join_some,reply] at ok
  unfold transcript logAt
  rw [List.take_length]
  generalize (moves S events (turns events)).foldl (turn σ "prover" (coins ω)) [] = L at ok ⊢
  cases all : (said L).mapM id with
  | none => simp [StateT.run,all,record_fst] at ok
  | some ms =>
    refine ⟨ms,rfl,?_⟩
    simp [StateT.run,all,record_fst,Action.test,Action.respond,PrivateInput.respond] at ok
    change some [accepts S events (decs (widths S.widths events) ms)] = some [true] at ok
    simpa using ok

/-- An accepted check parsed the messages into a view and passed the openings of its sampled reads. -/
theorem accepts_opened (S : Scheme) (events : List Event) (ms : List (List Nat))
    (ok : accepts S events ms = true) : ∃ v coin ws, view events ms {} = some (v,[[coin],ws]) ∧
      opened S v.reads (S.sample coin v.reads.length) ws = true := by
  unfold accepts at ok
  split at ok
  · next v coin ws eq => exact ⟨v,coin,ws,eq,ok⟩
  · cases ok

/-- Openings that pass: every sampled read is checked against a data word, a salt and an encoding
    among the words opened. -/
theorem opened_checks (S : Scheme) (reads : List Read) : ∀ (ts ws : List Nat),
    opened S reads ts ws = true →
    ∀ t ∈ ts, ∃ r B salt E, reads[t]? = some r ∧ r.checks S B salt E = true ∧ B ∈ ws ∧ salt ∈ ws := by
  intro ts
  induction ts with
  | nil => intro _ _ t mem; cases mem
  | cons t ts ih =>
    intro ws ok
    match ws, ok with
    | B :: salt :: E :: ws, ok =>
      simp only [opened,Bool.and_eq_true,Option.any_eq_true] at ok
      obtain ⟨⟨r,at_,checks⟩,rest⟩ := ok
      intro u mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact ⟨r,B,salt,E,at_,checks,by simp,by simp⟩
      · obtain ⟨r',B',s',E',h⟩ := ih ws rest u mem
        exact ⟨r',B',s',E',h.1,h.2.1,by simp [h.2.2.1],by simp [h.2.2.2]⟩

/-- **What the check establishes**: the messages parse into a view, and every read the sample coin
    picks has an opening under which its relation holds. ONE execution; no assumption. -/
theorem accepts_holds (S : Scheme) (events : List Event) (ms : List (List Nat))
    (ok : accepts S events ms = true) : ∃ v coin ws, view events ms {} = some (v,[[coin],ws]) ∧
      ∀ t ∈ S.sample coin v.reads.length, ∃ r B salt, v.reads[t]? = some r ∧ r.Holds S B salt := by
  obtain ⟨v,coin,ws,eq,opens⟩ := accepts_opened S events ms ok
  refine ⟨v,coin,ws,eq,fun t mem => ?_⟩
  obtain ⟨r,B,salt,E,at_,checks,-⟩ := opened_checks S v.reads _ _ opens t mem
  exact ⟨r,B,salt,at_,((r.checks_iff S B salt E).mp checks).1⟩

/-- **Two openings of a read hold the same data, or are a collision of the commitment.** One execution;
    the break is returned. -/
theorem same_data_or_collision (S : Scheme) (r : Read) (B salt B' salt' : Nat) (a : r.Holds S B salt)
    (b : r.Holds S B' salt') : B = B' ∨ (B ≠ B' ∧ S.commit B salt = S.commit B' salt') := by
  by_cases e : B = B'
  · exact .inl e
  · exact .inr ⟨e,a.1.symm.trans b.1⟩

/-! Fixed before. A message is a function of the coins of the verifier's turns before it. -/

theorem turn_eq (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    turn σ p input h a = h ++ [.turn (nextTurn h (a (h.length + 1)).party) (a (h.length + 1)).party
      ((some [] :: said h).mapM id) (reply σ p input h a)] := rfl

private theorem nextTurn_le (h : Log) (e : Delivery) (q : Party) : nextTurn (h ++ [e]) q ≤ nextTurn h q + 1 := by
  unfold nextTurn
  rw [List.countP_append]
  exact Nat.add_le_add_left List.countP_le_length _

private theorem nextTurn_other (h : Log) (i : Nat) (r q : Party) (args : Option (List Message))
    (y : Option Message) (ne : r ≠ q) : nextTurn (h ++ [.turn i r args y]) q = nextTurn h q := by
  cases args <;> simp [nextTurn,List.countP_append,ne]

private theorem turns_fixed (S : Scheme) (events : List Event) (σ : Strategy) (u w : Nat → Nat) :
    ∀ (bs : List Bool) (h : Log), (∀ i, i < nextTurn h "verifier" + bs.count false → u i = w i) →
      (moves S events bs).foldl (turn σ "prover" (coins u)) h =
        (moves S events bs).foldl (turn σ "prover" (coins w)) h := by
  intro bs
  induction bs with
  | nil => intro _ _; rfl
  | cons b bs ih =>
    intro h same
    simp only [moves,List.map_cons,List.foldl_cons]
    cases b <;> simp only [↓reduceIte,Bool.false_eq_true]
    case true =>
      have e : turn σ "prover" (coins u) h (proverTurn S events "prover") =
          turn σ "prover" (coins w) h (proverTurn S events "prover") := by
        simp [turn_eq,reply,StateT.run,record_fst,proverTurn]
      rw [e]
      apply ih
      intro i lt
      apply same
      rw [turn_eq,nextTurn_other h _ (proverTurn S events "prover" (h.length + 1)).party "verifier" _ _
        (show "prover" ≠ "verifier" by decide)] at lt
      simpa using lt
    case false =>
      have e : turn σ "prover" (coins u) h (coinTurn (widths S.widths events) "verifier") =
          turn σ "prover" (coins w) h (coinTurn (widths S.widths events) "verifier") := by
        have := same (nextTurn h "verifier") (by simp)
        simp [turn_eq,reply,StateT.run,record_fst,coinTurn,Action.respond,PrivateInput.respond,coins,this]
      rw [e]
      apply ih
      intro i lt
      apply same
      rw [turn_eq] at lt
      have := nextTurn_le h (.turn (nextTurn h (coinTurn (widths S.widths events) "verifier" (h.length + 1)).party)
        (coinTurn (widths S.widths events) "verifier" (h.length + 1)).party ((some [] :: said h).mapM id)
        (reply σ "prover" (coins w) h (coinTurn (widths S.widths events) "verifier"))) "verifier"
      simp only [List.count_cons_self]
      omega

/-- **The first m messages are fixed by the coins of the verifier's turns among them.** Over the
    executions of one strategy as the coins vary; derived from the run of the graph; no assumption. -/
theorem fixed_before (S : Scheme) (events : List Event) (σ : Strategy) (m N : Nat)
    (le : ((turns events).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => logAt S events σ ω m) := by
  intro u w same
  apply turns_fixed
  intro i lt
  simp [nextTurn] at lt
  exact congrFun same ⟨i,by omega⟩

private theorem fold_take (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (acts : List (∀ n, Action I n)) : ∀ (h : Log) (m : Nat),
    (acts.foldl (turn σ p input) h).take (h.length + m) = (acts.take m).foldl (turn σ p input) h := by
  induction acts with
  | nil => intro h m; simpa using List.take_of_length_le (Nat.le_add_right h.length m)
  | cons a as ih =>
    intro h m
    cases m with
    | zero =>
      have len : (turn σ p input h a).length = h.length + 1 := by simp [turn_eq]
      have := ih (turn σ p input h a) 0
      simp only [Nat.add_zero,List.take_zero,List.foldl_nil] at this
      simp only [Nat.add_zero,List.take_zero,List.foldl_nil,List.foldl_cons]
      calc (as.foldl (turn σ p input) (turn σ p input h a)).take h.length
          = ((as.foldl (turn σ p input) (turn σ p input h a)).take (turn σ p input h a).length).take h.length := by
            rw [List.take_take,len,Nat.min_eq_left (by omega)]
        _ = (turn σ p input h a).take h.length := by rw [this]
        _ = h := by rw [turn_eq]; simp
    | succ m =>
      have := ih (turn σ p input h a) m
      rw [turn_eq] at this
      simp only [List.length_append,List.length_singleton] at this
      rw [List.foldl_cons,List.take_succ_cons,List.foldl_cons,turn_eq,← this]
      congr 1; omega

/-- The log after m messages is the first m entries of the whole log. -/
theorem logAt_take (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    logAt S events σ ω m = (logAt S events σ ω (turns events).length).take m := by
  have := fold_take σ "prover" (coins ω) (moves S events (turns events)) [] m
  simp only [List.length_nil,Nat.zero_add] at this
  unfold logAt
  rw [List.take_length,this,moves,moves,List.map_take]

/-- The messages before event a. -/
def before (events : List Event) (a : Nat) : List Bool := (events.take a).flatMap Event.turns

/-- **A block's commitment is fixed before the coins of every later event.** If event a writes a block
    and event b comes later, the log up to and including the block's commitment does not vary with the
    first coin of event b (its key, when b writes or re-keys) or any later coin. Over the executions of
    one strategy; no assumption. With `data_before_keys`, whose order of times is this order of events
    when times do not decrease along the sequence: under both rules, every credited block's commitment
    is fixed before every key in use. -/
theorem commitment_before_later_coins (S : Scheme) (events : List Event) (σ : Strategy) (a b x : Nat)
    (lt : a < b) (wr : events[a]? = some (.write x)) :
    (fun (ω : Nat → Nat) (i : Fin ((before events b).count false)) => ω i) ⟶[∞,0]
      (fun ω => logAt S events σ ω ((before events a).length + 1)) := by
  apply fixed_before
  obtain ⟨ha,hx⟩ := List.getElem?_eq_some_iff.mp wr
  have split : events = events.take a ++ .write x :: events.drop (a+1) := by
    rw [← hx,← List.drop_eq_getElem_cons ha,List.take_append_drop]
  have first : turns events = before events a ++ (true :: false ::
      ((events.drop (a+1)).flatMap Event.turns ++ [false,true])) := by
    conv => lhs; rw [turns,split]
    simp [before,Event.turns]
  have later : before events b = before events a ++ ((events.take b).drop a).flatMap Event.turns := by
    rw [before,before,← List.flatMap_append]
    congr 1
    have := List.take_append_drop a (events.take b)
    rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt lt)] at this
    exact this.symm
  rw [first,List.take_length_add_append,later,List.count_append,List.count_append]
  simp

/-- **Under both rules, a credited block's commitment is fixed before every key in use.** For a
    sequence whose times do not decrease, at any moment up to the horizon: the write that committed a
    credited block x's data and the write or re-key that drew block y's key in use are events a and b
    of the sequence, and in the run of any strategy the log up to and including x's commitment does
    not vary with y's key (the first coin of event b) or any later coin. Over the executions of one
    strategy; no assumption. -/
theorem credited_commitment_before_key (S : Scheme) (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1)
    (σ : Strategy) {P T t x y d k : Nat} (r1 : KeysExpire es P T) (le : t ≤ T) (credited : Credited P es x t)
    (mem : y ∈ blocks es) (dx : dataTime es x t = some d) (ky : keyTime es y t = some k) :
    ∃ a b : Nat, es[a]? = some (d,Event.write x) ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      (fun (ω : Nat → Nat) (i : Fin ((before (es.map (·.2)) b).count false)) => ω i) ⟶[∞,0]
        (fun ω => logAt S (es.map (·.2)) σ ω ((before (es.map (·.2)) a).length + 1)) := by
  obtain ⟨a,b,ab,ha,hb⟩ := write_before_key sorted dx ky (data_before_keys r1 le x credited y mem d k dx ky)
  exact ⟨a,b,ha,hb,commitment_before_later_coins S _ σ a b x ab (by simp [List.getElem?_map,ha])⟩

/-! Q1. A read alone. -/

/-- **A digest fixed before the read's seed passes for few seeds.** Everything else in a read's
    relation is fixed before its seed (`fixed_before`), so for a digest that is too, the relation holds
    for at most c of the seeds, where c bounds how many seeds H sends to one digest for one encoding. A
    count over executions that differ in the read's seed: probability at most c over the number of
    seeds. The bound c is a property of H; for H an idealized random function with d-bit digests it is
    about the number of seeds over 2^d. -/
theorem digest_before_seed (S : Scheme) (seeds : List Nat) (c : Nat)
    (spread : ∀ E h, seeds.countP (fun s => S.hash s E = h) ≤ c) (r : Read) (B salt h : Nat) :
    seeds.countP (fun s => decide (({r with seed := s, digest := h} : Read).Holds S B salt)) ≤ c :=
  Nat.le_trans (List.countP_mono_left fun _ _ ok =>
    decide_eq_true (of_decide_eq_true ok : Read.Holds S _ B salt).2.symm) (spread (S.codec.encode r.key B) h)

/-- A codec whose seed enters last: r square roots of the block's residue, then the mask. -/
def Toy.late (r : Nat) : Codec Nat Nat Nat where
  encode σ B := B / Toy.p * Toy.p + (Toy.iter Toy.root r (B % Toy.p) + σ) % Toy.p
  decode σ E := E / Toy.p * Toy.p + Toy.undo Toy.square r ((E % Toy.p + Toy.p - σ % Toy.p) % Toy.p)
  decode_encode σ B := by
    have lt := Toy.iter_root_lt r (B % Toy.p) (Nat.mod_lt _ (by decide))
    have back := Toy.undo_iter r (B % Toy.p) (Nat.mod_lt _ (by decide))
    generalize Toy.iter Toy.root r (B % Toy.p) = a at lt back
    have q : (B / Toy.p * Toy.p + (a + σ) % Toy.p) / Toy.p = B / Toy.p := by unfold Toy.p at *; omega
    have m : ((B / Toy.p * Toy.p + (a + σ) % Toy.p) % Toy.p + Toy.p - σ % Toy.p) % Toy.p = a := by
      unfold Toy.p at *; omega
    show (B / Toy.p * Toy.p + (a + σ) % Toy.p) / Toy.p * Toy.p +
      Toy.undo Toy.square r (((B / Toy.p * Toy.p + (a + σ) % Toy.p) % Toy.p + Toy.p - σ % Toy.p) % Toy.p) = B
    rw [q,m,back]
    unfold Toy.p; omega
  encode_decode σ E := by
    have lt := Toy.undo_square_lt r ((E % Toy.p + Toy.p - σ % Toy.p) % Toy.p) (Nat.mod_lt _ (by decide))
    have back := Toy.iter_undo r ((E % Toy.p + Toy.p - σ % Toy.p) % Toy.p) (Nat.mod_lt _ (by decide))
    generalize Toy.undo Toy.square r ((E % Toy.p + Toy.p - σ % Toy.p) % Toy.p) = u at lt back
    have q : (E / Toy.p * Toy.p + u) / Toy.p = E / Toy.p := by unfold Toy.p at *; omega
    have m : (E / Toy.p * Toy.p + u) % Toy.p = u := by unfold Toy.p at *; omega
    show (E / Toy.p * Toy.p + u) / Toy.p * Toy.p +
      (Toy.iter Toy.root r ((E / Toy.p * Toy.p + u) % Toy.p) + σ) % Toy.p = E
    rw [q,m,back]
    unfold Toy.p; omega

/-- **Why the seed must enter first.** With the seed last, all the work of an encode is on a word that
    does not depend on the key: a prover whose blocks hold the same data does that work once, holds the
    one word, and gets any block's encoding under any key by one addition. In `Toy.sloth` the roots are
    of a word the key has already masked. One execution; no assumption. -/
theorem Toy.late_shares_work (r B : Nat) : ∃ word : Nat, ∀ σ,
    (Toy.late r).encode σ B = B / Toy.p * Toy.p + (word + σ) % Toy.p :=
  ⟨Toy.iter Toy.root r (B % Toy.p),fun _ => rfl⟩

/-- One read after the keys are drawn: every block's key, the read's seed, the block read. -/
abbrev ReadRun (n : Nat) := (Fin n → Nat) × Nat × Fin n

def bitsOf (width x : Nat) : Fin width → Bool := fun i => x.testBit i

/-- **The missing claim, which defines the feasible region.** For every choice of the blocks' data, every
    `space` bits retained as a function of the keys (all the prover saw before the read's seed that it
    did not choose), and every circuit of at most `work` gates over the gates `eval` that reads the
    retained bits, the seed and the index: the reads it answers, out of `runs`, number at most
    `bound space work` (a fraction, numerator first) of them. A probability over executions when `runs`
    lists keys, seeds and indices uniformly. A `Prop` still to be proved; for a codec and H that `eval`'s
    gates compute, a bound below one at work below an encode's is a lower bound on circuits for an
    explicit function. With the codec's permutation and H as idealized primitives the claim is
    `Ideal.RegionIdeal`, which holds (`Ideal.region_ideal`); Core's gates output one bit and include no
    such gate, so that statement counts calls, not gates. -/
def Region {Op : Nat → Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (S : Scheme) (n width : Nat)
    (runs : List (ReadRun n)) (bound : Nat → Nat → Nat × Nat) : Prop :=
  ∀ (space work : Nat) (data : Fin n → Nat) (retain : (Fin n → Nat) → Fin space → Bool)
    (E : ReadRun n → Prop),
    fits eval E (Complexity.joint (fun r => retain r.1)
        (fun r => Sum.elim (bitsOf width r.2.1) (bitsOf width r.2.2.val)))
      (fun r => bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))) work →
    hits runs E * (bound space work).2 ≤ (bound space work).1 * runs.length

/-- The bound to expect of a codec that encodes a block of k bits word by word at `block` work, where
    recomputing a fraction of a block costs that fraction: a read is answered when the block's held
    fraction and the recomputed fraction reach one, so at work below a block's the answered share is at
    most space·block / (n·k·(block − work)), plus a guess of one in `guess`. With the permutation
    idealized the larger, linear bound is proved (`Ideal.parts`: held share plus recomputed share); the
    two have the same boundary for answering every read. -/
def wordwise (n k block guess : Nat) (space work : Nat) : Nat × Nat :=
  if work < block then (space * block * guess + n * k * (block - work),n * k * (block - work) * guess)
  else (1,1)

/-- **What consumes the claim**: a prover that answers every read lies in the region where the bound is
    at least one. -/
theorem space_or_work {Op : Nat → Type} {eval : ∀ {n}, Op n → (Fin n → Bool) → Bool} {S : Scheme}
    {n width : Nat} {runs : List (ReadRun n)} {bound : Nat → Nat → Nat × Nat}
    (region : Region eval S n width runs bound) (some : runs ≠ []) {space work : Nat}
    (data : Fin n → Nat) (retain : (Fin n → Nat) → Fin space → Bool)
    (all : fits eval (fun _ => True) (Complexity.joint (fun r => retain r.1)
        (fun r => Sum.elim (bitsOf width r.2.1) (bitsOf width r.2.2.val)))
      (fun r : ReadRun n => bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))) work) :
    (bound space work).2 ≤ (bound space work).1 := by
  have := region space work data retain (fun _ => True) all
  have full : hits runs (fun _ : ReadRun n => True) = runs.length := by simp [hits]
  rw [full,Nat.mul_comm] at this
  exact Nat.le_of_mul_le_mul_right this (List.length_pos_iff.mpr some)

/-- Under the word-by-word bound, answering every read with less than a block's work takes space: the
    held share space / (n·k) and the recomputed share work / block reach one, up to the guess. -/
theorem held_or_recomputed {Op : Nat → Type} {eval : ∀ {n}, Op n → (Fin n → Bool) → Bool} {S : Scheme}
    {n width k block guess : Nat} {runs : List (ReadRun n)}
    (region : Region eval S n width runs (wordwise n k block guess)) (some : runs ≠ []) {space work : Nat}
    (data : Fin n → Nat) (retain : (Fin n → Nat) → Fin space → Bool)
    (all : fits eval (fun _ => True) (Complexity.joint (fun r => retain r.1)
        (fun r => Sum.elim (bitsOf width r.2.1) (bitsOf width r.2.2.val)))
      (fun r : ReadRun n => bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))) work)
    (less : work < block) :
    n * k * (block - work) * guess ≤ space * block * guess + n * k * (block - work) := by
  have := space_or_work region some data retain all
  simpa [wordwise,less] using this

end Verity.ForcedReads
