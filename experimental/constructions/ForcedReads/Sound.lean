import constructions.ForcedReads.Expiry
import security.Proofs.Dataflow
import security.Definitions.Causality
import security.Proofs.Finite

/-! What acceptance establishes for any strategy, on Core's execution.

    ONE execution: the run of the graph is its turns one after another, and an accepted run's messages
    pass the check. Over the executions of one strategy as the coins vary: which messages are fixed
    before which coin. Then the sample: a COUNT over the sample coin alone. No assumption anywhere. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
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

/-- A chain of turns closed by a test of the verifier: if its run gives the verdict accept, the turns'
    messages pass the test. For any strategy and any coins. -/
theorem chain_accepted (σ : Strategy) (ω : Nat → Nat) (acts : List (∀ n, Action Ask n)) (check : List Message → Bool)
    (ok : ((σ.play "prover" (coins ω) (chain 0 (acts ++ [fun _ => .test "verifier" fun xs => check xs.tail]))
      (fun _ => some [])).run []).1 () = some [true]) :
    ∃ ms, (said (acts.foldl (turn σ "prover" (coins ω)) [])).mapM id = some ms ∧ check ms = true := by
  have run := (play_eq_turns σ "prover" (coins ω) (acts ++ [fun _ => .test "verifier" fun xs => check xs.tail])).2
  rw [run,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn] at ok
  have len := length_said_turns σ "prover" (coins ω) acts []
  have at_ : (some [] :: (said (acts.foldl (turn σ "prover" (coins ω)) []) ++
      [reply σ "prover" (coins ω) (acts.foldl (turn σ "prover" (coins ω)) [])
        fun _ => .test "verifier" fun xs => check xs.tail]))[
      (acts ++ [fun _ => Action.test (I := Ask) "verifier" fun xs => check xs.tail]).length]? =
      some (reply σ "prover" (coins ω) (acts.foldl (turn σ "prover" (coins ω)) [])
        fun _ => .test "verifier" fun xs => check xs.tail) := by
    have len' : (said (acts.foldl (turn σ "prover" (coins ω)) [])).length = acts.length := by simpa [said] using len
    rw [List.length_append,List.length_singleton,List.getElem?_cons_succ,
      List.getElem?_append_right (by rw [len']; exact Nat.le_refl _),len',Nat.sub_self]
    rfl
  rw [at_] at ok
  simp only [Option.join_some,reply] at ok
  generalize acts.foldl (turn σ "prover" (coins ω)) [] = L at ok ⊢
  cases all : (said L).mapM id with
  | none => simp [StateT.run,all,record_fst] at ok
  | some ms =>
    refine ⟨ms,rfl,?_⟩
    simp [StateT.run,all,record_fst,Action.test,Action.respond,PrivateInput.respond] at ok
    change some [check ms] = some [true] at ok
    simpa using ok

/-- **An accepted run's messages pass the verifier's check.** ONE execution, any strategy; no
    assumption. -/
theorem accepted (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S events σ ω = some [true]) :
    ∃ ms, (transcript S events σ ω).mapM id = some ms ∧ accepts S events (decs (widths S.widths events) ms) = true := by
  unfold transcript logAt
  rw [List.take_length]
  exact chain_accepted σ ω (moves S events (turns events))
    (fun ms => accepts S events (decs (widths S.widths events) ms)) ok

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

/-- **Two openings of a read hold the same data, or are a collision of the commitment.** ONE execution;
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

/-! A read alone. -/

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

/-! The sample. -/

/-- A uniform sample of t reads out of n, with repetition: the coin's t digits in base n. -/
def uniform : Nat → Nat → Nat → List Nat
  | 0, _, _ => []
  | t+1, coin, n => coin % n :: uniform t (coin / n) n

private theorem digits (n : Nat) (p p' : Nat → Bool) : ∀ m : Nat,
    (List.range (m*n)).countP (fun c => p (c % n) && p' (c / n)) =
      (List.range n).countP p * (List.range m).countP p' := by
  intro m
  induction m with
  | zero => simp
  | succ m ih =>
    have last : (List.range n).countP ((fun c => p (c % n) && p' (c / n)) ∘ fun j => m*n + j) =
        (List.range n).countP fun j => p j && p' m := List.countP_congr fun j mem => by
      have lt := List.mem_range.mp mem
      have pos : 0 < n := by omega
      simp [Nat.mod_eq_of_lt lt,Nat.mul_comm m n,Nat.mul_add_div pos,Nat.div_eq_of_lt lt]
    rw [Nat.succ_mul,List.range_add,List.countP_append,ih,List.countP_map,last,List.range_succ,
      List.countP_append,Nat.mul_add]
    cases h : p' m <;> simp [h]

theorem count_not {A : Type} (p : A → Bool) : ∀ l : List A,
    l.countP (fun x => !p x) + l.countP p = l.length := by
  intro l
  induction l with
  | nil => rfl
  | cons x l ih => simp only [List.countP_cons,List.length_cons]; cases p x <;> simp <;> omega

/-- **A sample misses e + 1 failing reads on few coins.** If more than e of n reads fail, the coins
    whose t sampled reads all pass number at most (n − (e+1))^t of the n^t: a share at most
    (1 − (e+1)/n)^t. A COUNT over the sample coin; no assumption. -/
theorem sampled (n : Nat) (bad : Nat → Bool) (e : Nat) (many : e < (List.range n).countP bad) :
    ∀ t : Nat, (List.range (n^t)).countP (fun coin => (uniform t coin n).all fun i => !bad i) ≤ (n-(e+1))^t
  | 0 => by simp [uniform]
  | t+1 => by
    have good : (List.range n).countP (fun i => !bad i) ≤ n - (e+1) := by
      have := count_not bad (List.range n)
      rw [List.length_range] at this
      omega
    have := digits n (fun i => !bad i) (fun c => (uniform t c n).all fun i => !bad i) (n^t)
    simp only [uniform,List.all_cons,Nat.pow_succ]
    rw [this,Nat.mul_comm]
    exact Nat.mul_le_mul (sampled n bad e many t) good

/-- The sample reads the coin modulo n^t: the coin's higher digits are not read. -/
theorem uniform_block (n : Nat) : ∀ (t k c : Nat), uniform t (k * n^t + c) n = uniform t c n
  | 0, _, _ => rfl
  | t+1, k, c => by
    rcases Nat.eq_zero_or_pos n with rfl | pos
    · simp [Nat.pow_succ]
    · have m : (k * n^(t+1) + c) % n = c % n := by
        rw [Nat.pow_succ,← Nat.mul_assoc,Nat.add_comm,Nat.add_mul_mod_self_right]
      have d : (k * n^(t+1) + c) / n = k * n^t + c / n := by
        rw [Nat.pow_succ,← Nat.mul_assoc,Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.add_comm]
      simp only [uniform,m,d,uniform_block n t]

/-- **The sample, for a coin of any range.** A coin uniform below `coins` (a coin of w bits: 2^w) is
    read modulo n^t. If more than e of n reads fail, the coins whose t sampled reads all pass number at
    most (coins / n^t + 1)·(n − (e+1))^t: a share at most (1 − (e+1)/n)^t·(1 + n^t/coins). A COUNT over
    the sample coin; no assumption. -/
theorem sampled_any (n : Nat) (bad : Nat → Bool) (e : Nat) (many : e < (List.range n).countP bad)
    (t coins : Nat) :
    (List.range coins).countP (fun coin => (uniform t coin n).all fun i => !bad i) ≤
      (coins / n^t + 1) * (n-(e+1))^t := by
  have blocks : ∀ k : Nat, (List.range (k * n^t)).countP (fun coin => (uniform t coin n).all fun i => !bad i) ≤
      k * (n-(e+1))^t := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.succ_mul,List.range_add,List.countP_append,List.countP_map,Nat.succ_mul]
      refine Nat.add_le_add ih (Nat.le_trans (Nat.le_of_eq (List.countP_congr fun c _ => ?_)) (sampled n bad e many t))
      simp [uniform_block]
  have pos : 0 < n^t := Nat.pow_pos (Nat.pos_of_ne_zero fun h => by subst h; simp at many)
  have le : coins ≤ (coins / n^t + 1) * n^t := by
    have := Nat.div_add_mod coins (n^t); have := Nat.mod_lt coins pos
    rw [Nat.succ_mul,Nat.mul_comm]; omega
  obtain ⟨extra,eq⟩ := Nat.exists_eq_add_of_le le
  refine Nat.le_trans ?_ (blocks _)
  rw [eq,List.range_add,List.countP_append]
  exact Nat.le_add_right _ _

theorem view_append (rest : List (List Nat)) (events : List Event) (ms : List (List Nat)) (v0 v : View)
    (parsed : view events ms v0 = some (v,[])) : view events (ms ++ rest) v0 = some (v,rest) := by
  fun_induction view events ms v0 with
  | case1 ms v0 => simp only [Option.some.injEq,Prod.mk.injEq] at parsed; simp [view,parsed.1,parsed.2]
  | case2 j es c σ ms v0 ih => simpa [view] using ih parsed
  | case3 j es σ ms v0 ih => simpa [view] using ih parsed
  | case4 es j s h ms v0 ih =>
    cases hc : v0.data.lookup j with
    | none => simp [hc] at parsed
    | some c =>
      cases hk : v0.keys.lookup j with
      | none => simp [hc,hk] at parsed
      | some σ => simpa [view,hc,hk] using ih c σ (by simpa [hc,hk] using parsed)
  | case5 => simp at parsed

/-- **The sample, on the verifier's check.** The events' messages ms are fixed before the sample coin
    (`fixed_before`, for any strategy). If more than e of their n reads have no opening under which the
    read's relation holds, the check passes, for some openings sent after the coin, on at most
    (n − (e+1))^t of the n^t sample coins. The reads the coin does not pick are bounded through this
    count and nothing else. A COUNT over the sample coin; no assumption. The coin is a number below
    n^t; the graph's coin turn carries it when its width (`Widths.coin`) holds n^t. -/
theorem sample_catches (S : Scheme) (t : Nat) (sample : S.sample = uniform t) (events : List Event)
    (ms : List (List Nat)) (v : View) (parsed : view events ms {} = some (v,[])) (e : Nat)
    (many : e < hits (List.range v.reads.length) fun i =>
      ¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt) :
    hits (List.range (v.reads.length^t)) (fun coin => ∃ ws, accepts S events (ms ++ [[coin],ws]) = true) ≤
      (v.reads.length - (e+1))^t := by
  classical
  let bad (i : Nat) : Bool := decide (¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt)
  have many' : e < (List.range v.reads.length).countP bad := by
    rwa [hits.count _ bad fun i => by simp [bad]] at many
  refine Nat.le_trans (hits.mono _ fun coin ⟨ws,ok⟩ => ?_) (Nat.le_trans (Nat.le_of_eq
    (hits.count _ (fun coin => (uniform t coin v.reads.length).all fun i => !bad i) fun _ => Iff.rfl))
    (sampled _ bad e many' t))
  obtain ⟨v',coin',ws',eq,holds⟩ := accepts_holds S events _ ok
  rw [view_append _ _ _ _ _ parsed] at eq
  cases eq
  rw [sample] at holds
  exact List.all_eq_true.mpr fun i mem => by simpa [bad] using holds i mem

/-- **What an accepted run fixes.** In an accepted run of any strategy, the messages parse into a
    view, and every read the sample coin picks carries the digest H(seed, Encode(key, B)) of data B
    that the block's commitment opens to. ONE execution; no assumption. -/
theorem run_fixes_digests (S : Scheme) (events : List Event) (σ : Rounds.Execution.Strategy) (ω : Nat → Nat)
    (ok : verdict S events σ ω = some [true]) : ∃ ms v coin ws,
      (transcript S events σ ω).mapM id = some ms ∧ view events (decs (widths S.widths events) ms) {} = some (v,[[coin],ws]) ∧
      ∀ i ∈ S.sample coin v.reads.length, ∃ r B salt, v.reads[i]? = some r ∧
        r.commitment = S.commit B salt ∧ r.digest = S.hash r.seed (S.codec.encode r.key B) := by
  obtain ⟨ms,said,pass⟩ := accepted S events σ ω ok
  obtain ⟨v,coin,ws,eq,holds⟩ := accepts_holds S events _ pass
  exact ⟨ms,v,coin,ws,said,eq,holds⟩

/-! A run of passes. -/

/-- The messages of a strategy's run of passes, before the verdict. -/
def passTranscript (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (((passTurns passes).map fun prover => if prover then
      (fun n => (⟨"prover",.ask (.plan "prover"),fun plan xs => (honestPasses S plan (closed passes)
        (decs (passWidths S.widths passes) xs.tail) {}).map (encAt (passWidths S.widths passes) xs.tail)⟩ : Action Ask n))
      else coinTurn (passWidths S.widths passes) "verifier").foldl (turn σ "prover" (coins ω)) [])

/-- What the check of a run of passes establishes, pass by pass: the pass's messages parse into a view
    from the commitments and keys the view held when the pass began, and every read the pass's own
    coin picks has an opening under which its relation holds. -/
def PassesHold (S : Scheme) : List (List Event) → List (List Nat) → View → Prop
  | [], _, _ => True
  | es :: rest, ms, v => ∃ v' coin ws ms', view es ms {v with reads := []} = some (v',[coin] :: ws :: ms') ∧
      (∀ t ∈ S.sample coin v'.reads.length, ∃ r B salt, v'.reads[t]? = some r ∧
        r.commitment = S.commit B salt ∧ r.digest = S.hash r.seed (S.codec.encode r.key B)) ∧
      PassesHold S rest ms' v'

theorem acceptsPasses_holds (S : Scheme) : ∀ (passes : List (List Event)) (ms : List (List Nat)) (v : View),
    acceptsPasses S passes ms v = true → PassesHold S passes ms v
  | [], _, _, _ => trivial
  | es :: rest, ms, v, ok => by
    unfold acceptsPasses at ok
    split at ok
    · next v' coin ws ms' eq =>
      simp only [Bool.and_eq_true] at ok
      refine ⟨v',coin,ws,ms',eq,fun t mem => ?_,acceptsPasses_holds S rest ms' v' ok.2⟩
      obtain ⟨r,B,salt,E,at_,checks,_,_⟩ := opened_checks S v'.reads _ ws ok.1 t mem
      exact ⟨r,B,salt,at_,((Read.checks_iff S r B salt E).mp checks).1⟩
    · cases ok

/-- **An accepted run of passes fixes every pass's sampled digests.** ONE execution of Core's graph
    over the passes, any strategy; no assumption: in every pass, every read the pass's own coin opens
    carries H(seed, Encode(key, B)) under the commitment and key the block had when the read was named,
    for data B the commitment opens to. -/
theorem passes_fix_digests (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat)
    (ok : passVerdict S passes σ ω = some [true]) : ∃ ms, (passTranscript S passes σ ω).mapM id = some ms ∧
      PassesHold S passes (decs (passWidths S.widths passes) ms) {} := by
  obtain ⟨ms,said,pass⟩ := chain_accepted σ ω _
    (fun ms => acceptsPasses S passes (decs (passWidths S.widths passes) ms) {}) ok
  exact ⟨ms,said,acceptsPasses_holds S passes _ _ pass⟩

end Constructions.ForcedReads
