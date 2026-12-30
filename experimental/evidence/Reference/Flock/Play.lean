module

public import constructions.Flock.Rounds
public import evidence.Proofs.Reference.Handler

/-! Flock's session on Core's execution: each of the prover's turns is
    delivered every earlier message, so what it was delivered before is a
    function of what it is delivered now, and a prover that remembers
    everything is one that answers from its turn's arguments. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument
open Rounds Rounds.Execution

/-- The delivery of one earlier turn, if it is a reply below the length. -/
def slot (xs : List Rounds.Message) : Turn × Nat → Option (List Rounds.Message)
  | (.reply,j) => if j < xs.length then some (xs.take j) else none
  | (.coins _,_) => none

/-- What the prover was delivered before the turn that is delivered `xs`:
    at each reply position below the length of `xs`, the messages before
    that position. -/
def earlier (turns : List Turn) (xs : List Rounds.Message) : List (List Rounds.Message) :=
  turns.zipIdx.filterMap (slot xs)

/-- The prover `σ` as a function of its turn's arguments in a session
    with these turns. -/
def remembered (turns : List Turn) (σ : Strategy) (xs : List Rounds.Message) : Option Rounds.Message :=
  σ (earlier turns xs ++ [xs])

/-- The delivery a turn adds for the prover: a reply's arguments. -/
def own (ms : List Rounds.Message) : Turn → List (List Rounds.Message)
  | .reply => [ms]
  | .coins _ => []

private theorem filterMap_same {α β : Type} {f g : α → Option β} : ∀ {l : List α}, (∀ e ∈ l, f e = g e) →
    l.filterMap f = l.filterMap g
  | [], _ => rfl
  | e :: l, h => by
    rw [List.filterMap_cons,List.filterMap_cons,h e (by simp),filterMap_same fun e mem => h e (by simp [mem])]

theorem slots_concat (start : Nat) {turns pre post : List Turn} {t : Turn} (split : turns = pre ++ t :: post)
    {ms : List Rounds.Message} (len : ms.length = start + pre.length) (m : Rounds.Message) :
    (turns.zipIdx start).filterMap (slot (ms ++ [m])) = (turns.zipIdx start).filterMap (slot ms) ++ own ms t := by
  have front : (pre.zipIdx start).filterMap (slot (ms ++ [m])) = (pre.zipIdx start).filterMap (slot ms) := by
    apply filterMap_same
    rintro ⟨u,j⟩ mem
    have lt : j < start + pre.length := by
      have := List.snd_lt_add_of_mem_zipIdx mem
      omega
    cases u with
    | coins => rfl
    | reply =>
      have a : j < (ms ++ [m]).length := by simp; omega
      have b : j < ms.length := by omega
      simp only [slot,a,b,ite_true,List.take_append_of_le_length (Nat.le_of_lt b)]
  have back : ∀ ys : List Rounds.Message, ys.length ≤ start + pre.length + 1 →
      (post.zipIdx (start + pre.length + 1)).filterMap (slot ys) = [] := by
    intro ys short
    apply List.filterMap_eq_nil_iff.mpr
    rintro ⟨u,j⟩ mem
    have le : start + pre.length + 1 ≤ j := List.le_snd_of_mem_zipIdx mem
    cases u with
    | coins => rfl
    | reply =>
      have a : ¬ j < ys.length := by omega
      simp only [slot,a,ite_false]
  rw [split]
  simp only [List.zipIdx_append,List.zipIdx_cons,List.filterMap_append,List.filterMap_cons,front,
    back (ms ++ [m]) (by simp [len]),back ms (by omega)]
  cases t with
  | coins => simp [slot,own]
  | reply => simp [slot,own,len]

theorem earlier_concat {turns pre post : List Turn} {t : Turn} (split : turns = pre ++ t :: post)
    {ms : List Rounds.Message} (len : ms.length = pre.length) (m : Rounds.Message) :
    earlier turns (ms ++ [m]) = earlier turns ms ++ own ms t :=
  slots_concat 0 split (by simpa using len) m

/-- No turn at `start` or later is below a length of at most `start`. -/
theorem slots_short (start : Nat) (turns : List Turn) {xs : List Rounds.Message} (short : xs.length ≤ start) :
    (turns.zipIdx start).filterMap (slot xs) = [] := by
  apply List.filterMap_eq_nil_iff.mpr
  rintro ⟨u,j⟩ mem
  have le : start ≤ j := List.le_snd_of_mem_zipIdx mem
  cases u with
  | coins => rfl
  | reply =>
    have a : ¬ j < xs.length := by omega
    simp only [slot,a,ite_false]

/-- A wire by its number, absent outside the scope. -/
def look {k : Nat} (m : Fin k → Option Rounds.Message) (j : Nat) : Option Rounds.Message :=
  if h : j < k then m ⟨j,h⟩ else none

theorem mapM_id_some {l : List (Option Rounds.Message)} {xs : List Rounds.Message} :
    l.mapM id = some xs ↔ l = xs.map some := by
  induction l generalizing xs with
  | nil => cases xs <;> simp
  | cons a l ih =>
    rw [List.mapM_cons]
    cases a with
    | none => cases xs <;> simp
    | some v =>
      cases h : l.mapM id with
      | none =>
        have no : ∀ ys : List Rounds.Message, l ≠ ys.map some := fun ys eq => by
          rw [ih.mpr eq] at h; cases h
        cases xs with
        | nil => simp
        | cons y ys => simpa using fun _ => no ys
      | some zs =>
        have eq := ih.mp h
        subst eq
        cases xs with
        | nil => simp
        | cons y ys =>
          simp only [List.map_cons,List.cons.injEq,Option.some.injEq]
          change some (v :: zs) = some (y :: ys) ↔ _
          constructor
          · intro e; cases e; exact ⟨rfl,rfl⟩
          · rintro ⟨rfl,same⟩
            rw [(List.map_inj_right fun _ _ e => Option.some.inj e).mp same]

variable {I : Inputs}

/-- One action of the graph with its wires named once, on Core's run. -/
theorem play_readWired (a : Answers I) {k : Nat} {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (act : Protocol.Op I .any deps.length) (w : Fin k → S) (rest : Protocol I (S ⊕ Unit) O)
    (x : S → Option Rounds.Message) (h0 : Log) :
    (play a (readWired deps early act w rest) x).run h0 =
      (play a rest (Sum.elim x fun _ =>
          answer a (nextTurn h0 act.party) act ((deps.map (look (x ∘ w))).mapM id))).run
        (h0 ++ [.turn (nextTurn h0 act.party) act.party ((deps.map (look (x ∘ w))).mapM id)
          (answer a (nextTurn h0 act.party) act ((deps.map (look (x ∘ w))).mapM id))]) := by
  have args : (List.ofFn fun j : Fin deps.length => x (w
      ((⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩ : Vector (Fin k) deps.length).get j))) =
      deps.map (look (x ∘ w)) := by
    apply List.ext_getElem
    · simp
    · intro i h₁ h₂
      simp [Vector.get,look,early _ (List.getElem_mem _)]
  unfold play readWired interactFlow
  simp only [Verity.Dataflow.foldActions_action,Function.comp_def]
  rw [args]
  rfl

theorem look_wired {k : Nat} {S : Type} (w : Fin k → S) (x : S → Option Rounds.Message) (y : Option Rounds.Message) :
    (List.range (k+1)).map (look ((Sum.elim x fun _ => y) ∘ wired w)) = (List.range k).map (look (x ∘ w)) ++ [y] := by
  rw [List.range_succ,List.map_append]
  congr 1
  · apply List.map_congr_left
    intro j mem
    have lt : j < k := List.mem_range.mp mem
    simp [look,wired,lt,Nat.lt_succ_of_lt lt]
  · simp [look,wired]

/-- Each delivery to the prover in the log comes after exactly the
    deliveries `E` names for it. -/
def Good (E : List Rounds.Message → List (List Rounds.Message)) (h : Log) : Prop :=
  ∀ (h' : Log) (i : Nat) (xs : List Rounds.Message) (y : Option Rounds.Message),
    h' ++ [.turn i "prover" (some xs) y] <+: h → delivered "prover" h' = E xs

variable {E : List Rounds.Message → List (List Rounds.Message)}

theorem Good.push {h : Log} (ok : Good E h) (e : Delivery)
    (new : ∀ i xs y, e = .turn i "prover" (some xs) y → delivered "prover" h = E xs) :
    Good E (h ++ [e]) := by
  intro h' i xs y pre
  rcases List.prefix_concat_iff.mp pre with eq | inside
  · obtain ⟨rfl,one⟩ := List.append_inj' eq rfl
    exact new i xs y (by simpa using one.symm)
  · exact ok h' i xs y inside

/-- When every wire so far is present, the log has delivered to the
    prover what `E` names for those messages. -/
def Linked (E : List Rounds.Message → List (List Rounds.Message)) {k : Nat} (m : Fin k → Option Rounds.Message)
    (h : Log) : Prop :=
  ∀ ms : List Rounds.Message, (List.range k).map (look m) = ms.map some → delivered "prover" h = E ms

/-- One more wire: `add` is what its turn delivers to the prover. -/
theorem Linked.next {k : Nat} {S : Type} {w : Fin k → S} {x : S → Option Rounds.Message} {h : Log}
    (link : Linked E (x ∘ w) h) (y : Option Rounds.Message) (e : Delivery)
    (add : List Rounds.Message → List (List Rounds.Message))
    (concat : ∀ (ms : List Rounds.Message) (mv : Rounds.Message), ms.length = k → E (ms ++ [mv]) = E ms ++ add ms)
    (grow : ∀ ms : List Rounds.Message, (List.range k).map (look (x ∘ w)) = ms.map some → y.isSome →
      delivered "prover" (h ++ [e]) = delivered "prover" h ++ add ms) :
    Linked E ((Sum.elim x fun _ => y) ∘ wired w) (h ++ [e]) := by
  intro all eq
  rw [look_wired] at eq
  rcases List.eq_nil_or_concat all with rfl | ⟨ms,mv,rfl⟩
  · simp at eq
  · rw [List.concat_eq_append] at eq ⊢
    rw [List.map_append] at eq
    obtain ⟨front,last⟩ := List.append_inj' eq rfl
    have some_ : y = some mv := by simpa using last
    have len : ms.length = k := by
      have := congrArg List.length front
      simp at this; omega
    rw [grow ms front (by simp [some_]),link ms front,concat ms mv len]

theorem delivered_other {p q : Party} (other : q ≠ p) (i : Nat) (args : Option (List Rounds.Message))
    (y : Option Rounds.Message) : delivered p [.turn i q args y] = [] := by
  cases args <;> simp [delivered,other]

theorem earlier_nil (turns : List Turn) : earlier turns [] = [] := by
  apply List.filterMap_eq_nil_iff.mpr
  rintro ⟨u,j⟩ -
  cases u <;> simp [slot]

/-- Along Flock's turns from position `start`, where each reply reads
    every earlier message, the log keeps `Good`: `E` gains a reply's
    arguments and nothing at a coin turn. -/
theorem play_good (turns : List Turn) (check : List Rounds.Message → Bool) (a : Answers Ask) (seen : List Nat)
    (start : Nat) (earlier : ∀ j ∈ seen, j < start)
    (reads : ∀ i, Turn.reads seen start i .reply = List.range (start+i))
    (concat : ∀ (pre post : List Turn) (t : Turn) (ms : List Rounds.Message) (mv : Rounds.Message),
      turns = pre ++ t :: post → ms.length = start + pre.length → E (ms ++ [mv]) = E ms ++ own ms t) :
    ∀ (ts : List Turn) (i : Nat) {S : Type} (w : Fin (start+i) → S) (x : S → Option Rounds.Message) (h0 : Log)
      (pre : List Turn), turns = pre ++ ts → pre.length = i → Good E h0 → Linked E (x ∘ w) h0 →
      Good E ((play a (turnsWired seen start earlier check i w ts) x).run h0).2
  | [], i, S, w, x, h0, pre, _, _, good, _ => by
    unfold turnsWired
    rw [play_readWired]
    exact good.push _ fun _ _ _ eq => by
      injection eq with _ party
      have other : ("verifier" : Party) = "prover" := party
      exact absurd other (by decide)
  | t :: ts, i, S, w, x, h0, pre, split, at_, good, link => by
    unfold turnsWired
    rw [play_readWired]
    refine play_good turns check a seen start earlier reads concat ts (i+1) (wired w) _ _ (pre ++ [t])
      (by simp [split]) (by simp [at_]) ?_ ?_
    · cases t with
      | reply =>
        refine good.push _ fun _ xs _ eq => ?_
        injection eq with _ _ args
        rw [reads] at args
        exact link xs (mapM_id_some.mp args)
      | coins bits =>
        refine good.push _ fun _ _ _ eq => ?_
        injection eq with _ party
        have other : ("verifier" : Party) = "prover" := party
        exact absurd other (by decide)
    · refine link.next _ _ (fun ms => own ms t)
        (fun ms mv len => concat pre ts t ms mv split (by rw [len,at_])) fun ms present _ => ?_
      cases t with
      | reply =>
        have args : ((Turn.reads seen start i .reply).map (look (x ∘ w))).mapM id = some ms := by
          rw [reads]; exact mapM_id_some.mpr present
        rw [Strategy.delivered_append,args]
        simp [delivered,own,Turn.action]
      | coins bits =>
        rw [Strategy.delivered_append]
        change _ ++ delivered "prover" [.turn _ "verifier" _ _] = _
        rw [delivered_other (by decide)]
        rfl

/-- **In Flock's session every delivery to the prover determines the
    earlier ones**: a turn of the prover that is delivered `xs` comes
    after exactly the deliveries `earlier turns xs`, in Core's run of
    any reply table. -/
theorem graphOf_good (turns : List Turn) (check : List Rounds.Message → Bool) (a : Answers Ask)
    (x : Fin 0 → Option Rounds.Message) : Good (earlier turns) ((play a (graphOf turns check) x).run []).2 :=
  play_good turns check a [] 0 (fun _ h => nomatch h) (fun i => by simp [Turn.reads,List.range_eq_range'])
    (fun pre post t ms mv split len => earlier_concat split (by simpa using len) mv)
    turns 0 (fun j => j) x [] [] rfl rfl
    (fun h' _ _ _ pre => by simp at pre)
    (fun ms eq => by
      have : ms = [] := by simpa using eq.symm
      subst this
      simp [delivered,earlier_nil])

/-- Where every run of a graph keeps `Good E`, the run of any strategy is
    the run of the prover that answers from its turn's arguments, with
    `E` naming what it was delivered before. -/
theorem strategy_of_good {X Y : Type} (g : Protocol Ask X Y) (x : X → Option Rounds.Message)
    (good : ∀ a : Answers Ask, Good E ((play a g x).run []).2) (σ : Strategy) (input : Nat → Provider Ask Id) :
    (σ.play "prover" input g x).run [] =
      ((Strategy.last fun xs => σ (E xs ++ [xs])).play "prover" input g x).run [] := by
  rw [← Strategy.play_answers σ]
  refine play_eq_strategy (σ.answers "prover" input g x) (Strategy.last fun xs => σ (E xs ++ [xs])) g x
    fun h i xs y inside => ?_
  have before := good _ h i xs y inside
  change (σ.answers "prover" input g x).reply (nextTurn h "prover") =
    Strategy.last (fun xs => σ (E xs ++ [xs])) (delivered "prover" h ++ [xs])
  rw [Strategy.play_answers] at inside
  obtain ⟨t,eq⟩ := inside
  change h ++ [Delivery.turn i "prover" (some xs) y] ++ t = _ at eq
  have one : delivered "prover" [.turn i "prover" (some xs) y] = [xs] := by simp [delivered]
  have took : (delivered "prover" ((σ.play "prover" input g x).run []).2).take
      (nextTurn h "prover" + 1) = delivered "prover" h ++ [xs] := by
    rw [← eq,Strategy.delivered_append,Strategy.delivered_append,one,
      List.take_append_of_le_length (by simp [length_delivered])]
    exact List.take_of_length_le (by simp [length_delivered])
  rw [Strategy.answers_reply]
  simp only [took]
  have len : (E xs).length = nextTurn h "prover" := by rw [← before,length_delivered]
  simp [Strategy.last,before,len]

/-- **A prover that remembers everything is one that answers from its
    turn's arguments.** In Flock's session the run of any strategy is the
    run of `remembered turns σ`, which reads the arguments of its turn
    alone. -/
theorem graphOf_strategy (turns : List Turn) (check : List Rounds.Message → Bool) (σ : Strategy)
    (input : Nat → Provider Ask Id) (x : Fin 0 → Option Rounds.Message) :
    (σ.play "prover" input (graphOf turns check) x).run [] =
      ((Strategy.last (remembered turns σ)).play "prover" input (graphOf turns check) x).run [] :=
  strategy_of_good _ x (fun a => graphOf_good turns check a x) σ input

/-! Two stages: the prover's commitment, a challenge, its second
    commitment that reads the challenge, a second challenge, then Flock's
    turns, whose replies read all four and every earlier turn. -/

/-- The graph of two stages around Flock's turns, each wire named once. -/
def twoStage (a0 : Protocol.Op Ask .any 0) (a1 a2 a3 : Protocol.Op Ask .any 1) (turns : List Turn) (check : List Rounds.Message → Bool) :
    Protocol Ask (Fin 0) Unit :=
  let w : Fin 0 → Fin 0 := fun j => j
  readWired [] (fun _ h => nomatch h) a0 w <|
  readWired [0] (fun _ h => by simp at h; omega) a1 (wired w) <|
  readWired [1] (fun _ h => by simp at h; omega) a2 (wired (wired w)) <|
  readWired [2] (fun _ h => by simp at h; omega) a3 (wired (wired (wired w))) <|
  turnsWired [0,1,2,3] 4 (fun a h => by simp at h; omega) check 0 (wired (wired (wired (wired w)))) turns

/-- What the prover was delivered before the turn that is delivered `xs`
    in a two-stage session: nothing at its first commitment, the empty
    delivery at its second, then that, the first challenge and Flock's
    earlier deliveries. -/
def earlierTwo (turns : List Turn) (xs : List Rounds.Message) : List (List Rounds.Message) :=
  (if 0 < xs.length then [[]] else []) ++ (if 2 < xs.length then [(xs.take 2).drop 1] else []) ++
    (turns.zipIdx 4).filterMap (slot xs)

/-- The prover `σ` as a function of its turn's arguments in a two-stage
    session. -/
def rememberedTwo (turns : List Turn) (σ : Strategy) (xs : List Rounds.Message) : Option Rounds.Message :=
  σ (earlierTwo turns xs ++ [xs])

theorem twoStage_good {a0 : Protocol.Op Ask .any 0} {a1 a2 a3 : Protocol.Op Ask .any 1} (p0 : a0.party = "prover")
    (p1 : a1.party = "verifier") (p2 : a2.party = "prover") (p3 : a3.party = "verifier") (turns : List Turn)
    (check : List Rounds.Message → Bool) (a : Answers Ask) (x : Fin 0 → Option Rounds.Message) :
    Good (earlierTwo turns) ((play a (twoStage a0 a1 a2 a3 turns check) x).run []).2 := by
  unfold twoStage
  simp only [play_readWired]
  have verifier : ("verifier" : Party) ≠ "prover" := by decide
  have short : ∀ {xs : List Rounds.Message}, xs.length ≤ 4 → (turns.zipIdx 4).filterMap (slot xs) = [] :=
    fun le => slots_short 4 turns le
  refine play_good turns check a [0,1,2,3] 4 _ (fun i => by
      simp only [Turn.reads,List.range_eq_range']; rw [← List.range'_append_1]; rfl)
    (fun pre post t ms mv split len => ?_) turns 0 _ _ _ [] rfl rfl ?_ ?_
  · have four : 4 ≤ ms.length := by omega
    have two : (List.take 2 (ms ++ [mv])).drop 1 = (List.take 2 ms).drop 1 := by
      rw [List.take_append_of_le_length (by omega)]
    simp only [earlierTwo,slots_concat 4 split len mv,two,List.length_append,List.length_singleton,
      show 0 < ms.length + 1 from by omega,show 2 < ms.length + 1 from by omega,show 0 < ms.length from by omega,
      show 2 < ms.length from by omega,ite_true,List.append_assoc]
  · refine Good.push (Good.push (Good.push (Good.push (fun h' _ _ _ pre => by simp at pre) _ ?_) _ ?_) _ ?_) _ ?_
    · intro i xs y eq
      injection eq with _ _ args
      have : xs = [] := by simpa using args.symm
      subst this
      simp [delivered,earlierTwo,short]
    · intro i xs y eq
      injection eq with _ party
      exact absurd (p1.symm.trans party) verifier
    · intro i xs y eq
      injection eq with _ _ args
      have one : xs.length = 1 := by
        have := congrArg List.length (mapM_id_some.mp args)
        simpa using this.symm
      rw [Strategy.delivered_append,p1,delivered_other verifier,p0]
      simp [delivered,earlierTwo,short,one]
    · intro i xs y eq
      injection eq with _ party
      exact absurd (p3.symm.trans party) verifier
  · refine Linked.next (Linked.next (Linked.next (Linked.next (h := []) ?_ _ _ (fun _ => [[]]) ?_ ?_) _ _
      (fun _ => []) ?_ ?_) _ _ (fun ms => [(ms.take 2).drop 1]) ?_ ?_) _ _ (fun _ => []) ?_ ?_
    · intro ms eq
      have : ms = [] := by simpa using eq.symm
      subst this
      simp [delivered,earlierTwo,short]
    · intro ms mv len
      have : ms = [] := List.eq_nil_of_length_eq_zero len
      subst this
      simp [earlierTwo,short]
    · intro ms _ _
      rw [Strategy.delivered_append,p0]
      simp [delivered]
    · intro ms mv len
      simp [earlierTwo,short,len]
    · intro ms _ _
      rw [Strategy.delivered_append,p1,delivered_other verifier,List.append_nil]
    · intro ms mv len
      have full : ms.take 2 = ms := List.take_of_length_le (by omega)
      simp [earlierTwo,short,len,full]
    · intro ms present _
      have hlen : ms.length = 2 := by
        have := congrArg List.length present
        simpa using this.symm
      obtain ⟨u,v,rfl⟩ : ∃ u v, ms = [u,v] := by
        match ms, hlen with
        | [u,v], _ => exact ⟨u,v,rfl⟩
        | [], h => simp at h
        | [_], h => simp at h
        | _ :: _ :: _ :: _, h => simp at h
      have at1 := congrArg (fun l => l[1]?) present
      simp at at1
      rw [Strategy.delivered_append,p2]
      simp [delivered,at1]
    · intro ms mv len
      have two : (List.take 2 (ms ++ [mv])).drop 1 = (List.take 2 ms).drop 1 := by
        rw [List.take_append_of_le_length (by omega)]
      simp [earlierTwo,short,len,two]
    · intro ms _ _
      rw [Strategy.delivered_append,p3,delivered_other verifier,List.append_nil]

/-- **A prover that remembers everything is one that answers from its
    turn's arguments, in a two-stage session.** -/
theorem twoStage_strategy {a0 : Protocol.Op Ask .any 0} {a1 a2 a3 : Protocol.Op Ask .any 1} (p0 : a0.party = "prover")
    (p1 : a1.party = "verifier") (p2 : a2.party = "prover") (p3 : a3.party = "verifier") (turns : List Turn)
    (check : List Rounds.Message → Bool) (σ : Strategy) (input : Nat → Provider Ask Id)
    (x : Fin 0 → Option Rounds.Message) :
    (σ.play "prover" input (twoStage a0 a1 a2 a3 turns check) x).run [] =
      ((Strategy.last (rememberedTwo turns σ)).play "prover" input (twoStage a0 a1 a2 a3 turns check) x).run [] :=
  strategy_of_good _ x (fun a => twoStage_good p0 p1 p2 p3 turns check a x) σ input

end Verity.Flock.Argument
