import evidence.Constructions.Flock.Rounds
import evidence.Proofs.Reference.Handler

/-! Flock's session on Core's execution: each of the prover's turns is
    delivered every earlier message, so what it was delivered before is a
    function of what it is delivered now, and a prover that remembers
    everything is one that answers from its turn's arguments. -/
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

theorem earlier_concat {turns pre post : List Turn} {t : Turn} (split : turns = pre ++ t :: post)
    {ms : List Rounds.Message} (len : ms.length = pre.length) (m : Rounds.Message) :
    earlier turns (ms ++ [m]) = earlier turns ms ++ own ms t := by
  have front : pre.zipIdx.filterMap (slot (ms ++ [m])) = pre.zipIdx.filterMap (slot ms) := by
    apply filterMap_same
    rintro ⟨u,j⟩ mem
    have lt : j < pre.length := by simpa using List.snd_lt_add_of_mem_zipIdx mem
    cases u with
    | coins => rfl
    | reply =>
      have a : j < (ms ++ [m]).length := by simp; omega
      have b : j < ms.length := by omega
      simp only [slot,a,b,ite_true,List.take_append_of_le_length (Nat.le_of_lt b)]
  have back : ∀ ys : List Rounds.Message, ys.length ≤ pre.length + 1 →
      (post.zipIdx (0 + pre.length + 1)).filterMap (slot ys) = [] := by
    intro ys short
    apply List.filterMap_eq_nil_iff.mpr
    rintro ⟨u,j⟩ mem
    have le : 0 + pre.length + 1 ≤ j := List.le_snd_of_mem_zipIdx mem
    cases u with
    | coins => rfl
    | reply =>
      have a : ¬ j < ys.length := by omega
      simp only [slot,a,ite_false]
  unfold earlier
  rw [split]
  simp only [List.zipIdx_append,List.zipIdx_cons,List.filterMap_append,List.filterMap_cons,front,
    back (ms ++ [m]) (by simp [len]),back ms (by omega)]
  cases t with
  | coins => simp [slot,own]
  | reply => simp [slot,own,len]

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
    (act : Action I deps.length) (w : Fin k → S) (rest : Dataflow (Action I) WireFn (S ⊕ Unit) O)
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
  simp only [Dataflow.foldM,Function.comp_def]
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
    deliveries `earlier` names for it. -/
def Good (turns : List Turn) (h : Log) : Prop :=
  ∀ (h' : Log) (i : Nat) (xs : List Rounds.Message) (y : Option Rounds.Message),
    h' ++ [.turn i "prover" (some xs) y] <+: h → delivered "prover" h' = earlier turns xs

theorem Good.push {turns : List Turn} {h : Log} (ok : Good turns h) (e : Delivery)
    (new : ∀ i xs y, e = .turn i "prover" (some xs) y → delivered "prover" h = earlier turns xs) :
    Good turns (h ++ [e]) := by
  intro h' i xs y pre
  rcases List.prefix_concat_iff.mp pre with eq | inside
  · obtain ⟨rfl,one⟩ := List.append_inj' eq rfl
    exact new i xs y (by simpa using one.symm)
  · exact ok h' i xs y inside

/-- When every wire so far is present, the log has delivered to the
    prover what `earlier` names for those messages. -/
def Linked (turns : List Turn) {k : Nat} (m : Fin k → Option Rounds.Message) (h : Log) : Prop :=
  ∀ ms : List Rounds.Message, (List.range k).map (look m) = ms.map some → delivered "prover" h = earlier turns ms

theorem Linked.next {turns pre post : List Turn} {t : Turn} (split : turns = pre ++ t :: post) {k : Nat}
    (at_ : pre.length = k) {S : Type} {w : Fin k → S} {x : S → Option Rounds.Message} {h : Log}
    (link : Linked turns (x ∘ w) h) (y : Option Rounds.Message) (e : Delivery)
    (grow : ∀ ms : List Rounds.Message, (List.range k).map (look (x ∘ w)) = ms.map some → y.isSome →
      delivered "prover" (h ++ [e]) = delivered "prover" h ++ own ms t) :
    Linked turns ((Sum.elim x fun _ => y) ∘ wired w) (h ++ [e]) := by
  intro all eq
  rw [look_wired] at eq
  rcases List.eq_nil_or_concat all with rfl | ⟨ms,mv,rfl⟩
  · simp at eq
  · rw [List.concat_eq_append] at eq ⊢
    rw [List.map_append] at eq
    obtain ⟨front,last⟩ := List.append_inj' eq rfl
    have some_ : y = some mv := by simpa using last
    have len : ms.length = pre.length := by
      have := congrArg List.length front
      simp at this; omega
    rw [grow ms front (by simp [some_]),link ms front,earlier_concat split len mv]

theorem delivered_other {p q : Party} (other : q ≠ p) (i : Nat) (args : Option (List Rounds.Message))
    (y : Option Rounds.Message) : delivered p [.turn i q args y] = [] := by
  cases args <;> simp [delivered,other]

theorem earlier_nil (turns : List Turn) : earlier turns [] = [] := by
  apply List.filterMap_eq_nil_iff.mpr
  rintro ⟨u,j⟩ -
  cases u <;> simp [slot]

/-- Along the session, the log keeps `Good`. -/
theorem play_good (turns : List Turn) (check : List Rounds.Message → Bool) (a : Answers Ask) :
    ∀ (ts : List Turn) (i : Nat) {S : Type} (w : Fin (0+i) → S) (x : S → Option Rounds.Message) (h0 : Log)
      (pre : List Turn), turns = pre ++ ts → pre.length = 0+i → Good turns h0 → Linked turns (x ∘ w) h0 →
      Good turns ((play a (turnsWired [] 0 (fun _ h => nomatch h) check i w ts) x).run h0).2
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
    have reads : Turn.reads [] 0 i .reply = List.range (0+i) := by simp [Turn.reads,List.range_eq_range']
    refine play_good turns check a ts (i+1) (wired w) _ _ (pre ++ [t]) (by simp [split]) (by simp [at_]) ?_ ?_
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
    · refine link.next split at_ _ _ fun ms present _ => ?_
      cases t with
      | reply =>
        have args : ((Turn.reads [] 0 i .reply).map (look (x ∘ w))).mapM id = some ms := by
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
    (x : Fin 0 → Option Rounds.Message) : Good turns ((play a (graphOf turns check) x).run []).2 :=
  play_good turns check a turns 0 (fun j => j) x [] [] rfl rfl
    (fun h' _ _ _ pre => by simp at pre)
    (fun ms eq => by
      have : ms = [] := by simpa using eq.symm
      subst this
      simp [delivered,earlier_nil])

/-- **A prover that remembers everything is one that answers from its
    turn's arguments.** In Flock's session the run of any strategy is the
    run of `remembered turns σ`, which reads the arguments of its turn
    alone. -/
theorem graphOf_strategy (turns : List Turn) (check : List Rounds.Message → Bool) (σ : Strategy)
    (input : Nat → Provider Ask Id) (x : Fin 0 → Option Rounds.Message) :
    (σ.play "prover" input (graphOf turns check) x).run [] =
      ((Strategy.last (remembered turns σ)).play "prover" input (graphOf turns check) x).run [] := by
  rw [← Strategy.play_answers σ]
  refine play_eq_strategy (σ.answers "prover" input (graphOf turns check) x) (Strategy.last (remembered turns σ))
    (graphOf turns check) x fun h i xs y inside => ?_
  have before := graphOf_good turns check _ x h i xs y inside
  change (σ.answers "prover" input (graphOf turns check) x).reply (nextTurn h "prover") =
    Strategy.last (remembered turns σ) (delivered "prover" h ++ [xs])
  rw [Strategy.play_answers] at inside
  obtain ⟨t,eq⟩ := inside
  change h ++ [Delivery.turn i "prover" (some xs) y] ++ t = _ at eq
  have one : delivered "prover" [.turn i "prover" (some xs) y] = [xs] := by simp [delivered]
  have took : (delivered "prover" ((σ.play "prover" input (graphOf turns check) x).run []).2).take
      (nextTurn h "prover" + 1) = delivered "prover" h ++ [xs] := by
    rw [← eq,Strategy.delivered_append,Strategy.delivered_append,one,
      List.take_append_of_le_length (by simp [length_delivered])]
    exact List.take_of_length_le (by simp [length_delivered])
  rw [Strategy.answers_reply]
  simp only [took]
  have len : (earlier turns xs).length = nextTurn h "prover" := by rw [← before,length_delivered]
  simp [Strategy.last,remembered,before,len]

end Verity.Flock.Argument
