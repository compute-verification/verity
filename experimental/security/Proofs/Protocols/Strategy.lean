import security.Proofs.Protocols.Indexed
import security.Proofs.Causality

/-! A prover that answers from what it has been delivered, on Core's
    execution: the reply table it induces, the run of that table, and
    the table's dependence on the deliveries alone. -/
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X Y : Type}

/-- The arguments of party p's reached turns, in order. -/
def delivered (p : Party) (h : Log) : List (List Message) := h.filterMap fun
  | .turn _ q (some xs) _ => if q = p then some xs else none
  | _ => none

/-- The replies of party p's reached turns, in order. -/
def replies (p : Party) (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ q (some _) y => if q = p then some y else none
  | _ => none

theorem length_replies (p : Party) (h : Log) : (replies p h).length = nextTurn h p := by
  induction h with
  | nil => rfl
  | cons e t ih =>
    rcases e with ⟨i,q,_|xs,y⟩ | ⟨ps,b⟩
    · simpa [replies,nextTurn] using ih
    · by_cases c : q = p <;> simpa [replies,nextTurn,c] using ih
    · simpa [replies,nextTurn] using ih

theorem length_delivered (p : Party) (h : Log) : (delivered p h).length = nextTurn h p := by
  induction h with
  | nil => rfl
  | cons e t ih =>
    rcases e with ⟨i,q,_|xs,y⟩ | ⟨ps,b⟩
    · simpa [delivered,nextTurn] using ih
    · by_cases c : q = p <;> simpa [delivered,nextTurn,c] using ih
    · simpa [delivered,nextTurn] using ih

/-- A prover: its reply to everything delivered to its reached turns so
    far, this turn's arguments last. Its turn's index is one less than
    the length. -/
abbrev Strategy := List (List Message) → Option Message

/-- A prover that answers from its turn's index and that turn's arguments. -/
def Strategy.turns (f : Nat → List Message → Option Message) : Strategy :=
  fun d => d.getLast?.bind (f (d.length - 1))

/-- The table that holds, at k, the reply of p's k-th reached turn in h. -/
def Answers.ofLog (p : Party) (input : Nat → Provider I Id) (h : Log) : Answers I :=
  ⟨p,input,fun k => (replies p h)[k]?.join⟩

namespace Strategy
variable (σ : Strategy) (p : Party) (input : Nat → Provider I Id)

/-- One action against the strategy. Every other party follows the graph. -/
def record {n : Nat} (op : Action I n) (args : Option (List Message)) : StateM Log (Option Message) := fun h =>
  let i := nextTurn h op.party
  let y := args.bind fun xs => if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input i) xs
  (y,h ++ [.turn i op.party args y])

/-- The run of a graph against the strategy. -/
def play (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :=
  interactFlow g (fun op => op) (σ.record p input) select x

/-- The reply table of the strategy's run. -/
def answers (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) : Answers I :=
  .ofLog p input ((σ.play p input g x).run []).2

/-- Each reply of p in the log is the strategy's, on what the log
    delivered to p up to that turn. -/
def Obeyed (h : Log) : Prop :=
  ∀ (k : Nat) (y : Option Message), (replies p h)[k]? = some y → y = σ ((delivered p h).take (k+1))

variable {σ p input}

theorem replies_append (p : Party) (h t : Log) : replies p (h ++ t) = replies p h ++ replies p t :=
  List.filterMap_append ..

theorem delivered_append (p : Party) (h t : Log) : delivered p (h ++ t) = delivered p h ++ delivered p t :=
  List.filterMap_append ..

private theorem single (p : Party) (e : Delivery) :
    (replies p [e] = [] ∧ delivered p [e] = []) ∨
      ∃ i xs y, e = .turn i p (some xs) y ∧ replies p [e] = [y] ∧ delivered p [e] = [xs] := by
  rcases e with ⟨i,q,_|xs,y⟩ | ⟨ps,b⟩
  · exact .inl ⟨rfl,rfl⟩
  · by_cases c : q = p
    · subst c
      exact .inr ⟨i,xs,y,rfl,by simp [replies],by simp [delivered]⟩
    · exact .inl ⟨by simp [replies,c],by simp [delivered,c]⟩
  · exact .inl ⟨rfl,rfl⟩

private theorem Obeyed.push {h : Log} (ok : σ.Obeyed p h) (e : Delivery)
    (new : ∀ i xs y, e = .turn i p (some xs) y → y = σ (delivered p h ++ [xs])) : σ.Obeyed p (h ++ [e]) := by
  intro k y at_
  have keep : ∀ tail, (replies p h)[k]? = some y → y = σ ((delivered p h ++ tail).take (k+1)) := fun tail at_ => by
    have lt : k < (delivered p h).length := by
      rw [length_delivered,← length_replies]; exact (List.getElem?_eq_some_iff.mp at_).1
    rw [List.take_append_of_le_length lt]
    exact ok k y at_
  rw [replies_append] at at_
  rw [delivered_append]
  rcases single p e with ⟨r,d⟩ | ⟨i,xs,z,rfl,r,d⟩
  · rw [r,List.append_nil] at at_
    exact keep _ at_
  · rw [r] at at_
    rw [d]
    by_cases lt : k < (replies p h).length
    · rw [List.getElem?_append_left lt] at at_
      exact keep _ at_
    · have eq : k = (replies p h).length := by
        have := (List.getElem?_eq_some_iff.mp at_).1
        simp at this; omega
      subst eq
      simp only [List.getElem?_append_right (Nat.le_refl _),Nat.sub_self,List.getElem?_cons_zero,
        Option.some.injEq] at at_
      subst at_
      have full : (replies p h).length + 1 = (delivered p h ++ [xs]).length := by
        simp [length_replies,length_delivered]
      rw [full,List.take_length]
      exact new i xs z rfl

/-- The second computation repeats the first wherever the first stays
    inside the log `L`, and the first only appends and keeps `Obeyed`. -/
private structure Same (σ : Strategy) (p : Party) (L : Log) (w w' : StateM Log X) : Prop where
  grows : ∀ h, h <+: (w.run h).2
  obeys : ∀ h, σ.Obeyed p h → σ.Obeyed p (w.run h).2
  same : ∀ h, (w.run h).2 <+: L → w'.run h = w.run h

variable {L : Log}

private theorem Same.pure (x : X) : Same σ p L (pure x) (pure x) :=
  ⟨fun _ => List.prefix_refl _,fun _ ok => ok,fun _ _ => rfl⟩

private theorem Same.bind {w w' : StateM Log X} {f f' : X → StateM Log Y} (a : Same σ p L w w')
    (b : ∀ x, Same σ p L (f x) (f' x)) : Same σ p L (w >>= f) (w' >>= f') where
  grows h := (a.grows h).trans ((b _).grows _)
  obeys h ok := (b _).obeys _ (a.obeys h ok)
  same h inside := by
    have first : w'.run h = w.run h := a.same h (((b _).grows _).trans inside)
    change (f' (w'.run h).1).run (w'.run h).2 = (f (w.run h).1).run (w.run h).2
    rw [first]
    exact (b _).same _ inside

private theorem same_record {n : Nat} (op : Action I n) (args : Option (List Message)) :
    Same σ p L (σ.record p input op args) (Execution.record (Answers.ofLog p input L) op args) where
  grows h := List.prefix_append _ _
  obeys h ok := ok.push _ fun i xs y eq => by
    simp only [Delivery.turn.injEq] at eq
    obtain ⟨-,party,rfl,rfl⟩ := eq
    simp [party]
  same h inside := by
    obtain ⟨t,eq⟩ := inside
    have key : answer (Answers.ofLog p input L) (nextTurn h op.party) op args = args.bind fun xs =>
        if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input (nextTurn h op.party)) xs := by
      rcases args with _ | xs
      · rfl
      · by_cases c : op.party = p
        · have ran : (σ.record p input op (some xs)).run h =
              (σ (delivered p h ++ [xs]),h ++ [.turn (nextTurn h p) p (some xs) (σ (delivered p h ++ [xs]))]) := by
            simp [record,c,StateT.run]
          rw [ran] at eq
          have one : replies p [.turn (nextTurn h p) p (some xs) (σ (delivered p h ++ [xs]))] =
              [σ (delivered p h ++ [xs])] := by simp [replies]
          have at_ : (replies p L)[nextTurn h p]? = some (σ (delivered p h ++ [xs])) := by
            rw [← eq,replies_append,replies_append,one,← length_replies,List.append_assoc,
              List.getElem?_append_right (Nat.le_refl _)]
            simp
          simp [answer,Answers.ofLog,c,at_]
        · simp [answer,Answers.ofLog,c]
    change (answer _ _ op args,h ++ [.turn _ op.party args (answer _ _ op args)]) = _
    rw [key]
    rfl

private theorem same_select (ps : List Party) (b : Option Bool) : Same σ p L (select ps b) (select ps b) where
  grows h := List.prefix_append _ _
  obeys h ok := ok.push _ fun _ _ _ eq => by cases eq
  same _ _ := rfl

private theorem same_iterate {S : Type} {n : Nat}
    {f f' : Fin n → (S ⊕ X → Option Message) → StateM Log (S ⊕ Y → Option Message)}
    (ok : ∀ i x, Same σ p L (f i x) (f' i x)) (x : Dataflow.Batch S n X → Option Message) :
    Same σ p L (Dataflow.iterateM f x) (Dataflow.iterateM f' x) := by
  induction n with
  | zero => exact Same.pure _
  | succ n ih =>
    simp only [Dataflow.iterateM]
    exact (ok 0 _).bind fun _ => (ih (fun i => ok i.succ) _).bind fun _ => Same.pure _

private theorem same_play (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    Same σ p L (σ.play p input g x) (Execution.play (Answers.ofLog p input L) g x) := by
  unfold play Execution.play interactFlow
  induction g with
  | ret => exact Same.pure _
  | letOp instr args rest ih =>
    cases instr with
    | action op =>
      simp only [Verity.Dataflow.foldActions_action]
      exact (same_record _ _).bind fun _ => ih _
    | compute f =>
      simp only [Verity.Dataflow.foldActions_compute,localResults]
      split <;> exact (Same.pure _).bind fun _ => ih _
  | cond b t e rest it ie ih =>
    simp only [Verity.Dataflow.foldActions_cond,branch]
    refine Same.bind ((same_select _ _).bind fun _ => ?_) fun _ => ih _
    cases selectorBit (x b) with
    | none => exact Same.pure _
    | some v => cases v <;> first | exact it x | exact ie x
  | loop body args rest it ih =>
    simp only [Verity.Dataflow.foldActions_loop]
    exact (same_iterate it _).bind fun _ => ih _

variable (σ p input)

/-- **Core's run of the induced table is the strategy's run**: the same
    result and the same log, for every graph. -/
theorem play_answers (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    (Execution.play (σ.answers p input g x) g x).run [] = (σ.play p input g x).run [] :=
  (same_play g x).same [] (List.prefix_refl _)

/-- **The reply at the prover's k-th reached turn is the strategy's**, on
    what was delivered to its reached turns up to that one, in Core's
    run of the induced table. -/
theorem reply_at (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) {k : Nat} {y : Option Message}
    (at_ : (replies p ((Execution.play (σ.answers p input g x) g x).run []).2)[k]? = some y) :
    y = σ ((delivered p ((Execution.play (σ.answers p input g x) g x).run []).2).take (k+1)) := by
  rw [play_answers] at at_ ⊢
  exact (same_play (L := []) g x).obeys [] (fun _ _ no => by simp [replies] at no) k y at_

/-- Entry k of the induced table: the strategy on the first k+1
    deliveries to the prover when its k-th turn is reached, absent
    otherwise. -/
theorem answers_reply (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) (k : Nat) :
    (σ.answers p input g x).reply k =
      let d := (delivered p ((σ.play p input g x).run []).2).take (k+1)
      if d.length = k+1 then σ d else none := by
  have obeyed := (same_play (σ := σ) (p := p) (input := input) (L := []) g x).obeys [] (fun _ _ no => by simp [replies] at no)
  have len := (length_replies p ((σ.play p input g x).run []).2).trans
    (length_delivered p ((σ.play p input g x).run []).2).symm
  change ((replies p ((σ.play p input g x).run []).2)[k]?).join = _
  by_cases lt : k < (replies p ((σ.play p input g x).run []).2).length
  · rw [List.getElem?_eq_getElem lt,Option.join_some,obeyed k _ (List.getElem?_eq_getElem lt)]
    simp [List.length_take,Nat.min_eq_left (Nat.succ_le_of_lt (len ▸ lt))]
  · rw [List.getElem?_eq_none (Nat.le_of_not_lt lt)]
    have short : ((delivered p ((σ.play p input g x).run []).2).take (k+1)).length ≠ k+1 := by
      rw [List.length_take]; omega
    rw [Option.join_none]
    simp only [short,↓reduceIte]

/-- A prover that answers from its turn's index and arguments: its k-th
    reached turn holds its answer to the arguments delivered there. -/
theorem turns_reply (f : Nat → List Message → Option Message) (g : Dataflow (Instruction (Action I) WireFn) X Y)
    (x : X → Option Message) (k : Nat) :
    ((turns f).answers p input g x).reply k =
      (delivered p (((turns f).play p input g x).run []).2)[k]?.bind (f k) := by
  rw [answers_reply]
  by_cases lt : k < (delivered p (((turns f).play p input g x).run []).2).length
  · have full : ((delivered p (((turns f).play p input g x).run []).2).take (k+1)).length = k+1 := by
      rw [List.length_take]; omega
    simp only [full,ite_true,turns,Nat.add_sub_cancel]
    rw [List.getLast?_eq_getElem?,full,Nat.add_sub_cancel,List.getElem?_take_of_lt (Nat.lt_succ_self k)]
  · have short : ((delivered p (((turns f).play p input g x).run []).2).take (k+1)).length ≠ k+1 := by
      rw [List.length_take]; omega
    rw [List.getElem?_eq_none (Nat.le_of_not_lt lt)]
    simp only [short,↓reduceIte]
    rfl

/-- **The table is fixed by the deliveries.** Over any family of runs of
    one strategy (the other parties' inputs and the graph's inputs vary),
    entry k of the induced table is fixed by what was delivered to the
    prover at its reached turns up to the k-th. -/
theorem fixed {Ω : Type} (inputs : Ω → Nat → Provider I Id) (g : Dataflow (Instruction (Action I) WireFn) X Y)
    (x : Ω → X → Option Message) (k : Nat) :
    (fun ω => (delivered p ((σ.play p (inputs ω) g (x ω)).run []).2).take (k+1)) ⟶[∞,0]
      (fun ω => (σ.answers p (inputs ω) g (x ω)).reply k) := by
  intro u v same
  simp only [answers_reply]
  rw [show (delivered p ((σ.play p (inputs u) g (x u)).run []).2).take (k+1) = _ from same]

end Strategy

/-- The second computation repeats the first wherever the first stays
    inside the log `L`, and the first only appends. -/
private structure Along (L : Log) (w w' : StateM Log X) : Prop where
  grows : ∀ h, h <+: (w.run h).2
  same : ∀ h, (w.run h).2 <+: L → w'.run h = w.run h

private theorem Along.pure {L : Log} (x : X) : Along L (pure x) (pure x) :=
  ⟨fun _ => List.prefix_refl _,fun _ _ => rfl⟩

private theorem Along.bind {L : Log} {w w' : StateM Log X} {f f' : X → StateM Log Y} (a : Along L w w')
    (b : ∀ x, Along L (f x) (f' x)) : Along L (w >>= f) (w' >>= f') where
  grows h := (a.grows h).trans ((b _).grows _)
  same h inside := by
    have first : w'.run h = w.run h := a.same h (((b _).grows _).trans inside)
    change (f' (w'.run h).1).run (w'.run h).2 = (f (w.run h).1).run (w.run h).2
    rw [first]
    exact (b _).same _ inside

private theorem along_iterate {L : Log} {S : Type} {n : Nat}
    {f f' : Fin n → (S ⊕ X → Option Message) → StateM Log (S ⊕ Y → Option Message)}
    (ok : ∀ i x, Along L (f i x) (f' i x)) (x : Dataflow.Batch S n X → Option Message) :
    Along L (Dataflow.iterateM f x) (Dataflow.iterateM f' x) := by
  induction n with
  | zero => exact Along.pure _
  | succ n ih =>
    simp only [Dataflow.iterateM]
    exact (ok 0 _).bind fun _ => (ih (fun i => ok i.succ) _).bind fun _ => Along.pure _

/-- **A table that holds a strategy's replies along its own run is that
    strategy's run.** Wherever Core's run of the table `a` reaches a turn
    of the prover, the entry it reads is `σ` on what the log has delivered
    to the prover up to that turn. -/
theorem play_eq_strategy (a : Answers I) (σ : Strategy) (g : Dataflow (Instruction (Action I) WireFn) X Y)
    (x : X → Option Message)
    (table : ∀ (h : Log) (i : Nat) (xs : List Message) (y : Option Message),
      h ++ [.turn i a.prover (some xs) y] <+: ((play a g x).run []).2 →
        a.reply (nextTurn h a.prover) = σ (delivered a.prover h ++ [xs])) :
    (play a g x).run [] = (σ.play a.prover a.input g x).run [] := by
  have step : ∀ {n : Nat} (op : Action I n) (args : Option (List Message)),
      Along ((play a g x).run []).2 (record a op args) (σ.record a.prover a.input op args) := fun op args =>
    { grows := fun h => List.prefix_append _ _
      same := fun h inside => by
        have key : (args.bind fun xs => if op.party == a.prover then σ (delivered a.prover h ++ [xs])
            else op.respond (a.input (nextTurn h op.party)) xs) = answer a (nextTurn h op.party) op args := by
          rcases args with _ | xs
          · rfl
          · by_cases c : op.party = a.prover
            · have := table h (nextTurn h op.party) xs (answer a (nextTurn h op.party) op (some xs)) (by
                rw [← c]; exact inside)
              simp [answer,c,this]
            · simp [answer,c]
        change (_,h ++ [.turn _ op.party args _]) = (answer _ _ op args,h ++ [.turn _ op.party args (answer _ _ op args)])
        rw [key] }
  have all : ∀ {X Y : Type} (k : Dataflow (Instruction (Action I) WireFn) X Y) (z : X → Option Message),
      Along ((play a g x).run []).2 (play a k z) (σ.play a.prover a.input k z) := by
    intro X Y k z
    unfold play Strategy.play interactFlow
    induction k with
    | ret => exact Along.pure _
    | letOp instr args rest ih =>
      cases instr with
      | action op =>
        simp only [Verity.Dataflow.foldActions_action]
        exact (step _ _).bind fun _ => ih _
      | compute f =>
        simp only [Verity.Dataflow.foldActions_compute,localResults]
        split <;> exact (Along.pure _).bind fun _ => ih _
    | cond b t e rest it ie ih =>
      simp only [Verity.Dataflow.foldActions_cond,branch]
      refine Along.bind (Along.bind ⟨fun h => List.prefix_append _ _,fun _ _ => rfl⟩ fun _ => ?_) fun _ => ih _
      cases selectorBit (z b) with
      | none => exact Along.pure _
      | some v => cases v <;> first | exact it z | exact ie z
    | loop body args rest it ih =>
      simp only [Verity.Dataflow.foldActions_loop]
      exact (along_iterate it _).bind fun _ => ih _
  exact ((all g x).same [] (List.prefix_refl _)).symm

/-- **A family of tables fixed by the deliveries is one strategy.** Over a
    family of runs with one prover, if entry k of each table is fixed by
    what its run delivered to the prover at its reached turns up to the
    k-th, then one strategy has every run of the family as its run. -/
theorem exists_strategy {Ω : Type} (a : Ω → Answers I) (p : Party) (prover : ∀ ω, (a ω).prover = p)
    (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : Ω → X → Option Message)
    (causal : ∀ k, (fun ω => (delivered p ((play (a ω) g (x ω)).run []).2).take (k+1)) ⟶[∞,0]
      (fun ω => (a ω).reply k)) :
    ∃ σ : Strategy, ∀ ω, (play (a ω) g (x ω)).run [] = (σ.play p (a ω).input g (x ω)).run [] := by
  have factor := fun k => (causal k).factor
  refine ⟨fun d => (factor (d.length - 1)).choose d,fun ω => ?_⟩
  have table : ∀ (h : Log) (i : Nat) (xs : List Message) (y : Option Message),
      h ++ [.turn i (a ω).prover (some xs) y] <+: ((play (a ω) g (x ω)).run []).2 →
        (a ω).reply (nextTurn h (a ω).prover) =
          (factor ((delivered (a ω).prover h ++ [xs]).length - 1)).choose (delivered (a ω).prover h ++ [xs]) := by
    intro h i xs y inside
    rw [prover ω] at inside ⊢
    obtain ⟨t,eq⟩ := inside
    have len : (delivered p h ++ [xs]).length - 1 = nextTurn h p := by simp [length_delivered]
    have one : delivered p [.turn i p (some xs) y] = [xs] := by simp [delivered]
    have took : (delivered p ((play (a ω) g (x ω)).run []).2).take (nextTurn h p + 1) = delivered p h ++ [xs] := by
      rw [← eq,Strategy.delivered_append,Strategy.delivered_append,one,List.take_append_of_le_length (by simp [length_delivered])]
      exact List.take_of_length_le (by simp [length_delivered])
    rw [len,← took]
    exact (factor (nextTurn h p)).choose_spec ω
  have run := play_eq_strategy (a ω) (fun d => (factor (d.length - 1)).choose d) g (x ω) table
  rwa [prover ω] at run

/-- `Played` holds a turn's reply to the table at the index the log
    carries, and that index to nothing: it admits a log no run produces.
    `Indexed` is the missing condition. -/
theorem played_not_indexed (I : Inputs) : ∃ (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) Empty Unit)
    (h : Log) (y : Unit → Option Message), Played a g nofun h y ∧ ¬ Indexed h := by
  refine ⟨⟨"p",fun _ {_ _} _ => (pure none : Id _),fun k => if k = 7 then some [true] else some []⟩,
    .letOp (.action ⟨"p",.none,fun _ _ => some []⟩) (fun i => i.elim0) (.ret fun _ => .inr ()),
    [.turn 7 "p" (some []) (some [true])],fun _ => some [true],?_,?_⟩
  · rw [Played.step]
    refine ⟨7,[],?_,?_⟩
    · simp [answer]
    · rw [Played.ret]
      refine ⟨funext fun _ => ?_,rfl⟩
      simp [answer]
  · intro ok
    have := ok 0 7 "p" (some []) (some [true]) rfl
    simp [nextTurn] at this

end Rounds.Execution
