module

public import security.Proofs.Protocols.Execution

/-! Every turn a played log records carries its party's next index: the
    number of that party's reached turns before it. A prover's k-th reached
    turn therefore holds entry k of its reply table. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X Y : Type}

/-- **One induction over a graph's run.** A relation between two computations that holds between equal results and is
    kept by sequencing holds between two runs of one graph, once it holds between their turns and between their choices. -/
theorem interactFlow_related {m m' : Type → Type} [Monad m] [Monad m'] {R : ∀ {X : Type}, m X → m' X → Prop}
    (pure : ∀ {X : Type} (x : X), R (pure x) (pure x))
    (bind : ∀ {X Y : Type} {w : m X} {w' : m' X} {f : X → m Y} {f' : X → m' Y},
      R w w' → (∀ x, R (f x) (f' x)) → R (w >>= f) (w' >>= f'))
    {reply : ∀ {n : Nat}, Action I n → Option (List Message) → m (Option Message)}
    {reply' : ∀ {n : Nat}, Action I n → Option (List Message) → m' (Option Message)}
    {deliver : List Party → Option Bool → m Unit} {deliver' : List Party → Option Bool → m' Unit}
    (turn : ∀ {n : Nat} (op : Action I n) (args : Option (List Message)), R (reply op args) (reply' op args))
    (choice : ∀ (ps : List Party) (b : Option Bool), R (deliver ps b) (deliver' ps b))
    (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    R (interactFlow g (fun op => op) reply deliver x) (interactFlow g (fun op => op) reply' deliver' x) := by
  have iterate : ∀ {S X Y : Type} {n : Nat} {f : Fin n → (S ⊕ X → Option Message) → m (S ⊕ Y → Option Message)}
      {f' : Fin n → (S ⊕ X → Option Message) → m' (S ⊕ Y → Option Message)}, (∀ i x, R (f i x) (f' i x)) →
      ∀ x : Dataflow.Batch S n X → Option Message, R (Dataflow.iterateM f x) (Dataflow.iterateM f' x) := by
    intro S X Y n f f' ok x
    induction n with
    | zero => exact pure _
    | succ n ih =>
      simp only [Dataflow.iterateM]
      exact bind (ok 0 _) fun _ => bind (ih (fun i => ok i.succ) _) fun _ => pure _
  unfold interactFlow
  induction g with
  | ret => exact pure _
  | letOp instr args rest ih =>
    cases instr with
    | action op =>
      simp only [Dataflow.foldActions, Dataflow.foldM, Dataflow.dispatch]
      exact bind (bind (turn _ _) fun _ => pure _) fun _ => ih _
    | compute f =>
      simp only [Dataflow.foldActions, Dataflow.foldM, Dataflow.dispatch, localResults]
      split <;> exact bind (pure _) fun _ => ih _
  | cond b t e rest it ie ih =>
    simp only [Dataflow.foldActions_cond,branch]
    refine bind (bind (choice _ _) fun _ => ?_) fun _ => ih _
    cases selectorBit (x b) with
    | none => exact pure _
    | some v => cases v <;> first | exact it x | exact ie x
  | loop body args rest it ih =>
    simp only [Dataflow.foldActions_loop]
    exact bind (iterate it _) fun _ => ih _

def Indexed (h : Log) : Prop :=
  ∀ (k i : Nat) (p : Party) (args : Option (List Message)) (y : Option Message),
    h[k]? = some (.turn i p args y) → i = nextTurn (h.take k) p

private theorem Indexed.push {h : Log} (ok : Indexed h) (e : Delivery)
    (new : ∀ i p args y, e = .turn i p args y → i = nextTurn h p) : Indexed (h ++ [e]) := by
  intro k i p args y at_
  by_cases lt : k < h.length
  · rw [List.getElem?_append_left lt] at at_
    rw [List.take_append_of_le_length (Nat.le_of_lt lt)]
    exact ok k i p args y at_
  · have eq : k = h.length := by
      have : k < (h ++ [e]).length := (List.getElem?_eq_some_iff.mp at_).1
      simp at this; omega
    subst eq
    simp at at_
    simpa using new i p args y at_

/-- A step that keeps every index it found and indexes what it adds. -/
private def Keeps (w : StateM Log X) : Prop := ∀ h, Indexed h → Indexed (w.run h).2

private theorem Keeps.pure (x : X) : Keeps (pure x : StateM Log X) := fun _ ok => ok

private theorem Keeps.bind {w : StateM Log X} {f : X → StateM Log Y} (a : Keeps w) (b : ∀ x, Keeps (f x)) :
    Keeps (w >>= f) := fun h ok => b _ _ (a h ok)

private theorem keeps_record (a : Answers I) {n : Nat} (op : Action I n) (args : Option (List Message)) :
    Keeps (record a op args) := fun h ok =>
  ok.push _ fun _ _ _ _ eq => by cases eq; rfl

private theorem keeps_select (ps : List Party) (b : Option Bool) : Keeps (select ps b) := fun h ok =>
  ok.push _ fun _ _ _ _ eq => by cases eq

/-- **Every recorded turn carries its party's next index**, for any graph
    and any answers. -/
theorem play_indexed (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    Indexed ((play a g x).run []).2 :=
  interactFlow_related (R := fun w _ => Keeps w) (m' := Id) (reply' := fun _ _ => none) (deliver' := fun _ _ => ())
    Keeps.pure Keeps.bind (keeps_record a) keeps_select g x [] fun k _ _ _ _ at_ => by simp at at_

/-- A reached turn of the prover in a played log holds the entry of the
    reply table at the number of its reached turns before it. -/
theorem play_reply (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message)
    {k i : Nat} {xs : List Message} {y : Option Message}
    (at_ : ((play a g x).run []).2[k]? = some (.turn i a.prover (some xs) y)) :
    i = nextTurn (((play a g x).run []).2.take k) a.prover :=
  play_indexed a g x k i _ _ _ at_

end Rounds.Execution
