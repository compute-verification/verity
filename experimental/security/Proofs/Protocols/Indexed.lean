import security.Proofs.Protocols.Execution

/-! Every turn a played log records carries its party's next index: the
    number of that party's reached turns before it. A prover's k-th reached
    turn therefore holds entry k of its reply table. -/
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X Y : Type}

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

private theorem keeps_iterate {S : Type} {n : Nat}
    {f : Fin n → (S ⊕ X → Option Message) → StateM Log (S ⊕ Y → Option Message)}
    (ok : ∀ i x, Keeps (f i x)) (x : Dataflow.Batch S n X → Option Message) : Keeps (Dataflow.iterateM f x) := by
  induction n with
  | zero => exact Keeps.pure _
  | succ n ih =>
    simp only [Dataflow.iterateM]
    exact (ok 0 _).bind fun _ => (ih (fun i => ok i.succ) _).bind fun _ => Keeps.pure _

private theorem keeps_play (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    Keeps (play a g x) := by
  unfold play interactFlow
  induction g with
  | ret => exact Keeps.pure _
  | letOp instr args rest ih =>
    cases instr with
    | action op =>
      simp only [Verity.Dataflow.foldActions_action]
      exact (keeps_record a _ _).bind fun _ => ih _
    | compute f =>
      simp only [Verity.Dataflow.foldActions_compute,localResults]
      split <;> exact (Keeps.pure _).bind fun _ => ih _
  | cond b t e rest it ie ih =>
    simp only [Verity.Dataflow.foldActions_cond,branch]
    refine Keeps.bind ((keeps_select _ _).bind fun _ => ?_) fun _ => ih _
    cases selectorBit (x b) with
    | none => exact Keeps.pure _
    | some v => cases v <;> first | exact it x | exact ie x
  | loop body args rest it ih =>
    simp only [Verity.Dataflow.foldActions_loop]
    exact (keeps_iterate it _).bind fun _ => ih _

/-- **Every recorded turn carries its party's next index**, for any graph
    and any answers. -/
theorem play_indexed (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message) :
    Indexed ((play a g x).run []).2 :=
  keeps_play a g x [] fun k _ _ _ _ at_ => by simp at at_

/-- A reached turn of the prover in a played log holds the entry of the
    reply table at the number of its reached turns before it. -/
theorem play_reply (a : Answers I) (g : Dataflow (Instruction (Action I) WireFn) X Y) (x : X → Option Message)
    {k i : Nat} {xs : List Message} {y : Option Message}
    (at_ : ((play a g x).run []).2[k]? = some (.turn i a.prover (some xs) y)) :
    i = nextTurn (((play a g x).run []).2.take k) a.prover :=
  play_indexed a g x k i _ _ _ at_

end Rounds.Execution
