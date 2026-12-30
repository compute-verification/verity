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

private theorem keeps_record (a : Answers I) {n : Nat} (op : Local I n) (args : Option (List Message)) :
    Keeps (record a op args) := fun h ok =>
  ok.push _ fun _ _ _ _ eq => by cases eq; rfl

private theorem keeps_select (ps : List Party) (b : Option Bool) : Keeps (select ps b) := fun h ok =>
  ok.push _ fun _ _ _ _ eq => by cases eq

/-- **Every recorded turn carries its party's next index**, for any graph
    and any answers. -/
theorem play_indexed (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message) :
    Indexed ((play a g x).run []).2 :=
  interactFlow_related (R := fun w _ => Keeps w) (m' := Id) (reply' := fun _ _ => none) (deliver' := fun _ _ => ())
    Keeps.pure Keeps.bind (keeps_record a) keeps_select g x [] fun k _ _ _ _ at_ => by simp at at_

/-- A reached turn of the prover in a played log holds the entry of the
    reply table at the number of its reached turns before it. -/
theorem play_reply (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message)
    {k i : Nat} {xs : List Message} {y : Option Message}
    (at_ : ((play a g x).run []).2[k]? = some (.turn i a.prover (some xs) y)) :
    i = nextTurn (((play a g x).run []).2.take k) a.prover :=
  play_indexed a g x k i _ _ _ at_

end Rounds.Execution
