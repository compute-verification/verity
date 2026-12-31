module

public import verity.protocols.Message
public import verity.circuits.Combinators
public import verity.circuits.Serialization

/-! A unary length ends at the first zero. A scan marks the leading ones
and reports whether the delimiter is missing. The same circuit handles
a whole reply and a list followed by other fields. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds
open Shape (axis batch)
open scoped Program

local notation "Bit" => (axis 1)

def step : Program BoolGate ((Bit).sum Bit) ((Bit).sum Bit) :=
  program (live, b) do
    let keep ← Program.binary BoolGate.and (live, b)
    return (keep, keep)

def header (n : Nat) : Program BoolGate (batch n Bit Bit) (batch n Bit Bit) :=
  Program.scan n step

/-- The first output signals an unterminated header. The others form
the unary count, padded with zeros through the end of the input. -/
def scanFrom (live : Fin 1 → Bool) (m : Message) : Bool × Message :=
  let out := (header m.length).run @BoolGate.eval id
    (Sum.elim live fun (i,_) => m.get i)
  (out (.inl 0), List.ofFn fun i => out (.inr (i,0)))

def marks (live : Bool) := scanFrom (fun _ => live)

theorem marks_cons (live b : Bool) (m : Message) :
    marks live (b :: m) =
      let tail := marks (live && b) m
      (tail.1, (live && b) :: tail.2) := by
  have body : step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b) =
      fun _ => live && b := by
    funext i
    cases i <;> simp only [step, Program.run_let, Program.run_ret, Program.inputs_pair,
      Program.inputs_left, Program.inputs_right, Program.inputs_id] <;>
      simp [Program.binary, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, BoolGate.eval]
  let first := step.run @BoolGate.eval id (Sum.elim (fun _ => live) fun _ => b)
  let tail := scanFrom (first ∘ Sum.inl) m
  unfold marks scanFrom
  simp only [List.length_cons, List.ofFn_succ]
  change (tail.1, first (.inr 0) :: tail.2) = _
  unfold tail first
  rw [body]
  rfl

private theorem closed (m : Message) :
    (marks false m).1 = false ∧ (marks false m).2.count true = 0 := by
  induction m with
  | nil => decide
  | cons b m ih => simp [marks_cons, ih]

def read (m : Message) : Option (Nat × Message) :=
  let (missing, mask) := marks true m
  if missing then none else
    let n := mask.count true
    some (n, m.drop (n + 1))

theorem read_nil : read [] = none := by rfl

theorem read_stop (m : Message) : read (false :: m) = some (0, m) := by
  simp [read, marks_cons, (closed m).1, (closed m).2]

theorem read_more (m : Message) :
    read (true :: m) = (read m).map fun (n, rest) => (n + 1, rest) := by
  simp only [read, marks_cons, Bool.true_and, List.count_cons_self, List.drop_succ_cons]
  split <;> rfl

end Constructions.FlockTyped.Frame
