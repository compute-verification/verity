import security.Definitions.Finite
import verity.circuits.ProgramCode

/-! Communication between copies of one fixed bit program. -/
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

def frame (x : Word) : Word := number x.length ++ x

/-- Append in sender order. Position zero here is the next copy.
    Empty positions permit skipping a recipient and a later send can fill them. -/
def deliver : List Word → List Word → List Word
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x ++ y) :: deliver xs ys

/-- Compute counts NANDs and reached tests. Work also counts every
    emitted bit, including the frames that specify the wiring. -/
structure Result where
  output : Word
  inputs : Nat
  compute : Nat
  work : Nat
  deriving DecidableEq

/-- Count one copy followed by the execution of the remaining inboxes. -/
def Result.prepend (rest : Result) (x out : Word) (h : Snapshot BitOp) : Result :=
  ⟨out ++ rest.output, x.length + rest.inputs,
   h.2.operations + h.2.choices.length + rest.compute, h.2.work + rest.work⟩

/-- Each copy emits a framed contribution to the answer, then one framed
    payload per destination in order. It sees only its accumulated inbox.
    Ending with pending deliveries or choosing the schedule externally is impossible. -/
inductive Executes (F : Description) (c : Nat) : List Word → Result → Prop where
  | done : Executes F c [] ⟨[], 0, 0, 0⟩
  | step {x : Word} {pending : List Word} {h : Snapshot BitOp}
      {out : Word} {messages : List Word} {rest : Result}
      (ran : F.run x = some h) (small : h.2.work ≤ c)
      (sent : h.2.sent = (out :: messages).flatMap frame)
      (next : Executes F c (deliver pending messages) rest) :
      Executes F c (x :: pending) (rest.prepend x out h)

variable {W : Type}

/-- The source supplies one fixed string z and only the task input x on
    this draw. The first copy pays for both, including the length of z. -/
def Run (F : Description) (c : Nat) (z x : Word) (r : Result) : Prop :=
  Executes F c [frame z ++ x] r

/-- Fix z before sampling. A success needs the answer and the price
    condition on the same draw. Aborts stay in the denominator. -/
def Solves (F : Description) (c : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Prop) (t : Nat) (price : Result → Prop) : Prop :=
  ∃ z, t ≤ hits runs (fun w => ∃ r, Run F c z (x w) r ∧ price r ∧ Q w r.output)

/-- Total input complexity at t successes on the weighted experiment. -/
def IC_le (F : Description) (c : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Prop) (t K : Nat) : Prop :=
  Solves F c runs x Q t (fun r => r.inputs ≤ K)

/-- One z reproduces the chosen observations across E. T includes initial
    delivery. Further deliveries are already charged at their senders. -/
def Realizes (F : Description) (c : Nat) (x : W → Word) (E : W → Prop)
    (out : W → Word) (T : Nat) : Prop :=
  ∃ z, ∀ w, E w → ∃ r, Run F c z (x w) r ∧ r.output = out w ∧
    r.work + (frame z ++ x w).length ≤ T

end Verity.InputComplexity
