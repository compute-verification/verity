import security.Definitions.Finite
import verity.circuits.ProgramCode

/-! The complexity profile of a task for a fixed program F. -/
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

def bits (xs : List Word) := (xs.map List.length).sum

def frame (x : Word) : Word := number x.length ++ x

/-- Append in sender order. Position zero here is the next copy.
    Empty positions permit skipping a recipient and a later send can fill them. -/
def deliver : List Word → List Word → List Word
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x ++ y) :: deliver xs ys

/-- Work c and input bits k. Local bounds apply to each copy separately. -/
structure Cost where
  cLoc : Nat
  kLoc : Nat
  cTot : Nat
  kTot : Nat
  deriving DecidableEq

def Cost.fits (a b : Cost) : Prop :=
  a.cLoc ≤ b.cLoc ∧ a.kLoc ≤ b.kLoc ∧ a.cTot ≤ b.cTot ∧ a.kTot ≤ b.kTot

instance (a b : Cost) : Decidable (a.fits b) := by unfold Cost.fits; infer_instance

/-- With local work c and total input K, no other cap is needed.
    Every active copy in a successful run reads at least one bit. -/
def Cost.limits (c K : Nat) : Cost := ⟨c,K,c*K,K⟩

def Cost.prepend (a : Cost) (c k : Nat) : Cost :=
  ⟨max c a.cLoc, max k a.kLoc, c + a.cTot, k + a.kTot⟩

/-- compute counts only NANDs and tests. It is the part of cTot left
    after removing emissions, useful for the conservation proof. -/
structure Result where
  output : Word
  cost : Cost
  compute : Nat
  deriving DecidableEq

def Result.empty : Result := ⟨[], ⟨0,0,0,0⟩, 0⟩

def Result.prepend (rest : Result) (x out : Word) (h : Snapshot BitOp) : Result :=
  ⟨out ++ rest.output, rest.cost.prepend h.2.work x.length,
   h.2.operations + h.2.choices.length + rest.compute⟩

/-- Each copy emits a framed contribution to the answer, then one framed
    payload per destination in order. It sees only its accumulated inbox.
    Ending with pending deliveries or choosing the schedule externally is impossible. -/
inductive Executes (F : Description) : List Word → Result → Prop where
  | done : Executes F [] .empty
  | step {x : Word} {pending : List Word} {h : Snapshot BitOp}
      {out : Word} {messages : List Word} {rest : Result}
      (ran : F.run x = some h)
      (sent : h.2.sent = (out :: messages).flatMap frame)
      (next : Executes F (deliver pending messages) rest) :
      Executes F (x :: pending) (rest.prepend x out h)

/-- The task specifies its input ports. Each gets a fixed advice string
    (possibly empty), then the external bits for that port. Later copies
    can also start from messages alone. -/
def initial (z x : List Word) := deliver (z.map frame) x

def Run (F : Description) (z x : List Word) (r : Result) : Prop :=
  z.length = x.length ∧ Executes F (initial z x) r

variable {W : Type}

/-- Fix all advice before sampling. Price and success hold together
    on each counted draw. Aborts stay in the denominator. -/
def Solves (F : Description) (runs : List W) (x : W → List Word)
    (Q : W → Word → Prop) (t : Nat) (price : Result → Prop) : Prop :=
  ∃ z, t ≤ hits runs (fun w => ∃ r, Run F z (x w) r ∧ price r ∧ Q w r.output)

/-- The upward closed set of attainable budgets. -/
def profile (F : Description) (runs : List W) (x : W → List Word)
    (Q : W → Word → Prop) (t : Nat) (b : Cost) : Prop :=
  Solves F runs x Q t (fun r => r.cost.fits b)

/-- Project onto local work and total input. -/
def IC_le (F : Description) (c : Nat) (runs : List W) (x : W → List Word)
    (Q : W → Word → Prop) (t K : Nat) : Prop :=
  Solves F runs x Q t (fun r => r.cost.cLoc ≤ c ∧ r.cost.kTot ≤ K)

/-- One choice of advice reproduces the selected results across E.
    T includes initial delivery. Later deliveries are paid at their senders. -/
def Realizes (F : Description) (c : Nat) (x : W → List Word) (E : W → Prop)
    (out : W → Word) (T : Nat) : Prop :=
  ∃ z, ∀ w, E w → ∃ r, Run F z (x w) r ∧ r.output = out w ∧
    r.cost.cLoc ≤ c ∧ r.cost.cTot + bits (initial z (x w)) ≤ T

end Verity.InputComplexity
