module

public import security.Definitions.Finite
public import verity.circuits.ProgramCode

/-! The complexity profile of a task for a fixed program F. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

def bits (xs : List Word) := (xs.map List.length).sum

def frame (x : Word) : Word := number x.length ++ x

/-- A sender gives the number of positions to skip, then a payload.
    Zero addresses the next position. The same binary code frames lengths. -/
abbrev Delivery := Nat × Word

def packet (m : Delivery) := number m.1 ++ frame m.2

def emission (out : Word) (msgs : List Delivery) := frame out ++ msgs.flatMap packet

/-- Pending inboxes in increasing order. Each gap is relative to the
    preceding inbox, starting just after the current copy. -/
def enqueue (skip : Nat) (msg : Word) : List Delivery → List Delivery
  | [] => [(skip,msg)]
  | (d,x) :: xs =>
    if skip < d then (skip,msg) :: (d-skip-1,x) :: xs
    else if skip = d then (d,x ++ msg) :: xs
    else (d,x) :: enqueue (skip-d-1) msg xs

def deliver (pending msgs : List Delivery) :=
  msgs.foldl (fun q m => enqueue m.1 m.2 q) pending

def contiguous (xs : List Word) : List Delivery := xs.map (0, ·)

/-- Work c and input bits k. Local bounds apply to each copy separately. -/
structure Cost where
  cLoc : Nat
  kLoc : Nat
  cTot : Nat
  kTot : Nat
  deriving DecidableEq

def Cost.fits (a b : Cost) : Prop :=
  a.cLoc ≤ b.cLoc ∧ a.kLoc ≤ b.kLoc ∧ a.cTot ≤ b.cTot ∧ a.kTot ≤ b.kTot

instance instDecidableFits (a b : Cost) : Decidable (a.fits b) := by unfold Cost.fits; infer_instance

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

/-- A copy sees only its accumulated input. Its emitted bits specify
    its answer contribution and every outgoing address and payload.
    The gap locates the copy in the queue and is never an input to F. -/
inductive Executes (F : Description) : List Delivery → Result → Prop where
  | done : Executes F [] .empty
  | step {gap : Nat} {x : Word} {pending : List Delivery} {h : Snapshot BitOp}
      {out : Word} {messages : List Delivery} {rest : Result}
      (ran : F.run x = some h)
      (sent : h.2.sent = emission out messages)
      (next : Executes F (deliver pending messages) rest) :
      Executes F ((gap,x) :: pending) (rest.prepend x out h)

/-- Every initial port gets an advice frame followed by its external bits.
    Positions, instructions and other private parameters can be supplied here. -/
def initial (z x : List Word) := List.zipWith (fun a b => frame a ++ b) z x

def Run (F : Description) (z x : List Word) (r : Result) : Prop :=
  z.length = x.length ∧ Executes F (contiguous (initial z x)) r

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
