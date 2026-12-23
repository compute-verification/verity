import verity.protocols.Dataflow
import verity.runtime.Runtime

set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {Op : Nat → Type u} {I : Inputs} {X Y : Type} {m : Type → Type} [Monad m]

/-- A selector is a one-bit message. A malformed or unavailable one
    disables both arms. Its descendants receive missing results. -/
def decision : Option Message → Option Bool
  | some [b] => some b
  | _ => none

/-- A party in either arm needs to know whether it acts. The caller
    delivers just the decision to these parties, including on failure.
    No one is added merely for appearing before or after the choice. -/
def branch (action : ∀ {n}, Op n → Action I n)
    (deliver : List Party → Option Bool → m Unit) {k : Nat}
    (arms : Unit → List (Σ n, Op n)) (test : Option Message)
    (yes no : Unit → m (Fin k → Option Message)) : m (Fin k → Option Message) := do
  let b := decision test
  let parties := ((arms ()).map fun op => (action op.2).party).eraseDups
  deliver parties b
  match b with
  | some true => yes ()
  | some false => no ()
  | none => return fun _ => none

/-- Materialize the result before any consumer runs. A missing input
    suppresses all outputs just as it suppresses a single round. -/
def localResults {n : Nat} {k : Type} (f : WireFn n k) (args : Fin n → Option Message) :
    m (Thunk (k → Option Message)) := do
  let some xs := (Vector.ofFn args).mapM id | return .pure fun _ => none
  let values := f xs.get
  return .pure (some ∘ values.get)

/-- Use the same dispatch as the flat runtime. Only the arguments of
    this operation are in scope. The parent chooses the result wires. -/
def runFlow {W : Nat → Type → Type} (p : Dataflow Op W X Y) (action : ∀ {n}, Op n → Action I n)
    (provide : Provider I m) (deliver : List Party → Option Bool → m Unit)
    (x : X → Option Message)
    (localOp : ∀ {n k}, W n k → WireFn n k := by exact fun f => f) : m (Y → Option Message) :=
  p.foldM (fun {n} op args =>
    let r := (action op).wire Fin.val
    r.run provide fun i => if h : i < n then args ⟨i,h⟩ else none)
    (fun f => localResults (localOp f)) (branch action deliver) x

end Rounds
