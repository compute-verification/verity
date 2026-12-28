import verity.runtime.Runtime

/-! The run of an argument: a graph executed against any behaviour of its
    parties. The interpreter is the runtime's. Nothing here numbers the
    graph or fixes a construction. -/
set_option autoImplicit false
namespace Rounds
open Verity
variable {I : Inputs} {m : Type → Type} [Monad m]

/-- Every action's result in execution order, after the parent's inputs.
    An absent result is a refusal or an action that was not reached. -/
abbrev Record := Array (Option Message)

/-- Any behaviour of every party. One function answers each reached action
    from its index in execution order, the action and the arguments
    delivered to it. It may refuse, send anything, or have effects. -/
abbrev Handler (I : Inputs) (m : Type → Type) :=
  ∀ {k : Nat}, Nat → Action I k → List Message → m (Option Message)

/-- Party v's actions are answered by the graph's own functions, with some
    provider for its private inputs. Every other action is arbitrary. -/
def Handler.Follows (v : Party) (reply : Handler I m) : Prop :=
  ∀ (i : Nat) {k : Nat} (a : Action I k), a.party = v → ∃ provide : Provider I m, reply i a = a.respond provide

/-- Answer one action and record the result. An action with a missing
    argument is not reached: it asks nothing and records an absent result. -/
def Handler.record (reply : Handler I m) {k : Nat} (a : Action I k) (xs : Option (List Message)) :
    StateT Record m (Option Message) := fun h => do
  let y ← match xs with
    | none => pure none
    | some values => reply h.size a values
  pure (y,h.push y)

/-- Execute a graph against a handler. The result is the graph's own, with
    the record of the run. -/
def Graph.interact {n : Nat} (g : Graph I n) (reply : Handler I m) (input : Fin n → Message) :
    m (Option Message × Record) := do
  let (out,h) ← (interactFlow g (fun a => a) reply.record (fun _ _ => pure ()) (some ∘ input)).run
    (Array.ofFn (some ∘ input))
  pure (out (),h)

/-- The run returned, and its result is the verdict one. -/
def Accepted (run : Except String (Option Message × Record)) : Prop :=
  ∃ h, run = .ok (some [true],h)

end Rounds
