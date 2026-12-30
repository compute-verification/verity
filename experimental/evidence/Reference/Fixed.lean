module

public import evidence.Reference.Recursion

@[expose] public section
set_option autoImplicit false
namespace Rounds
open Normalize
variable {I : Inputs} {p v : Party} {n : Nat} {m : Type → Type} [Monad m]
namespace Fixed

/-- The caller supplies the messages so far. One lazy snapshot serves all
    local computations until the next round. A missing message disables reuse. -/
abbrev Resume (R : Type) := Thunk (Option (List Message)) → R

/-- Like Normalize.Build, but yield each round as soon as it is available.
    Resuming the fold retains its pure bindings for all subsequent replies. -/
def Eval (R α : Type) :=
  (List Message → Bool) → Nat → (α → Nat → Resume R) → Resume R

instance {R} : Monad (Eval R) where
  pure x _ a k := k x a
  bind f g active a k := f active a (fun x b => g x active b k)

variable {R : Type}

def prepare {k : Type} (f : WireFn n k) (args : Fin n → Wire) :
    Eval R (Thunk (k → Wire)) := fun _ i next h =>
  next (share i h.get f args) i h

def move (send : Round I → Resume R → Resume R) (op : Protocol.Op I (.publicCoin p v) n) (args : Fin n → Wire) :
    Eval R Wire := fun active i next =>
  let emit := fun (s : Normalized.Slot I p v) =>
    send (s.round i) (next (fun xs => xs[i]?.getD []) (i+1))
  match op with
  | .compute f =>
    prepare (single f) args
      active i fun result => next (result.get ())
  | .reply w req f =>
    emit (.reply w req active fun x xs => f x fun i => args i xs)
  | .challenge slot => emit (.challenge slot active)

def branch (b : Wire) (yes no : Unit → Eval R (Fin n → Wire)) :
    Eval R (Fin n → Wire) := fun active i next =>
  let arm := fun bit xs => active xs && b xs == [bit]
  yes () (arm true) i fun t taken =>
    no () (arm false) taken fun f both =>
      next (fun i xs => if b xs == [true] then t i xs else f i xs) both

/-- Emit exactly the normalized schedule. The verdict is the ordinary
    verifier's decision on its own transcript. -/
def schedule (g : Protocol I (Fin n) Unit (.publicCoin p v)) (send : Round I → Resume R → Resume R)
    (done : Resume R) : Resume R :=
  g.foldActions (move send) prepare (fun _ => branch) (fun i xs => xs[i.val]?.getD [])
    (fun _ => true) n fun _ count =>
      send (verdict v (List.range count) (Normalize.schedule g).decide) done

end Fixed

/-- Run a bounded interaction on the fixed schedule with the same reply
    interface as RoundList.interact. The runtime owns the evolving history. -/
def interactFixed (g : Protocol I (Fin n) Unit (.publicCoin p v)) (input : Fin n → Message)
    (reply : Nat → Round I → List Message → m (Option Message)) : m History :=
  let resume := fun (k : Fixed.Resume (History → m History)) (h : History) =>
    k (Thunk.mk fun _ => h.toList.mapM id) h
  let send := fun r k _ h => RoundList.step reply h r >>= resume k
  resume (Fixed.schedule g send (fun _ => pure)) (Array.ofFn (some ∘ input))

def runFixed (g : Protocol I (Fin n) Unit (.publicCoin p v)) (provide : Provider I m) (input : Fin n → Message) :
    m History :=
  interactFixed g input fun _ r xs => r.respond provide xs

end Rounds
