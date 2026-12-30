module

public import evidence.legacy.Spec

@[expose] public section

namespace Exchange
variable {α β γ : Type}
open Verity (Bits Packed)

variable {I : Inputs} {v : Party}

/-- Start both children at the same round. The parent combines their
    results after scheduling both. Only the parent may close a period. -/
def parallelWith (combine : α → β → γ) (a : Build I v α) (b : Build I v β) :
    Build I v γ := fun start =>
  -- Projections let Lean reduce a single address without forcing both
  -- results of every nested child during the search for shared messages.
  let left := a.run start
  let right := b.run {left.2 with rounds := start.rounds}
  (combine left.1 right.1, {right.2 with
    rounds := max left.2.rounds right.2.rounds
    buildError := if right.2.decisions.length == start.decisions.length then right.2.buildError
                  else some "close the period outside parallel"})

def parallel (a b : Build I v Unit) : Build I v Unit :=
  parallelWith (fun _ _ => ()) a b

def parallelAll (children : List (Build I v Unit)) : Build I v Unit :=
  children.foldr parallel (pure ())

/-- Close this period. The next one can still refer to earlier messages. -/
def checkpoint : Build I v Unit := modify fun s =>
  {s with decisions := s.decisions ++ [⟨s.rounds,s.pending⟩], pending := pure fun _ => true}

def buildWith (body : Build I v α) : α × Protocol I v :=
  let (x,s) := (body <* checkpoint).run {}
  (x,s.toProtocol)

def build (body : Build I v Unit) : Protocol I v := (buildWith body).2

/-- Send one message to the party making the decision, add its check,
    and return the same reference for any later use. -/
def checkedMessage {n : Nat} (sender : Party) (make : Expr (I sender → Packed n))
    (verify : Expr (Bits n → I v → Bool)) : Build I v (Expr (Bits n)) := do
  let sent ← message sender [v] make
  check (verify <*> sent)
  return sent

end Exchange
