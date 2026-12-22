import verity.protocols.Spec

namespace Exchange
open Verity (Bits Message)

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

/-- Move challenge generation to a different party. The previous issuer
    now receives the challenge. This operation alone does not give recursion. -/
def Protocol.issueFrom (s : Protocol I v) (old new : Party) : Protocol I v :=
  {s with messages := s.messages.map fun m =>
    match m.source with
    | .challenge =>
      if m.sender == old && old != new then
        ⟨{m.toRoute with sender := new, recipients := old :: m.recipients.erase new},.challenge⟩
      else m
    | .compute _ => m}

/- The four parties used by Verity. The schedule itself permits any party names. -/
abbrev prover := "prover"
abbrev verifier := "verifier"
abbrev memoryAttester := "memory"
abbrev networkAttester := "network"
def parties := [prover,verifier,memoryAttester,networkAttester]
/-- A convenience for the four roles in the examples. Other protocols
    supply their own string-indexed input types. -/
def roles (P V M N : Type) (p : Party) : Type :=
  if p = prover then P else if p = verifier then V else if p = memoryAttester then M
  else if p = networkAttester then N else Unit

def assign {P V M N : Type} (proverInput : P) (verifierInput : V)
    (memoryInput : M) (networkInput : N) (p : Party) : roles P V M N p := by
  unfold roles
  split
  · exact proverInput
  split
  · exact verifierInput
  split
  · exact memoryInput
  split
  · exact networkInput
  exact ()

abbrev Script (I : Inputs) := Build I verifier
variable {n : Nat}

/-- A message from the prover to the verifier. -/
def publish (f : Expr (I prover → Message n)) : Script I (Expr (Bits n)) :=
  message prover [verifier] f

def random (n : Nat) : Script I (Expr (Bits n)) := challenge verifier [prover] n

end Exchange
