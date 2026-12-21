import verity.protocols.Spec

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {v : Party}

/-- Both children start at the same round. Close periods outside parallel. -/
def parallel (a b : Build I v Unit) : Build I v Unit := do
  let start := (← get).rounds
  a
  let stop := (← get).rounds
  modify fun s => {s with rounds := start}
  b
  modify fun s => {s with rounds := max stop s.rounds}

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
abbrev memory := "memory"
abbrev network := "network"
def parties := [prover,verifier,memory,network]
/-- A convenience for the four roles in the examples. Other protocols
    supply their own string-indexed input types. -/
def roles (P V M N : Type) (p : Party) : Type :=
  if p = prover then P else if p = verifier then V else if p = memory then M
  else if p = network then N else Unit

def assign {P V M N : Type} (w : P) (v : V) (m : M) (n : N) (p : Party) :
    roles P V M N p := by
  unfold roles
  split
  · exact w
  split
  · exact v
  split
  · exact m
  split
  · exact n
  exact ()

abbrev Script (I : Inputs) := Build I verifier
variable {n : Nat}

/-- Only the parent chooses which statement goes to which proof. -/
def publish (f : Expr (I prover → Message n)) : Script I (Expr (Bits n)) :=
  message prover [verifier] f

def random (n : Nat) : Script I (Expr (Bits n)) := challenge verifier [prover] n

end Exchange
