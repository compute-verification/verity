module

public import evidence.legacy.Composition

@[expose] public section

namespace Exchange
open Verity (Bits Packed)

/-- Publish and check one declaration. Give the same message to the proof
    and each accounting protocol. A protocol can ignore it or route the
    information a party needs through an explicit message. -/
def period {I : Inputs} {n : Nat} {v : Party} (p : Party)
    (declare : I p → Packed n)
    (verifyDeclaration : Bits n → I v → Bool)
    (proof : Expr (Bits n) → Build I v Unit)
    (accounting : List (Expr (Bits n) → Build I v Unit)) : Build I v Unit := do
  let declared ← checkedMessage p (pure declare) (pure verifyDeclaration)
  parallelAll ((proof :: accounting).map (· declared))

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
variable {I : Inputs} {n : Nat}

/-- A message from the prover to the verifier. -/
def publish (f : Expr (I prover → Packed n)) : Script I (Expr (Bits n)) :=
  message prover [verifier] f

def random (n : Nat) : Script I (Expr (Bits n)) := challenge verifier [prover] n

end Exchange
