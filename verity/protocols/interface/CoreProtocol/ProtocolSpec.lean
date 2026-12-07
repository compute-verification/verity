/-
A protocol of the older interface (`Core.Protocol`) as a spec: the prover sends the commitment and then the evidence,
and the verifier's last round is the protocol's check. The rounds that produce the evidence are not in it.
-/
module

public import CoreProtocol.Protocol
public import CoreProtocol.Host

@[expose] public section

namespace Core

open Lean (Json)
open Flock (V)

namespace Protocol

/-- The most bytes a commitment, or the evidence, may be. -/
def CAP : Nat := 2 ^ 40

/-- Why the last round refuses: the answer's verdict and its reason. -/
def refusal (a : Answer) : String := s!"{a.protocol}: {a.verdict.name}: {a.reason.getD ""}"

/-- **A protocol's spec.** Its parameters are the protocol's, as canonical JSON, and the prover's input is the
commitment and the evidence. The verifier accepts where `P.answer` does; an undecided answer is no accept. -/
def spec (P : Protocol) : Spec where
  id := P.id
  Params := ByteArray
  Statement := Unit
  Input := ByteArray × ByteArray
  parties := [.prover, .verifier]
  order pp _ :=
    .round { sender := .prover, receivers := [.verifier], size := CAP, exact := false,
             compute := fun view => pure view.given.1 } fun commitment =>
    .round { sender := .prover, receivers := [.verifier], size := CAP, exact := false,
             compute := fun view => pure view.given.2 } fun evidence =>
    .last fun _ =>
      let a := P.answer pp (commitment.getD .empty) (evidence.getD .empty)
      if a.verdict == .accept then pure () else throw (refusal a)

/-- The prover's input from its text, `{"commitment": HEX, "evidence": HEX}`. -/
def input (bytes : ByteArray) : V (ByteArray × ByteArray) := do
  let text ← (String.fromUTF8? bytes).elim (throw "input: it is not UTF-8") pure
  let j ← Flock.JsonParse.parse text
  pure (← Flock.unhex (← Flock.J.str j "commitment" "input"), ← Flock.unhex (← Flock.J.str j "evidence" "input"))

/-- The spec with its texts: the parameters are the protocol's JSON, and the statement is `null`. -/
def hosted (P : Protocol) : Hosted where
  spec := P.spec
  params j := do pure (← Flock.canon j).toUTF8
  statement _ := pure ()
  input := input

end Protocol

end Core
