import constructions.FlockTyped.Channel
import constructions.FlockTyped.MaskedConversation

/-! Scheduling and parsing tests. These syntactically valid zero replies
are deliberately unrelated to any witness. -/
open Verity Rounds Constructions.FlockTyped

private def fixtures {R C : Type} : Phase R C → List Message
  | .send f => match f.read (List.replicate 1024 false) with
    | some (r,_) => [f.write r]
    | none => []
  | .draw .. => []
  | .append p q => fixtures p ++ fixtures q
  | .each n p => (List.replicate n (fixtures p)).flatten
  | .list xs p => xs.flatMap fun x => fixtures (p x)
  | .via p .. => fixtures p

private def checkPhase {R C : Type} (name : String) (phase : Phase R C) (c : C) : IO Unit := do
  let ms := fixtures phase
  let reply := fun (k : Nat) (_ : List Message) => ms[k]?
  let p := phase.peer reply
  let wire := Endpoint.connect prover verifier p (Phase.request phase.turns (phase.draws c))
  unless wire.1.length == phase.turns.length && wire.2.isSome do
    throw (IO.userError s!"{name} incomplete log")
  let some r := phase.exchange p c | throw (IO.userError s!"{name} failed to parse")
  unless phase.messages r == ms do throw (IO.userError s!"{name} replies changed")
  for k in List.range ms.length do
    let stopped := phase.peer fun j xs => if j == k then none else reply j xs
    unless (phase.exchange stopped c).isNone do throw (IO.userError s!"{name} missed stop {k}")
    let malformed := phase.peer fun j xs => if j == k then some [] else reply j xs
    unless (phase.exchange malformed c).isNone do throw (IO.userError s!"{name} missed empty reply {k}")
  IO.println s!"{name} {wire.1.length} deliveries, {ms.length} stops and {ms.length} malformed replies"

private def checkLengths : IO Unit := do
  let n := 100000
  let ones := List.replicate n true
  let bits := Format.list Format.bit
  unless (bits.read ones).isNone do throw (IO.userError "unterminated length")
  unless (bits.read (ones ++ [false] ++ ones.tail)).isNone do throw (IO.userError "short payload")
  let some (xs, rest) := bits.read (ones ++ [false] ++ ones ++ [false, true])
    | throw (IO.userError "long payload")
  unless xs == ones && rest == [false, true] do throw (IO.userError "length or remainder")

def main : IO Unit := do
  checkLengths
  let t := Phase.append (.draw 1 Format.bit) (.send Format.bit)
  let echo := t.peer fun _ xs => xs.getLast?
  for b in [true,false] do
    unless (t.exchange echo (b,())).map Prod.snd == some b do throw (IO.userError "echo")
  let early : Endpoint Party Message Unit := .send verifier [true] (.done ())
  let wrong : Endpoint Party Message Unit := .recv verifier fun m => .send prover m (.done ())
  let long : Endpoint Party Message Unit := .recv verifier fun m => .send verifier (m ++ m) (.done ())
  for peer in [early,wrong,long] do
    unless (t.exchange peer (true,())).isNone do throw (IO.userError "unexpected reply")
  let S : Constraints := ⟨14,11,by decide,fun _ => [],fun _ => [],0,[]⟩
  let bit : Codec Nat := ⟨fun n => [n != 0], fun m => m.head?.map Bool.toNat⟩
  checkPhase "plain" (sessionPhase bit 1 bit 1 S) (zeroCoins S)
  checkPhase "masked" (maskedSessionPhase bit 1 bit 1 S) (zeroMaskedCoins S)
