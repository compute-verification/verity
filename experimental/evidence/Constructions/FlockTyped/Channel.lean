import constructions.FlockTyped.Channel
import constructions.FlockTyped.MaskedConversation
import verity.circuits.Traversal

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


private def runFrame {I O : Circuit.Shape} (p : Circuit.Program Circuit.BoolGate I O)
    (x : I.Pos → Bool) (branches : Nat) : IO (Nat × (O.Pos → Bool)) := do
  let some q := Circuit.Program.deserialize p.serialize (Op := Circuit.BoolGate) (I := I) (O := O)
    | throw (.userError "frame decode")
  let ports := List.ofFn O.order.name
  let some t := q.execute Circuit.BoolGate.eval ports x | throw (.userError "frame execution")
  let some bits := t.advice? | throw (.userError "frame advice")
  let some ⟨d,_⟩ := q.unroll ports bits | throw (.userError "frame unroll")
  unless bits.length == branches && d.size == t.circuit.size && d.calls == t.circuit.calls do
    throw (.userError "frame trace")
  if h : O.order.size = t.circuit.outputCount then
    return (d.size, fun j => t.trace (t.circuit.output (Fin.cast h (O.order.index j))))
  else throw (.userError "frame output width")

private def checkHeader (xs : List Bool) (missing : Bool) (expected : List Bool) : IO Unit := do
  let (size, out) ← runFrame (Frame.header xs.length) (Frame.wires xs) 0
  unless size == 2 * xs.length + 1 && out (.inl 0) == missing &&
      (List.ofFn fun i => out (.inr (i,0))) == expected do
    throw (.userError "header result")

private def checkPrefix (xs : List Bool) : IO Unit := do
  let n := xs.length
  let k := n.log2 + 1
  let (_, out) ← runFrame (Frame.parse n) (Frame.wires xs) k
  let missing := out (.inl 0)
  match Format.readLengthTR xs with
  | none => unless missing do throw (.userError "missing delimiter")
  | some (c,m) =>
    let (value,data) := Frame.unpack n k (out ∘ Sum.inr)
    unless !missing && value == c && List.ofFn data == m ++ List.replicate (c+1) false do
      throw (.userError "length or suffix")

private def checkField (xs : Message) (padding w : Nat) : IO Unit := do
  let n := xs.length + padding
  let (_, out) ← runFrame (Frame.field n w) (Frame.input n xs.length xs) 0
  let expected := if w ≤ xs.length then some (xs.splitAt w) else none
  unless Frame.unpackField (n := n) w out == expected do
    throw (.userError s!"field {w}, length {xs.length}, padding {padding}")
  if w ≤ xs.length then
    let (_, next) ← runFrame (Frame.field n 1) (out ∘ Sum.inr ∘ Sum.inr) 0
    let tail := xs.drop w
    let wanted := if tail.isEmpty then none else some (tail.splitAt 1)
    unless Frame.unpackField (n := n) 1 next == wanted do
      throw (.userError "field consumed padding")

private def checkFrames : IO Unit := do
  for w in [0,1,2,7,8,128,512] do
    checkField [] 0 w
    checkField (List.replicate (w-1) false) 4 w
    checkField (List.replicate w false) 4 w
    checkField (List.replicate w true ++ [false,true,false]) 4 w
  for n in [0,1,2,3,4,7,8,15,16,31,32] do
    let ones := List.replicate n true
    checkPrefix ones
    checkPrefix (ones ++ [false])
    checkPrefix (ones ++ [false,true,false,true,true])
  checkHeader [] true []
  checkHeader [false] false [false]
  checkHeader [true, false, true] false [true, false, false]
  checkHeader (List.replicate 256 true) true (List.replicate 256 true)
  checkHeader (List.replicate 256 true ++ [false]) false (List.replicate 256 true ++ [false])
  let nested := Format.list (Format.list Format.bit)
  let fields := [[false,true],[],[true]]
  let tail := [false,true,true]
  unless nested.read (nested.write fields ++ tail) == some (fields, tail) do
    throw (.userError "nested remainder")
  for bits in [[true,false], [true,false,true], [true,false,true,false]] do
    unless (nested.read bits).isNone do throw (.userError "truncated nested list")
  let read := (Format.list Format.bit).codec.decode
  unless read [true,true,false,false,true] == some [false,true] && read [false] == some [] do
    throw (.userError "valid list")
  for bits in [[], [true], [true,false], [false,true], [true,true,true,false,true]] do
    unless (read bits).isNone do throw (.userError "invalid list")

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
  checkFrames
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
