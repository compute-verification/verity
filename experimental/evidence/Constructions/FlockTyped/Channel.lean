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


private def checkHeader (xs : List Bool) (missing : Bool) (expected : List Bool) : IO Unit := do
  let some p := Verity.Circuit.Program.deserialize (Frame.header xs.length).serialize
      (Op := Verity.Circuit.BoolGate)
      (I := Verity.Circuit.Shape.batch xs.length (.axis 1) (.axis 1)) (O := Verity.Circuit.Shape.batch xs.length (.axis 1) (.axis 1))
    | throw (.userError "header decode")
  let ports : List (Fin 1 ⊕ (Fin xs.length × Fin 1)) :=
    .inl 0 :: List.ofFn fun i => .inr (i,0)
  let some run := p.execute Verity.Circuit.BoolGate.eval ports
      (Sum.elim (fun _ => true) fun (i,_) => xs.get i)
    | throw (.userError "header execution")
  let some ⟨d,_⟩ := p.unroll ports [] | throw (.userError "header unrolling")
  let out := run.trace ∘ run.circuit.output
  unless d.size == 2 * xs.length + 1 && d.size == run.circuit.size &&
      List.ofFn out == missing :: expected do
    throw (.userError "header result")

private def checkPrefix (xs : List Bool) : IO Unit := do
  let n := xs.length
  let k := n.log2 + 1
  let O := Verity.Circuit.Shape.sum (.axis 1) (Frame.result n k)
  let some p := Verity.Circuit.Program.deserialize (Frame.parse n).serialize
      (Op := Verity.Circuit.BoolGate) (I := Frame.stream n) (O := O)
    | throw (.userError "prefix decode")
  let ports := List.ofFn O.order.name
  let some t := p.execute Verity.Circuit.BoolGate.eval ports (Frame.wires xs)
    | throw (.userError "prefix execution")
  let some bits := t.advice? | throw (.userError "prefix advice")
  let some ⟨d,_⟩ := p.unroll ports bits | throw (.userError "prefix unroll")
  unless bits.length == k && d.size == t.circuit.size && d.calls == t.circuit.calls do
    throw (.userError "prefix trace")
  if h : O.order.size = t.circuit.outputCount then
    let out := fun j => t.trace (t.circuit.output (Fin.cast h (O.order.index j)))
    let missing := out (.inl 0)
    match Format.readLengthTR xs with
    | none => unless missing do throw (.userError "missing delimiter")
    | some (c,m) =>
      let (value,data) := Frame.unpack n k (out ∘ Sum.inr)
      unless !missing && value == c && List.ofFn data == m ++ List.replicate (c+1) false do
        throw (.userError "length or suffix")
  else throw (.userError "prefix output width")

private def checkFrames : IO Unit := do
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
  let codec : Codec Bool := ⟨fun b => [b], fun m => m.head?⟩
  let read := (Format.list (.fixed codec 1)).codec.decode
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
