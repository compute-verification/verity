import verity.protocols.proof.Challenges
import constructions.FlockTyped.Request
import constructions.FlockTyped.OpeningAddress
import constructions.FlockTyped.Channel
import constructions.FlockTyped.Framing
import constructions.FlockTyped.ReplyChecks
import constructions.FlockTyped.MaskedConversation
import evidence.Constructions.FlockTyped.Programs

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

-- A prefix reader leaves the following session alone. The standalone
-- reader must consume exactly one session, including the final frame.
private def checkSessionFormat (S : Constraints) (bit : Codec Nat) : IO Unit := do
  let reference := sessionPhase bit 1 bit 1 S
  let ms := fixtures reference
  let f := Format.session bit 1 bit 1 S
  let some (reply,rest) := f.read (ms ++ ms) | throw (.userError "session prefix refused")
  unless rest == ms && f.write reply == ms && reference.messages reply == ms do
    throw (.userError "session boundary or encoding changed")
  let read := Replies.all f.parse
  unless (read ms).isSome && (read (ms ++ [[]])).isNone && (read ms.dropLast).isNone do
    throw (.userError "session did not consume exactly its frames")
  for i in List.range ms.length do
    for bad in [[],(ms[i]?.getD []) ++ [false]] do
      if (read (ms.set i bad)).isSome then
        throw (.userError s!"accepted malformed frame {i}")
  IO.println s!"{ms.length} reply frames checked in both directions"

-- The independent reference decodes each complete value and checks
-- that it has no suffix. The deployed receiver uses circuit tests.
private def readers {R C : Type} (phase : Phase R C) (limit : Nat) :=
  phase.readers.map fun f => Endpoint.receiveUntil prover (fun m => decide (f m = some [])) limit []

private def replay {R C : Type} (phase : Phase R C) (c : C) (xs : Message) : Option R :=
  let receiver := (Phase.request phase.turns (phase.draws c)).readFrames (fun _ r => r) (readers phase xs.length)
  (Endpoint.fromInputs prover receiver xs).join.bind phase.reply.all

-- Drive the live request and parser. The reference supplies fixtures,
-- the scripted peer and an independent prediction of the delivery log.
private def checkRequest {R C : Type} (name : String) (phase : Phase R C) (c : C)
    (request : Endpoint Party Message Bool) (format : Format R Message) : IO Unit := do
  let ms := fixtures phase
  let parse := Replies.all format.parse
  let receive := fun budget => request.readFrames (fun _ r => r) (readers phase budget)
  let recover := fun (xs : Message) => (Endpoint.fromInputs prover (receive xs.length) xs).join.bind parse
  -- A verifier can send fields separately or together. Compare challenge
  -- bits in order while retaining every individual prover reply.
  let live := request.fragment
  let draws := phase.draws c
  let reference := (Phase.request phase.turns draws).fragment
  let slots := Phase.request phase.turns (draws.map fun d => d.map fun b => [b])
  let peer := fun (answers : Nat → Option Message) =>
    Endpoint.answerTo verifier (fun k _ => (answers k).map (fun m => [m])) slots 0 []
  let p := peer fun k => ms[k]?
  let wire := Endpoint.connect prover verifier p live
  unless wire.1 == (Endpoint.connect prover verifier p reference).1 && wire.2.isSome do
    throw (IO.userError s!"{name} incomplete log")
  let some r := parse (Endpoint.sentValues prover wire.1) | throw (IO.userError s!"{name} failed to parse")
  unless format.write r == ms do throw (IO.userError s!"{name} replies changed")
  let some decodedStream := recover ms.flatten
    | throw (.userError s!"{name} failed to recover message boundaries")
  unless format.write decodedStream == ms && (recover (ms.flatten ++ [true])).isNone do
    throw (.userError s!"{name} stream consumption")
  let read := fun budget (answers : Nat → Option Message) =>
    let bits := Endpoint.answerTo verifier (fun i _ => answers i) request 0 []
    ((Endpoint.runAgainst verifier prover (receive budget) bits).bind Prod.fst).bind parse
  let limit := (ms.map List.length).foldl max 0
  let some decoded := read limit (fun i => ms[i]?)
    | throw (.userError s!"{name} bit peer failed at exact budget")
  unless format.write decoded == ms do throw (.userError s!"{name} bit replies changed")
  if limit > 0 && (read (limit - 1) (fun i => ms[i]?)).isSome then
    throw (.userError s!"{name} oversized reply")
  for k in List.range ms.length do
    for bad in [none, some []] do
      let answers := fun j => if j == k then bad else ms[j]?
      let p := peer answers
      let sent := (Endpoint.connect prover verifier p live).1
      unless sent == (Endpoint.connect prover verifier p reference).1 &&
          (parse (Endpoint.sentValues prover sent)).isNone && (read limit answers).isNone do
        throw (IO.userError s!"{name} missed missing or empty reply {k}")
  IO.println s!"{name} {wire.1.length} challenge bits and reply frames, {ms.length} stops and {ms.length} malformed replies"


private def runFrame {I O : Circuit.Shape} (p : Circuit.Program Circuit.BoolGate I O)
    (x : I.Pos → Bool) (branches : Nat) : IO (Nat × (O.Pos → Bool)) := do
  let some q := FlockTest.reload p | throw (.userError "frame decode")
  let (size,count,out) ← FlockTest.traceProgram Circuit.BoolGate.eval q x
  unless count == branches do throw (.userError "frame trace")
  return (size,out)

private def checkHeader (xs : List Bool) (missing : Bool) (expected : List Bool) : IO Unit := do
  let (size, out) ← runFrame (Frame.header xs.length) (Frame.scanBits xs.length true xs) 0
  unless size == 2 * xs.length + 1 && out (.inl 0) == missing &&
      (List.ofFn fun i => out (.inr (i,0))) == expected do
    throw (.userError "header result")

private def checkPrefix (xs : Message) (padding := 0) : IO Unit := do
  let n := xs.length + padding
  let p := Frame.withLength (n := n) (.ret (.id _))
  let (_, out) ← runFrame p (Frame.input n xs.length xs) (n.log2 + 1)
  let decoded := Frame.decode n (Frame.buffer n) out
  unless (decoded.map fun (c,x) => (c, Frame.contents n x)) == Format.readLengthTR xs do
    throw (.userError "length or suffix")
  if let some (_,rest) := decoded then
    let bits := List.ofFn fun i => rest (Frame.raw (n := n) i)
    let tail := Frame.contents n rest
    unless bits == tail ++ List.replicate (n - tail.length) false do
      throw (.userError "suffix padding")

/-- Two headers and one field in one serialized program. No intermediate
list or trusted length is supplied by the host. -/
private def checkNested (xs : Message) (padding w : Nat) : IO Unit := do
  let n := xs.length + padding
  let O := Frame.fieldOutput n w
  let inner := Frame.withLength (Frame.field n w)
  let (_, out) ← runFrame (Frame.withLength inner) (Frame.input n xs.length xs) (2 * (n.log2 + 1))
  let got := do
    let (a, rest) ← Frame.decode n (Frame.result ((Circuit.Shape.axis 1).sum O) (n.log2+1)) out
    let (b, field) ← Frame.decode n O rest
    let (value, tail) ← Frame.unpackField (n := n) w field
    pure (a,b,value,tail)
  let expected := do
    let (a, ys) ← Format.readLengthTR xs
    let (b, zs) ← Format.readLengthTR ys
    guard (w ≤ zs.length)
    pure (a,b,zs.take w,zs.drop w)
  unless got == expected do throw (.userError "nested length and field")

private def checkFields (xs : Message) (padding w : Nat) : IO Unit := do
  let n := xs.length + padding
  let p := Frame.withFields w (Frame.field n 1)
  let (_, out) ← runFrame p (Frame.input n xs.length xs) (2 * (n.log2 + 1))
  let got := (Frame.decodeFields n w (Frame.fieldOutput n 1) out).map fun (c, data, rest) =>
    (c, data, Frame.unpackField (n := n) 1 rest)
  let expected := do
    let (c, body) ← Format.readLengthTR xs
    guard (c*w ≤ body.length)
    let tail := body.drop (c*w)
    pure (c, body.take (c*w), if tail.isEmpty then none else some (tail.splitAt 1))
  unless got == expected do throw (.userError s!"list of width {w}, length {xs.length}")
  let count := expected.map Prod.fst
  let c := count.getD 0
  for k in [c, c+1, c + 2^(n.log2+1)] do
    unless Frame.runCheck (Frame.checkFields n (Frame.fieldOutput n 1) k) out == (count == some k) do
      throw (.userError s!"field count {k} at width {w}")

  if let some (c,data,_) := got then
    for i in List.range c do
      let selection := Frame.item n w i (Frame.fieldOutput n 1)
      let wires := Circuit.Program.feed selection out
      unless List.ofFn wires == (data.drop (i*w)).take w do
        throw (.userError s!"field {i} of {c} at width {w}")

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

private def checkDeliveries (w : Nat) (xs : Message) : IO Unit := do
  let x := Frame.delivered (w+1) xs
  let (_, field) ← runFrame (Frame.exactField w) x 1
  let (_, present) ← runFrame (Frame.allPresent w) x 1
  let full := xs.length == w
  unless field (.inl 0) == full && List.ofFn (field ∘ Sum.inr) == List.ofFn (Frame.padded w xs) &&
      present 0 == (full && xs.all id) do
    throw (.userError s!"delivery flags {xs}, expected {w}")

private def checkReplies : IO Unit := do
  let fixed := Frame.checkWidth
  let checks : List Frame.Check := [fixed 1, fixed 0, fixed 2]
  let cases : List (List Message × Nat × Bool) :=
    [([[true], [], [false,true]], 5, true), ([[false], [], [true,false]], 5, true),
     ([[], [], [false,true]], 2, false), ([[false], [false], [false,true]], 3, false),
     ([[false], [], [true]], 5, false), ([[true], []], 3, false),
     ([[true], [], [true,false], []], 5, false), ([], 0, false)]
  for (ms, branches, expected) in cases do
    let (_, out) ← runFrame (Frame.checkAll checks (ms.map List.length)) (Frame.deliveries ms) branches
    unless out 0 == expected && Frame.validate checks ms == expected do
      throw (.userError s!"reply parser {ms}")

private def checkTranscript : IO Unit := do
  let checks := [Frame.checkWidth 2, Frame.checkWidth 1]
  for flags in [[], [true], [true,true], [false,true], [true,false], [true,true,true]] do
    for c in [[], [true], [false,true], [true,false], [false,true,false]] do
      for r in [[], [true], [false], [true,true]] do
        let msgs := [c,r]
        let ns := msgs.map List.length
        let valid := Frame.both (Frame.allPresent 2) (Frame.checkAll checks ns)
        let input := Sum.elim (Frame.delivered 3 flags) (Frame.deliveries msgs)
        let full := flags == [true,true]
        let wellFormed := full && c.length == 2 && r.length == 1
        let branches := 3 + if full then (if c.length == 2 then 4 else 2) else 0
        let body : Circuit.Program Circuit.BoolGate ((Frame.buffer 3).sum (Frame.buffers ns))
            (Circuit.Shape.axis 1) :=
          .let (.prim .xor) (.ofFn fun i => if i.val == 0 then
            .inr (.inl (Frame.source (n := c.length) Frame.raw 0)) else
            .inr (.inr (.inl (Frame.source (n := r.length) Frame.raw 0))))
            (.branch (.inr 0) (Frame.verdict _ true) (Frame.verdict _ false))
        let (_, out) ← runFrame (valid.guardThen body) input (branches + wellFormed.toNat)
        unless out 0 == (wellFormed && c.head? != r.head?) do throw (.userError "guarded transcript")

private def checkFrames : IO Unit := do
  checkReplies
  checkTranscript
  for w in [0,1,2,7,8,16] do
    for n in [w-1,w,w+1] do
      for i in [:n+1] do
        checkDeliveries w ((List.range n).map (· != i))
  for xs in [[], [true,true], [true,false,true], [true,false,true,false],
      [false,false,false], [true,true,false,true,false,true,false,true]] do
    checkPrefix xs 4
    for w in [0,1,2] do
      checkNested xs 4 w
      checkFields xs 4 w
  for w in [128,512] do
    let data := List.ofFn (n := 2*w) fun i => decide (i.val % 7 < 3)
    checkFields ([true,true,false] ++ data ++ [true,false]) 2 w
  for c in [0,1,3,5] do
    for w in [1,3] do
      for bits in [c*w-1,c*w,c*w+2] do
        checkFields (List.replicate c true ++ false :: List.replicate bits true) 3 w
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
  let nested := Format.list Format.bits
  let fields := [[false,true],[],[true]]
  let tail := [false,true,true]
  unless nested.read (nested.write fields ++ tail) == some (fields, tail) do
    throw (.userError "nested remainder")
  for bits in [[true,false], [true,false,true], [true,false,true,false]] do
    unless (nested.read bits).isNone do throw (.userError "truncated nested list")
  let read := Format.bits.codec.decode
  unless read [true,true,false,false,true] == some [false,true] && read [false] == some [] do
    throw (.userError "valid list")
  for bits in [[], [true], [true,false], [false,true], [true,true,true,false,true]] do
    unless (read bits).isNone do throw (.userError "invalid list")

private def checkLengths (bits : Format Message) : IO Unit := do
  let n := 100000
  let ones := List.replicate n true
  unless (bits.read ones).isNone do throw (IO.userError "unterminated length")
  unless (bits.read (ones ++ [false] ++ ones.tail)).isNone do throw (IO.userError "short payload")
  let some (xs, rest) := bits.read (ones ++ [false] ++ ones ++ [false, true])
    | throw (IO.userError "long payload")
  unless xs == ones && rest == [false, true] do throw (IO.userError "length or remainder")

/-- Count the actual child calls via the branch trace. Missing delimiters
and failed children must suppress all subsequent child calls. -/
private def checkLoop (xs : Message) (padding calls : Nat) : IO Unit := do
  let n := xs.length + padding
  let digits := n.log2 + 1
  for j in List.range (n+1) do
    if h : j ≤ n then
      let p := Frame.seek j h (Frame.block n 1)
      let branches := digits + j + min j (Frame.ones xs) + min j calls * (2 * digits)
      let (_, out) ← runFrame p (Frame.delivered n xs) branches
      let got := (Frame.remaining out).map (Frame.contents n)
      let expected := do
        let (count,body) ← Format.readLength xs
        let (_,tail) ← Format.readCount Format.bits (min j count) body
        return tail
      unless got == expected do throw (.userError s!"nested list boundary after {j} entries")

private def checkLoops : IO Unit := do
  for padding in [0,3] do
    checkLoop [] padding 0
    checkLoop [true,true] padding 0
    checkLoop [false,true,false] padding 0
    checkLoop [true,true,false,false,false,true] padding 2
    checkLoop [true,true,false,true,false,true,false,false] padding 2
    checkLoop [true,true,false,true] padding 1
    checkLoop [true,true,true,false,false,true,true,false,true] padding 2

/-- One circuit consumes all query levels, leaving the masked inner reply
untouched. The branch count checks skipped components and later levels. -/
private def checkAddresses : IO Unit := do
  for depth in [0,1,8,64,65,80] do
    for free in [0,depth/2,depth] do
      for x in [0,1,2^64-1,2^64,2^127+37] do
        let slot := 5 % 2^(depth-free)
        let expected := (slot <<< free) ||| (x % 2^64) % 2^free
        let (_, out) ← runFrame (slotAddress 128 64 depth free slot) (fun i => x.testBit i.val) 0
        unless List.ofFn out == List.ofFn (fun i : Fin depth => expected.testBit i.val) do
          throw (.userError s!"query address at depth {depth}, {free} challenge bits")

  for q in [0,1,7] do
    let slots := fun i : Fin q => (i.val % 5, i.val)
    let input := fun (i : Fin q) (b : Fin 128) => (17+13*i.val).testBit b.val
    let (size,out) ← runFrame (slotAddresses q 128 64 8 slots) (fun (i,b) => input i b) 0
    unless size == 128*q + 2 do throw (.userError "address constants were duplicated")
    for i in List.finRange q do
      let (free,slot) := slots i
      let single := (slotAddress 128 64 8 free slot).run @Circuit.BoolGate.eval id (input i)
      unless out (i,.inl 0) && List.ofFn (fun j : Fin 8 => out (i,.inr j)) == List.ofFn single do
        throw (.userError s!"query order at {i.val}")

private def checkBatchSizes : IO Unit := do
  let block := fun (m : Nat) => Frame.delivered 4 (List.replicate m true ++ [false])
  let p : Circuit.Program Circuit.BoolGate (Frame.buffer 4) (Frame.buffer 4) := .ret (.id _)
  let cap := (Frame.withFields 0 p).run @Circuit.BoolGate.eval id (block 2)
  for c in [0,1] do
    for (r,s,t) in [(c,c,c),(c+1,c,c),(c,c+1,c),(c,c,c+1),(4,4,4)] do
      let pass := Frame.batchFits (n := 4) 2 c cap (block r) (block s) (block t)
      unless pass == (r == c && s == c && t == c) do
        throw (IO.userError s!"query counts {c} {r} {s} {t}")

private def checkQueries : IO Unit := do
  let empty : Message := [false,false,false]
  let tail := [true,false,true]
  let run := fun (xs : Message) (levels parts calls links : Nat) => do
    let n := xs.length + 1
    let k := n.log2 + 1
    let branches := (1 + parts) * (n + k) + levels + calls * (1 + 2*k) + links
    let (_, out) ← runFrame (Frame.queries 1 n) (Frame.delivered n xs) branches
    let got := (Frame.remaining out).map (Frame.contents n)
    let reference := Format.list (Format.queried (.paths Codec.bit 1))
    let expected := (reference.read xs).map Prod.snd
    unless got == expected do throw (.userError "query suffix")
  run [false] 0 0 0 0
  run ([true,false] ++ empty) 1 3 0 2
  run ([true,true,false] ++ empty ++ empty ++ tail) 2 6 0 4
  -- A single salt and one path, each containing one bit.
  run ([true,false,false] ++ [true,false,true,false,true] ++ [true,false,true,false,false] ++ tail) 1 3 2 2
  -- A short row suppresses both later components and the second level.
  run [true,true,false,true,false,true,false,true] 2 1 1 1
  run [true,false,false,false,true,false,true,false] 1 3 1 2

/-- One-bit fields and digests isolate framing from algebraic checks.
Truncate after each component and distinguish trailing zero from padding. -/
private def checkMaskedReply : IO Unit := do
  let reference := Format.maskedOpenings Format.bit (Format.queries Codec.bit 1) (Format.paths Codec.bit 1)
  let run := fun (xs : Message) (scans digits links children : Nat) => do
    let n := xs.length + 2
    let k := n.log2 + 1
    let branches := scans * n + digits * k + links + children * (1 + 2*k)
    let (_, out) ← runFrame (Frame.complete (Frame.maskedReply 1 1 n)) (Frame.delivered n xs) branches
    unless out 0 == (reference.codec.decode xs).isSome do
      throw (.userError s!"masked reply framing at length {xs.length}")
  let reply := [false,true,false,false,false,false]
  run [] 1 1 2 0
  run (reply.take 1) 1 1 3 0
  run (reply.take 2) 1 3 4 0
  run (reply.take 3) 1 5 5 0
  run (reply.take 4) 2 6 6 0
  run (reply.take 5) 3 7 6 0
  run reply 3 7 6 0
  run (reply ++ [false]) 3 7 6 0
  let pair := [true,false,true,false]
  let single := [true,false,true,false,true]
  let full := reply.take 3 ++ pair ++ single ++ single
  run full 3 7 6 2
  run full.dropLast 3 7 6 2

private def checkLists : IO Unit := do
  let twice : Codec Bool := ⟨fun b => [b,b], fun
    | [a,b] => if a == b then some a else none
    | _ => none⟩
  let pairs := Format.fixedList twice 2
  for xs in [[],[true],[false,true,false]] do
    let tail := [true,false]
    unless pairs.read (pairs.write xs ++ tail) == some (xs,tail) do
      throw (.userError "fixed list remainder")
  for m in [[true,false,true], [true,false,false,true], [true,true,false,true,true,false,true]] do
    unless (pairs.read m).isNone do throw (.userError "invalid fixed list")
  let empty := Format.fixedList (X := Unit) ⟨fun _ => [], fun _ => some ()⟩ 0
  unless empty.read [true,true,false,true] == some ([(),()], [true]) do
    throw (.userError "zero-width fields")
  let row := [fun i : Fin 128 => i.val % 3 == 0, fun i => i.val == 127]
  let encoded := Format.words.write row
  let some (got, rest) := Format.words.read (encoded ++ [false,true])
    | throw (.userError "missing row")
  unless Format.words.write got == encoded && rest == [false,true] &&
      (Format.words.read encoded.dropLast).isNone do throw (.userError "row framing")

private def checkBitPeer : IO Unit := do
  let t := Phase.append (.draw 1 Format.bit) (.send Format.bits)
  let m := Format.bits.write [true,false,true]
  let adjacent := Phase.append (.send Format.bits)
    (.append (.send Format.bit) (.append (.draw 0 (Format.vector Format.bit 0)) (.send Format.bit)))
  let stream := m ++ [false,true]
  unless replay adjacent ((), (), (fun i => Fin.elim0 i), ()) stream == some ([true,false,true],false,(),true) do
    throw (.userError "adjacent replies")
  for i in List.range stream.length do
    unless (replay adjacent ((), (), (fun i => Fin.elim0 i), ()) (stream.take i)).isNone do throw (.userError "truncated stream")
  let peer := fun (xs : Message) => Endpoint.recv verifier fun _ => Endpoint.sendAll verifier xs
  let read := fun limit => Frame.receiveChecked prover limit (fun n => Frame.complete (Frame.block n 1))
  -- The response to a variable-length frame depends on the live value.
  let echo : Endpoint Party Message Bool := .recv prover fun xs =>
    .send prover [xs != [false]] (.done true)
  for xs in [[false],m] do
    let sender := Endpoint.sendAll verifier xs >>= fun _ => Endpoint.recv verifier Endpoint.done
    let receiver := echo.readFrames (fun _ => read) [m.length]
    unless (Endpoint.connect prover verifier sender receiver).2 == some (xs == m, some [xs]) do
      throw (.userError "adaptive frame response")
  let receive := fun ts fs ds (p : Endpoint Party Bool Unit) =>
    (Endpoint.runAgainst verifier prover ((Phase.request ts ds).readFrames (fun _ r => r) fs) p).bind Prod.fst
  unless (receive [.draw 1] [] [] (.recv verifier fun _ => .done ())).isNone do
    throw (.userError "missing challenge")
  unless (receive [.send] [] [] (.send verifier true (.done ()))).isNone do
    throw (.userError "missing reader")
  -- Projected values stand in for coefficients. The final frame can
  -- contain any legal list, independently of the two projected values.
  let plan : List (Endpoint.Delivery Nat Bool) :=
    [⟨2,1,false⟩,⟨1,2,false⟩,⟨1,2,true⟩,⟨2,1,true⟩,⟨1,2,true⟩,⟨1,2,true⟩]
  let runs := Endpoint.receiveRuns 1 prover (fun b => [b]) (.done true) plan false
  let q := runs.readFrames (fun _ => read) [m.length,m.length]
  for xs in [[false],m] do
    let sender := Endpoint.recv verifier fun b =>
      Endpoint.sendAll verifier m >>= fun _ => Endpoint.recv verifier fun d =>
        Endpoint.sendAll verifier xs >>= fun _ => Endpoint.done (b,d)
    unless (Endpoint.connect prover verifier sender q).2 == some ((false,true),some [m,xs]) do
      throw (.userError "projected reply runs")
  let record := fun limit xs => receive t.turns [read limit] [[true]] (peer xs)
  for limit in [m.length - 1, m.length, m.length + 1] do
    for k in List.range (m.length + 2) do
      let got := record limit ((m ++ [false]).take k)
      let expected := if m.length ≤ min limit k then some [m] else none
      unless got == expected do throw (.userError s!"circuit reader at bit {k}, budget {limit}")
  let decode := fun c p =>
    (receive t.turns (readers t m.length) (t.draws (c,())) p).bind t.reply.all
  for k in List.range m.length do
    unless (decode true (peer (m.take k))).isNone do
      throw (.userError s!"accepted a truncated reply at bit {k}")
  let complete := decode true (peer (m ++ [false]))
  unless complete.map Prod.snd == some [true,false,true] do throw (.userError "trailing send")
  let wrong : Endpoint Party Bool Unit := .recv verifier fun _ => .send prover true (.done ())
  let early : Endpoint Party Bool Unit := .send verifier true (.done ())
  for p in [wrong,early] do
    unless (decode false p).isNone do throw (.userError "invalid bit peer")
  let empty := Phase.append (.draw 0 (Format.vector Format.bit 0)) (.send Format.bit)
  let got := receive empty.turns (readers empty 1) (empty.draws (Fin.elim0,())) (.send verifier true (.done ()))
  unless (got.bind empty.reply.all).map Prod.snd == some true do
    throw (.userError "zero-bit challenge blocked delivery")

open Endpoint in
-- A public receipt and a one-bit opening exercise framing only.
private def committedTest : IO Unit := do
  let decode : List Bool → Option (Nat → Bool)
    | [true,x] => some fun _ => x
    | _ => none
  let p : Endpoint Party Bool Unit := .recv verifier fun x => .send verifier x (.done ())
  let read := receiveFixed verifier decode 2
  let checked := checkCommittedChallenges verifier read 1
    (fun i m b w => i == 0 && m == b && w == [false]) (fun _ => p)
  for b in [false,true] do
    let v : Endpoint Party Bool Bool := .send prover b (.recv prover fun y => .done (y == b))
    for first in [false,true] do
      for receipt in [false,true] do
        for bad in [false,true] do
          let header := [first,receipt]
          let framed := commitChallenges prover header (fun _ => [bad]) v
          let ok := first && receipt == b && !bad
          unless (runAgainst verifier prover framed checked).any Prod.fst == ok &&
              incoming verifier prover framed checked == (if ok then [b] else []) do
            throw (.userError "invalid release after a receipt or an opening")
          for n in [:6] do
            let partialFrame := (header ++ [true,b,bad,false]).take n
            unless incoming verifier prover (sendAll prover partialFrame) checked == [] do
              throw (.userError "reply before the first complete request")
  IO.println "16 receipt and opening cases, 96 incomplete prefixes checked"

def main : IO Unit := do
  committedTest
  checkBitPeer
  checkLists
  checkLoops
  checkQueries
  checkAddresses
  checkBatchSizes
  checkMaskedReply
  checkFrames
  checkLengths (Format.list Format.bit)
  checkLengths Format.bits
  let t := Phase.append (.draw 1 Format.bit) (.send Format.bit)
  -- A whole message is a single symbol, even when its payload is empty.
  let slots := Phase.request t.turns [[([] : Message)]]
  let echo := Endpoint.answerTo verifier (fun _ ds => some ds) slots 0 []
  for d in [[],[false],[true,false,true]] do
    let q := Phase.request t.turns [d]
    unless (Endpoint.connect prover verifier echo q).1 == [(verifier,d),(prover,d)] do
      throw (.userError "delivery changed the challenge or lost an empty message")
  let stop := Endpoint.answerTo verifier (fun _ _ => none) slots 0 []
  unless (Endpoint.connect prover verifier stop (Phase.request t.turns [([] : Message)])).1 == [(verifier,[])] do
    throw (.userError "a refusal was delivered as an empty reply")
  for b in [true,false] do
    unless (t.exchange echo (b,())).map Prod.snd == some b do throw (IO.userError "echo")
  let early : Endpoint Party Message Unit := .send verifier [true] (.done ())
  let wrong : Endpoint Party Message Unit := .recv verifier fun m => .send prover m (.done ())
  let long : Endpoint Party Message Unit := .recv verifier fun m => .send verifier (m ++ m) (.done ())
  for peer in [early,wrong,long] do
    unless (t.exchange peer (true,())).isNone do throw (IO.userError "unexpected reply")
  let S : Constraints := ⟨14,11,by decide,fun _ => [],fun _ => [],0,[]⟩
  let bit : Codec Nat := ⟨fun n => [n != 0], fun m => m.head?.map Bool.toNat⟩
  checkSessionFormat S bit
  checkRequest "plain" (sessionPhase bit 1 bit 1 S) (zeroCoins S)
    (Network.request bit 1 S (zeroCoins S)) (Format.session bit 1 bit 1 S)
  checkRequest "masked" (maskedSessionPhase bit 1 bit 1 S) (zeroMaskedCoins S)
    (Network.maskedRequest bit 1 S (zeroMaskedCoins S)) (Format.maskedSession bit 1 bit 1 S)
