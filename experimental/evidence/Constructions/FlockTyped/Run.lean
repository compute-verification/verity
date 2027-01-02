import evidence.Constructions.FlockTyped.Arithmetic
import evidence.Constructions.FlockTyped.Hash
import constructions.FlockTyped.LinkProgram
import constructions.FlockTyped.FieldMessages
import constructions.FlockTyped.Replies
import constructions.FlockTyped.OpeningProgram
import constructions.FlockTyped.EncodingProgram
import constructions.Common.MerkleExchange
import Proofs.Constructions.FlockTyped.Example.Run
import constructions.FlockTyped.LincheckChecked
import constructions.FlockTyped.LincheckFold
import constructions.FlockTyped.ZerocheckSession
import constructions.FlockTyped.RingSwitchProgram
import verity.circuits.Serialization
import verity.circuits.Traversal
import verity.runtime.Circuit

/-! Exercise only the persisted program, including its call tags and both
projected endpoints. All values here are deterministic test inputs. -/
set_option autoImplicit false
namespace FlockTest
open Verity Verity.Circuit
open Constructions.FlockTyped hiding prover verifier
open Constructions.FlockTyped.Linear Constructions.FlockTyped.Arithmetic
open Flock (F128)
open Constructions.FlockTyped.Deployed (packing hmNode hmLeaf omega low pinned skip)

local instance : Zero F128 := ⟨F128.zero⟩

-- Refuse every field delivery once and resume from the returned endpoints.
def checkDeliveries {E : Type} [BEq E] {A : Nat → Type} (peers : ∀ l, Endpoint Nat E (A l))
    (expected : List (Nat × E)) : IO (A prover × A verifier × List (Nat × E)) := do
  let mut log := []
  let mut waiting := peers
  for (sender,value) in expected do
    let (refused,stopped) := Endpoint.executePrefix waiting [sender] (fun _ => false)
    unless refused.isEmpty do throw (.userError "refused delivery crossed")
    let some (e,next) := Endpoint.step? stopped sender | throw (.userError "failed to resume")
    unless e.src == sender && e.dst == (if sender == prover then verifier else prover) && e.value == value do
      throw (.userError "unexpected delivery")
    log := (e.src,e.value) :: log
    waiting := next
  let ([],some (a,b)) := Endpoint.connect prover verifier (waiting prover) (waiting verifier)
    | throw (.userError "phase endpoints did not finish")
  return (a,b,log.reverse)

open Constructions.Common in
/-- An additive tree isolates delivery order. The low address bit is the
parity of the received root. The high bit is private verifier input. -/
def checkAdaptive : IO Unit := do
  let choose : Word64.Code ((Merkle.Cap Word64.Limb 0).sum Word64.Limb) (Shape.axis 2) :=
    .let (Word64.literal _ 1) (.id _)
      (.let Word64.band (.ofFn (Sum.elim (fun _ => .inl (.inl (⟨0,by decide⟩,0))) (fun _ => .inr 0)))
        (.ret (.ofFn fun i => if i.val = 0 then .inr 0 else .inl (.inl (.inr 0)))))
  let make : Word64.Code (Merkle.Rows Word64.Limb 0 2) (Merkle.Rows Word64.Limb 0 2) := .ret (.id _)
  let p := Merkle.exchange (.ret (.id _)) Word64.plus (Word64.equal 1) make choose prover verifier
  let some code := reload p | throw (.userError "invalid tree exchange")
  let some net := code.project? some (Sum.elim (fun _ => prover) (fun _ => verifier)) (fun _ => verifier)
    | throw (.userError "tree exchange did not project")
  for offset in [0,1] do
    for high in [0,1] do
      let rows : Array UInt64 := #[10+offset,3,6,9]
      let root := 28+offset
      let index := offset.toNat + 2*high.toNat
      let input := Sum.elim (fun (i,_) => rows[i.val]!) (fun _ => high)
      let expect := [(prover,root),(verifier,offset),(verifier,high),(prover,rows[index]!),
        (prover,rows[index ^^^ 1]!),(prover,if high = 0 then 15 else 13+offset)]
      let output ← Hash.traced code input
      let peers := Program.endpoints net Word64.eval (· != 0) input
      let (_,v,_) ← checkDeliveries peers expect
      unless output (.inl 0) == rows[index]! && output (.inr 0) == 1 &&
          v ⟨.inl 0,rfl⟩ == rows[index]! && v ⟨.inr 0,rfl⟩ == 1 do
        throw (.userError "adaptive opening mismatch")
  IO.println "Four adaptive reads, 24 interruptions and resumptions passed."

def sentFields {E : Type} (log : List (Endpoint.Delivery Nat E)) :=
  log.map fun e => (e.src,e.value)

/-- Use the serialized matrix program for the first table and every fold.
An invalid program yields an empty table, which the IOP verifier rejects. -/
def encodeTable (lv : Level) (g : Nat → F128) : IOP.Codeword :=
  match loadArithmetic (E := F128) (Encoding.encode lv) [] with
  | .error _ => []
  | .ok (_,_,_,execute) =>
    match execute (Encoding.inputs omega lv g) with
    | .error _ => []
    | .ok y => List.ofFn (Encoding.readRow packing.bit lv y)

def replay {E : Type} [Zero E] [Add E] [Mul E] [BEq E] {α : Type} {I O : Shape} (src : Arithmetic.Circuit I O) (x : I.Pos → E) (want : O.Pos → E)
    (tags : List Nat) (use : Arithmetic.Circuit I O → IO α) : IO α :=
  persisted src tags fun p execute => do
    let y ← execute x
    unless List.ofFn (y ∘ O.order.name) == List.ofFn (want ∘ O.order.name) do
      throw (.userError "output mismatch")
    use p

def calls (n : Nat) := (List.replicate n [prover,verifier,prover]).flatten

def check (n : Nat) (connect : Bool) : IO Unit := do
  let output := (Tables 64).sum Scalar
  let c := fun i : Nat => F128.mk (i+7).toUInt64 19
  let z := fun i : Nat => F128.mk (i*i+3).toUInt64 (i+2).toUInt64
  let claim : F128 := ⟨29,11⟩
  let r := fun i : Fin n => F128.mk (31+i.val).toUInt64 13
  let x := Linear.input n c z claim r
  let (messages,resultRow) := lincheckTables r c z
  let y := lincheckRounds r claim messages
  let want : output.Pos → F128 := Sum.elim
    (Sum.elim (fun i => lincheckFold n r c i.val) resultRow) (fun _ => y)
  replay (Linear.rounds n) x want (calls n) fun p => do
    let some net := p.project? some (source n) target | throw (.userError "placement failed")
    unless connect do return
    let peers := Program.endpoints net Arithmetic.eval (fun _ => false) x
    let (a,b,_) ← checkDeliveries peers (sentFields (conversation _ r messages))
    unless b ⟨.inr 0,rfl⟩ == y &&
        (List.ofFn (Tables 64).order.name).all (fun i => a ⟨.inl i,rfl⟩ == want (.inl i)) do
      throw (.userError "projected outputs differ")
    IO.println s!"rounds={n}, delivery prefixes passed"

-- A sparse 128-column, two-block instance. Column 3 occurs twice, and
-- column 0 is both a matrix entry and the pin.
def instanceS : Constraints :=
  ⟨7,1,by decide,fun i => if i.val == 0 then [0,3,3] else [],
    fun i => if i.val == 65 then [4,127] else [],0,[]⟩

def nodes (i : Fin 64) := Flock.phi8 i.val

-- Independent quadratic evaluation, including challenges at the nodes.
def directWeights (scale x : F128) (i : Fin 64) :=
  (List.finRange 64).foldl (fun t j => if i == j then t else t * (x + nodes j)) scale

-- Verifier-only replay. The supplied weights exercise the interface, with
-- no security claim about this small instance or its challenge choices.
def checkVerifier : IO Unit := do
  let S := instanceS
  let skip : SkipDomain F128 := ⟨nodes,fun x i => x + nodes i,fun x i => x * nodes i⟩
  let cz : ZerocheckCoins F128 S := ⟨fun _ => 0,⟨7,2⟩,fun i => ⟨5,i.val.toUInt64⟩⟩
  let cl : LincheckCoins F128 S := ⟨⟨3,1⟩,0,⟨7,4⟩,fun _ => ⟨23,5⟩⟩
  let lagrange := skip.other
  let fold := foldedRow lagrange S
  let zero : ZerocheckResponse F128 S := ⟨fun _ => 0,fun _ => 0,fun _ => (0,0),0,0⟩
  let empty : LincheckResponse F128 S := ⟨fun _ => (0,0),fun _ => 0⟩
  let test (z : ZerocheckResponse F128 S) (l : LincheckResponse F128 S) : IO (Bool × Bool) := do
    let (ev,p) := checkZerocheck skip pinned S z cz
    let (ab,[(lhs,rhs)]) := checkLincheck lagrange S ev l cl fold
      | throw (.userError "wrong equation count")
    let want := Sum.elim (pair p.claim (p.a*p.b)) (Sum.elim (pair lhs rhs) (pair ab.value ev.c))
    let x := Plain.inputs lagrange skip pinned S z l cz cl (Plain.coefficients S cz cl fold)
    replay (Plain.sumchecks S) x want [] (fun _ => pure ())
    return (p.claim == p.a*p.b, lhs == rhs)
  unless (← test zero empty) == (true,true) do throw (.userError "zero equations failed")
  unless (← test {zero with b := 1} empty) == (true,false) do throw (.userError "changed b passed")
  let z := {zero with a := 1, b := 1}
  unless !(← test z empty).1 do throw (.userError "changed product passed")
  let _ ← test {z with rowAB := nodes, rowC := nodes ∘ Fin.rev, rounds := fun _ => (1,1)}
    ⟨fun _ => (⟨3,4⟩,⟨5,6⟩),nodes⟩
  IO.println "Both sumcheck equations and both outgoing values matched on four transcripts."

def duplex {E : Type} [Zero E] [Add E] [Mul E] [BEq E] [Inhabited E] {I O : Shape} (src : Arithmetic.Circuit I O) (x : I.Pos → E) (want : O.Pos → E)
    (tags : List Nat) (input : I.Pos → Nat) (output : O.Pos → Nat) (expected : List (Nat × E)) :
    IO ((O.Pos → E) × List (Nat × E)) := do
  replay src x want tags fun p => do
    let some net := p.project? some input output | throw (.userError "phase did not project")
    let peers := Program.endpoints net Arithmetic.eval (fun _ => false) x
    let (a,b,log) ← checkDeliveries peers expected
    let y (i : O.Pos) :=
      if h : output i = prover then a ⟨i,h⟩ else
      if h : output i = verifier then b ⟨i,h⟩ else panic! "unknown party"
    let ports := O.order
    let t := Vector.ofFn (y ∘ ports.name)
    unless t.toList == List.ofFn (want ∘ ports.name) do throw (.userError "phase peer outputs differ")
    IO.println s!"{expected.length} deliveries, every refusal and resumption passed"
    (← IO.getStdout).flush
    return ((fun i => t[ports.index i]),log)

/-- Each uninterrupted run of prover fields is one frame. Keep the
challenge boundaries from the actual log when parsing the replies. -/
def received {R : Type} (format : Format F128 → Format R Rounds.Message)
    (log : List (Nat × F128)) : IO R := do
  let field := Format.word.map packing.pack packing.bit
  let ms := (log.splitBy fun a b => a.1 == b.1).filterMap fun run => do
    guard ((← run.head?).1 == prover)
    return run.flatMap fun (_,x) => field.write x
  let some r := Replies.all (format field).parse ms | throw (.userError "malformed projected reply")
  return r

local notation "scale" => Flock.den6Inv

def checkLinear (S : Constraints) (z : Table S) (pe ve : Evaluations F128 F128 S)
    (ch : LincheckCoins F128 S) : IO (LincheckResponse F128 S × Claim F128 F128 S × Claim F128 F128 S × Equation F128) := do
  let lagrange := directWeights scale
  let (pc,msg) := lincheck lagrange S z pe ch
  let (vc,[(lhs,rhs)]) := checkLincheck lagrange S ve msg ch
    | throw (.userError "wrong equation count")
  let want : Final.Pos → F128 :=
    Sum.elim (Sum.elim (scalar pc.value) pc.skip)
      (Sum.elim (Sum.elim (scalar vc.value) vc.skip) (pair lhs rhs))
  let coeff ← persisted (E := F128) (foldMatrix S) [] fun _ execute => do
    let got ← execute (foldInputs S lagrange ve.z ve.ρ ch.α ch.β ch.rounds)
    let row := Vector.ofFn got
    unless row == foldedRow lagrange S ve.z ve.ρ ch.α ch.β ch.rounds do
      throw (.userError "folded verifier coefficients differ")
    return row
  let tables := tabulate nodes scale S pe ve ch (fun _ _ _ _ _ => coeff)
  let x := inputsFor nodes scale S ve z ch tables
  let expected := sentFields (Linear.transcript (S.kLog-6) ch.rounds msg.rounds msg.row ch.α ch.β ch.last)
  let (y,log) ← duplex (checked S) x want ([prover,verifier] ++ calls (S.kLog-6) ++ [verifier,prover])
    (sessionSource _) sessionTarget expected
  let reply ← received (Format.lincheck · S) log
  return (reply,claimOf S ch pe (y ∘ Sum.inl), claimOf S ch ve (y ∘ Sum.inr ∘ Sum.inl),
    Plain.sides (y ∘ Sum.inr ∘ Sum.inr))

def checkPhase : IO Unit := do
  let S := instanceS
  let z : Table S := fun o c => (o.val + c.val) % 3 == 1
  let pe : Evaluations F128 F128 S :=
    ⟨⟨7,11⟩,fun i => ⟨13,i.val.toUInt64⟩,fun _ => 0,⟨21,0⟩,⟨9,10⟩,0⟩
  let ve := {pe with a := ⟨19,3⟩, z := ⟨9,7⟩}
  let _ ← checkLinear S z pe ve ⟨⟨3,1⟩,⟨11,0⟩,⟨27,13⟩,fun _ => ⟨23,5⟩⟩

def sampleTables (S : Constraints) (z : Table S) : IO ((Zerocheck.Samples (S.m-6)).Pos → F128) := do
  let n := S.m-6
  let samples ← persisted (E := F128) (Zerocheck.sample n) [] fun _ execute =>
    Vector.ofFnM fun i : Fin 64 => execute (Zerocheck.sampleInput nodes scale skip S z i)
  return fun (i,j) => samples[i] j

def checkZero (S : Constraints) (z : Table S)
    (samples : (Zerocheck.Samples (S.m-6)).Pos → F128) (ch : ZerocheckCoins F128 S) :
    IO (ZerocheckResponse F128 S × Evaluations F128 F128 S × Evaluations F128 F128 S × Product F128) := do
  let n := S.m-6
  let (pe,m) := zerocheck (directWeights scale) skip pinned S z ch
  let (ve,v) := checkZerocheck skip pinned S m ch
  let x := Zerocheck.inputsFor nodes scale skip pinned S z ch samples
  let want : (Zerocheck.Endpoints n).Pos → F128 :=
    Sum.elim (Sum.elim (scalar pe.z) (Sum.elim pe.ρ (Sum.elim pe.outer
      (Sum.elim (pair pe.a pe.b) (scalar pe.c))))) (Sum.elim (pair v.a v.b) (pair v.claim ve.c))
  let tags := [prover,prover,verifier,prover,prover,prover,prover] ++
    (List.replicate n [prover,verifier,prover,prover]).flatten ++ [verifier,prover,prover]
  let expected := sentFields (Network.zeroLog S m ch)
  let (y,log) ← duplex (Zerocheck.session n) x want tags (Zerocheck.source n) (Zerocheck.target n) expected
  let reply ← received (Format.zerocheck · S) log
  return (reply,Zerocheck.proverResult S y,Zerocheck.verifierResult pinned S ch y)

def checkSwitch (S : Constraints) (z : Table S) (pc vc : Fin S.claims → Claim F128 F128 S)
    (ch : RingSwitchCoins F128 S) : IO (Batched F128 F128 S × RingSwitchResponse F128 S) := do
  let (out,m) := ringSwitch packing S z pc ch
  let (batch,checks) := checkRingSwitch packing S vc m ch
  let want : (Switch.Output S.claims).Pos → F128 := Sum.elim (fun (i,j) =>
    Sum.elim (Sum.elim (m.slices i) (ch.points i))
      (Sum.elim (m.slices i) (scalar (switchEquation (vc i) (m.slices i)).1)) j) ch.batch
  let expected := sentFields (Network.switchLog S m ch)
  let d := 2^(S.m-7)
  let (y,log) ← duplex (Switch.exchange S.claims d) (Switch.inputs S z pc vc ch) want
    (calls S.claims ++ [prover]) (Switch.source _ _) (Switch.target _) expected
  let issued := Switch.issued S y
  let sent : Batched F128 F128 S :=
    ⟨switchTotal packing S (Switch.sent S y) issued, switchBasis packing S pc issued⟩
  let reply ← received (Format.ringSwitch · S) log
  let received := Switch.received S y
  unless Switch.equations S vc y == checks && checks.all (fun (a,b) => a == b) &&
      sent.total == out.total && sent.basis == out.basis &&
      switchTotal packing S received ch == batch.total && switchBasis packing S vc ch == batch.basis &&
      batch.basis == sent.basis && batch.total == sent.total do
    throw (.userError "ring switch disagrees")
  return (sent,reply)

-- Exercise both grids, including both kinds of node and an off-grid challenge.
def checkInterpolation : IO Unit := do
  persisted (E := F128) (interpolate 64) [] fun _ small =>
    persisted (E := F128) (interpolate 128) [] fun _ large => do
      for z in [nodes 3, skip.nodes 61, (⟨5,17⟩ : F128)] do
        let row ← small (Sum.elim (scalar z) (basis nodes Flock.den6Inv 1))
        let other ← small (Sum.elim (scalar z) (basis skip.nodes Flock.den6Inv 1))
        let both ← large (Sum.elim (scalar z) (basis (n := 128) (fun i => Flock.phi8 i.val) Flock.den7Inv 1))
        unless Array.ofFn row == Flock.skipWeights z &&
            Array.ofFn other == Flock.lagrange Flock.nodesL Flock.den6Inv z &&
            (Array.ofFn both).extract 64 128 == Flock.combWeights z do
          throw (.userError "interpolation differs from the deployed verifier")
  IO.println "All three weight rows agreed on both grids and off-grid."

def checkFront : IO Unit := do
  checkInterpolation
  -- Cross the seven pinned coordinates without materializing a 2^14-bit witness.
  let fresh : Fin 1 → F128 := fun _ => ⟨91,2⟩
  let _ ← duplex (Program.annotate prover (Zerocheck.outer 8)) (Sum.elim pinned fresh)
    (outerPoint (m := 14) pinned fresh) [prover]
    (owners (A := .axis 7) (B := .axis 1)) (fun _ => prover) [(verifier,fresh 0)]
  -- A and B are distinct, column 3 cancels and each block has its pin set.
  let S : Constraints := ⟨7,1,by decide,
    fun i => if i.val == 0 then [0,3,3] else if i.val == 4 || i.val == 65 then [i] else [],
    fun i => if [0,4,9,65].contains i.val then [0] else [],0,[]⟩
  let z : Table S := fun o i => i.val == 0 || i.val == (if o.val == 0 then 4 else 65)
  let (_,pe,ve,v) ← checkZero S z (← sampleTables S z) ⟨fun _ => 0,⟨7,2⟩,fun i => ⟨5,i.val.toUInt64⟩⟩
  unless v.claim == v.a * v.b do throw (.userError "zerocheck equation failed")
  let (_,pa,va,l,r) ← checkLinear S z pe ve ⟨⟨3,1⟩,⟨11,0⟩,⟨27,13⟩,fun _ => ⟨23,5⟩⟩
  unless l == r do throw (.userError "linear equation failed")
  let claims := fun a (ev : Evaluations F128 F128 S) => gather a (ev.cClaim (directWeights scale)) Fin.elim0
  let _ ← checkSwitch S z (claims pa pe) (claims va ve)
    ⟨fun i j => ⟨i.val.toUInt64+19,j.val.toUInt64+3⟩,fun i => ⟨47,i.val.toUInt64+7⟩⟩
  IO.println "Both sumchecks and ring switch agree through the opening claim."

-- A small schedule with a real inter-level split. The 16 packed words
-- fold once, split into 16 words, then fold four times to one wide word.
def levels : List Level := [⟨1,5,3,1⟩,⟨2,3,0,4⟩]

def saltWidth := 8 * Flock.MerkleScheme.hm96Sha512.saltBytes
def constraints : Constraints :=
  let publicWord : Region 8 3 :=
    ⟨(List.finRange 7).map (Fin.castSucc ·),128,fun o i => i.val == o.val % 2,by decide,by decide⟩
  let active := fun i : Fin 256 => [0,4,65,128,129].contains i.val
  ⟨8,3,by decide,fun i => if i.val == 0 then [0,3,3] else if active i then [i] else [],
    fun i => if active i then [0] else [],0,[publicWord]⟩

local instance : BEq (Wide F128) := ⟨fun a b => a.c0 == b.c0 && a.c1 == b.c1⟩
local instance : Inhabited (Wide F128) := ⟨0⟩

def projectedSample (g : Nat → F128) (point : List F128) : IO ((Nat → Wide F128) × F128) := do
  let value := (sample g point).2
  let (out,_) ← duplex (Lanes.evaluateAt point.length) (Lanes.sampleInputs g point)
    (Sum.elim (scalar value) (fun i => eqList point i.val)) [prover]
    (Sum.elim (fun _ => verifier) (fun _ => prover)) (Sum.elim (fun _ => verifier) (fun _ => prover))
    ((point.map fun a => (verifier,a)) ++ [(prover,value)])
  return Lanes.sampled out

-- Each round reads its incoming claim more than once. Without sharing,
-- even this short scan would repeatedly evaluate the whole prefix.
def checkSharing : IO Unit := do
  for n in [0,1,3,6] do
    let fold := Example.wideCoins 3 n
    let alpha := Example.coins 4 n
    let row := omega 13
    let valueAt := fun k => (List.range k).foldl (fun y j => y*y + alpha.getD j 0*y) row
    let _ ← replay (.scan n Subspace.step) (Subspace.inputs n alpha 0 row Inv.inv)
      (Sum.elim (scalar (valueAt n)) fun (j,_) => valueAt j.val * (alpha.getD j.val 0)⁻¹) []
      (fun _ => pure ())
    let cols := weightTable fold
    let rows := weightTable alpha
    let table := Example.coins 11 (2^n)
    let g := fun i => table.getD i 0
    let (weights,_) ← projectedSample g alpha
    for i in List.range (2^n + 3) do
      unless cols i == eqList fold i && rows i == eqList alpha i && weights i == Wide.ofE (rows i) do
        throw (.userError "equality weight differs")
  for n in [0,1,4] do
    let some p := reload (Program.scan n accumulateProduct)
      | throw (.userError "product failed to load")
    let xs := Example.coins 3 n
    let out := run p (Sum.elim (scalar 1) fun (i,_) => xs.getD i.val 0)
    unless out (.inl 0) == xs.foldl (· * ·) 1 do
      throw (.userError "product disagrees")
  -- Include repeated addresses, empty queries and more addresses than
  -- distinct equality weights. Check the memo fallback past the last column.
  for pos in [[],[3],[2,1,2],[7,0,1,0,6]] do
    let lv : Level := ⟨1,pos.length,2,1⟩
    let alpha := Example.coins 4 2
    let actual := consistencyTable omega lv pos alpha
    let expected := consistency omega lv pos alpha
    for i in List.range (actual.size+2) do
      unless actual.fn i == expected i do throw (.userError "consistency weight disagrees")
    let x := fun i : Fin pos.length => eqList alpha i.val
    let y := fun i : Fin pos.length => xhat omega (svTable omega (lv.cols+1)) lv.cols (pos.get i) 1
    replay (innerProduct pos.length) (Sum.elim x y) (scalar (expected 2).c0) [] (fun _ => pure ())
  let rs := Example.wideCoins 3 64
  let ms := (Example.wideCoins 4 64).zip (Example.wideCoins 5 64)
  let start : Wide F128 × Said F128 := (0,0,0)
  let some p := reload Lanes.step | throw (.userError "lane update failed to load")
  unless Lanes.move p start ms rs == lanes start ms rs do
    throw (.userError "repeated lane update disagrees")
  for n in [0,1,7,64] do
    let xs := (rs.take n).zip (Example.coins 9 n)
    let some sum := reload (Program.scan xs.length Lanes.addScaled)
      | throw (.userError "weighted sum failed to load")
    let expected := xs.foldl (fun a x => a + x.1 * x.2) (0 : Wide F128)
    let out := run sum (Sum.elim (Lanes.coords 0) fun (i,j) => Lanes.inputsScaled (xs.get i) j)
    unless out (.inl (.inl 0)) == expected.c0 && out (.inl (.inr 0)) == expected.c1 do
      throw (.userError "weighted sum disagrees")
  IO.println "64 shared lane updates and four weighted sums matched."

def sendCoefficients (f : Front F128) : IO (Said F128) := do
  let expected := f.message
  let (y,_) ← duplex (Lanes.send (f.size/2)) (Lanes.inputs (S := Pair) f (Lanes.coefficients (0,0)))
    (Lanes.coefficients expected) [prover] (fun _ => prover) (fun _ => verifier)
    [(prover,expected.1),(prover,expected.2)]
  return (y (.inl 0),y (.inr 0))

def receiveChallenge (r : Wide F128) (f : Front F128) : IO (Front F128) := do
  let half := f.halve r
  let h := f.size / 2
  let want : (Shape.batch h Scalar Pair).Pos → Wide F128 :=
    Sum.elim (scalar r) fun (i,k) => pair (half.word i.val) (half.weight i.val) k
  let (y,_) ← duplex (Lanes.receive h) (Lanes.inputs (S := Scalar) f (scalar r))
    want [prover] (Sum.elim (fun _ => verifier) (fun _ => prover)) (fun _ => prover) [(verifier,r)]
  return Lanes.received r f y

/-- Consume the actual folded tables, including across level boundaries.
The IOP uses no digests, salts or authentication paths. -/
def checkOpening (S : Constraints) (table : Memo F128)
    (b : Batched F128 F128 S) (c : OpeningCoins F128) : IO (OpeningResponse IOP.Row F128) :=
  IOP.openTableM omega low receiveChallenge sendCoefficients projectedSample encodeTable levels S table b c

def projected (S : Constraints) (z : Table S) (table : Memo F128)
    (samples : Option ((Zerocheck.Samples (S.m-6)).Pos → F128))
    (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (c : RepetitionCoins F128 S) :
    IO (RepetitionResponse IOP.Row F128 F128 S) := do
  let (batch,zr,lr,sr) ← match samples with
    | none =>
      let ((b,_),zr,lr,sr) := honestFront (directWeights scale) skip pinned packing S z links c
      pure (b,zr,lr,sr)
    | some samples => do
      let (zr,pe,ve,v) ← checkZero S z samples c.zerocheck
      unless v.claim == v.a * v.b do throw (.userError "zerocheck equation failed")
      let (lr,pa,va,l,r) ← checkLinear S z pe ve c.lincheck
      unless l == r do throw (.userError "linear equation failed")
      let claims := fun a (ev : Evaluations F128 F128 S) => gather a (ev.cClaim (directWeights scale)) links
      let (batch,sr) ← checkSwitch S z (claims pa pe) (claims va ve) c.ringSwitch
      pure (batch,zr,lr,sr)
  return ⟨zr,lr,sr,← checkOpening S table batch c.opening⟩

/-- Exercise the shared table interface independently of the Flock layout. -/
def checkBatches : IO Unit := do
  let node := fun (l r : Nat) => 17 * l + r
  let leaf := fun (r s : Nat) => 10 * r + s
  for k in [0,1,2] do
    let (cap,send) := Constructions.Common.Merkle.compile node leaf k [1,2,3,4] [5,6,7,8]
    let test := Constructions.Common.Merkle.authenticate node leaf 2 k cap
    let is := [3,0,3,1]
    let answers := send is
    let (_,s,p) :: rest := answers | throw (.userError "empty batch")
    unless test is answers == some [4,1,4,2] && test [] [] == some [] &&
        (test is rest).isNone && (test is ((9,s,p) :: rest)).isNone &&
        (test is ((4,s,0 :: p) :: rest)).isNone && (test [4] (send [4])).isNone do
      throw (.userError s!"batch verification at depth {k}")

def checkPlain (skipFront runHash lanesOnly : Bool) : IO Unit := do
  let S := constraints
  let z : Table S := fun o i =>
    i.val == 0 || i.val == (if o.val == 0 then 4 else 65) || i.val == 128 + o.val % 2
  let w : Witness S := ⟨z,Example.tape levels saltWidth⟩
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack w)
  let initial := encodeTable (levels.getD 0 noLevel) table.fn
  let samples ← if skipFront then pure none else some <$> sampleTables S z
  let c := Example.sessionCoins S levels
  let links ← Vector.ofFnM fun i : Fin (2 * S.regions.length) => do
    let R := S.regions.get ⟨i.val / 2, by omega⟩
    let r := c.points ⟨i.val % 2, by omega⟩
    persisted (E := F128) (Link.region S R) [] fun _ execute => do
      let got := Link.read S (← execute (Link.ports r))
      let expected := link S c.points i
      unless got.value == expected.value && List.ofFn got.skip == List.ofFn expected.skip &&
          List.ofFn got.point == List.ofFn expected.point do
        throw (.userError "public region claim differs")
      return got
  let links := fun i => links[i]
  let first ← projected S z table samples links c.first
  let second ← projected S z table samples links c.second
  -- The ordinary prover is solely a comparison, never the source of a reply.
  let ref := IOP.prove (directWeights scale) skip pinned packing omega low S z c levels
  let same := fun (x y : IOP.Codeword) => x.map Hash.bytes == y.map Hash.bytes
  let sameOpening := fun (x y : OpeningResponse IOP.Row F128) =>
    x.value == y.value && x.first == y.first && x.last == y.last && x.word == y.word &&
    x.folds.length == y.folds.length && (x.folds.zip y.folds).all fun (u,v) =>
      same u.cap v.cap && u.rounds == v.rounds && u.samples == v.samples && u.batch == v.batch
  unless same initial ref.initial && sameOpening first.opening ref.first.opening &&
      sameOpening second.opening ref.second.opening do throw (.userError "IOP opening mismatch")
  if lanesOnly then
    return ← IO.println "Both projected openings agree with the reference prover."
  let transcript : IOP.Transcript F128 S := ⟨initial,first,second⟩
  let ideal := fun t => IOP.accepts (directWeights scale) skip pinned packing omega low S t c levels
  let authenticated := IOP.authenticated hmNode hmLeaf saltWidth levels w.tape
  unless ideal transcript &&
      IOP.accepts (directWeights scale) skip pinned packing omega low S transcript c levels authenticated do
    throw (.userError "direct or authenticated reads failed")
  if ideal {transcript with initial := transcript.initial.tail} ||
      ideal {transcript with initial := transcript.initial.map (fun _ => [])} then
    throw (.userError "invalid oracle dimensions accepted")
  let compiled := IOP.compile hmNode hmLeaf saltWidth low w.tape c transcript levels
  let m ← if runHash then do
      Hash.vectors
      Hash.session low saltWidth levels w.tape c transcript
    else pure compiled
  let ⟨cap,a,b,left,right⟩ := m
  let verdict := fun msg => Plain.replay (directWeights scale) skip pinned packing omega hmNode hmLeaf saltWidth low S msg c levels
  unless verdict m do throw (.userError "projected plain session failed")
  unless cap == compiled.root && a.opening.folds.map (·.cap) == compiled.first.opening.folds.map (·.cap) &&
      b.opening.folds.map (·.cap) == compiled.second.opening.folds.map (·.cap) &&
      Hash.sameAnswers left compiled.openings.1 && Hash.sameAnswers right compiled.openings.2 &&
      verdict compiled do throw (.userError "compiled openings differ")
  IO.println "Replayed both repetitions from the IOP tables and delivered replies."
  let o :: os := right | throw (.userError "missing answers")
  let (s :: path) :: ps := o.paths | throw (.userError "missing authentication path")
  let salt :: salts := o.salts | throw (.userError "missing salt")
  let replace := fun q => {m with openings := (left,q :: os)}
  let mutations := [
    ("cap", {m with root := cap.tail}),
    ("sibling", replace {o with paths := (hmNode s s :: path) :: ps}),
    ("changed salt", replace {o with salts := (salt.map (!·)) :: salts}),
    ("changed claim", {m with second := {b with opening := {b.opening with value := b.opening.value + 1}}}),
    ("missing lane", {m with second := {b with opening := {b.opening with last := b.opening.last.tail}}}),
    ("short path", replace {o with paths := path :: ps}),
    ("salt", replace {o with salts := salt.tail :: salts}),
    ("missing level", {m with openings := (left,os)}),
    ("last word", {m with first := {a with opening := {a.opening with word := a.opening.word.map (· + 1)}}})]
  for (label,msg) in mutations do
    if verdict msg then throw (.userError s!"{label} mutation did not reject")
  IO.println s!"Plain session accepted, both repetitions opened, {mutations.length} mutations rejected."

end FlockTest

def main (args : List String) : IO Unit := do
  FlockTest.checkBatches
  FlockTest.checkAdaptive
  if args.contains "--queries" then return
  if args.contains "--interpolation" then return ← FlockTest.checkInterpolation
  FlockTest.checkSharing
  if args.contains "--full" then
    let ok ← Constructions.FlockTyped.Example.run 22 FlockTest.saltWidth
    unless ok do throw (.userError "full plain session failed")
    return ← IO.println "Full plain session and replay accepted."
  if args.contains "--plain" || args.contains "--opening" || args.contains "--hash" || args.contains "--lanes" then
    return ← FlockTest.checkPlain (!args.contains "--plain") (!args.contains "--opening") (args.contains "--lanes")
  if args.contains "--front" then return ← FlockTest.checkFront
  FlockTest.checkVerifier
  for n in [0,1,2] do FlockTest.check n (n < 2 || args.contains "--extended")
  if args.contains "--extended" then FlockTest.checkPhase
