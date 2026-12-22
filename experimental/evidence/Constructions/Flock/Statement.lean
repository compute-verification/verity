import Flock.Statement
import Commitments.Hm96
import security.Definitions.Protocols.Circuit
import verity.protocols.Encoding
import security.Definitions.Protocols.Layout

/-! The circuit statement of one Flock table. The circuit is the unit
    netlist the verifier set the table up from, repeated for every instance
    of the population. The claimed gates are those of the table's instances.
    The ports are its public row commitments, in the order of the table.
    In a chain, instances 2j and 2j+1 are the two children of stage-one
    block j: the second reads the first's output where its first port
    would be, so the two statements list one port there.
    SHA-512, HM96 and the padding of the table are not gates of this circuit.
    They are part of how Flock checks the commitments. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open Verity.Security

/-- A row of Flock's netlist computes the product of two parities. -/
inductive Op : Nat → Type where
  | one : Op 0
  | product (a b : Nat) : Op (a+b)

private def parity (n : Nat) (x : Nat → Bool) : Bool := n.fold (fun i _ acc => acc ^^ x i) false

def Op.eval : ∀ {n : Nat}, Op n → Bits n → Bool
  | _, .one, _ => true
  | _, .product a b, x =>
    let read := fun i => if h : i < a+b then x ⟨i,h⟩ else false
    parity a read && parity b fun i => read (a+i)

/-- An operation over earlier gates. A row that names a later gate has no
    place in a circuit description. `Wiring.ordered` reports such a row. -/
def apply (g : Nat) (a b : List Nat) : Gate Op g :=
  if h : ∀ s ∈ a ++ b, s < g then
    .apply (.product a.length b.length) fun i =>
      ⟨(a++b)[i.val]'(by simp [List.length_append]),h _ (List.getElem_mem _)⟩
  else .input

/-- The netlist of one instance. It has a constant, `inputs` input bits,
    then `units` copies of `rows`. A row reads the constant, an input bit of
    the instance or an earlier row of its own unit. -/
structure Wiring where
  inputs : Nat
  units : Nat
  rows : Nat
  /-- by unit and row, the two parities as positions within the instance.
      Position 0 is the constant. Position 1 is the first input bit. None
      is a column the proof leaves free: an input of the unit that reads
      no port. -/
  row : Nat → Nat → Option (List Nat × List Nat)
  /-- positions 1 to `first` are the first port -/
  first : Nat := 0
  /-- the positions of the output, in the order of its port -/
  out : Array Nat := #[]
  /-- instance 2j+1 has no first port of its own: where its rows would read
      it, they read the output of instance 2j -/
  chained : Bool := false

namespace Wiring
variable (w : Wiring)
def stride : Nat := 1 + w.inputs + w.units*w.rows

def fed (h : Nat) : Bool := w.chained && h % 2 == 1

/-- The first gate of instance h. A fed instance is shorter by its first port. -/
def base (h : Nat) : Nat := h*w.stride - (if w.chained then (h/2)*w.first else 0)

/-- A position within instance h as a gate of the whole circuit. -/
def place (h i : Nat) : Nat :=
  if w.fed h && i != 0 then
    if i ≤ w.first then w.base (h-1) + w.out.getD (i-1) 0 else w.base h + (i - w.first)
  else w.base h + i

/-- The instance of a gate and its position there. -/
def locate (g : Nat) : Nat × Nat :=
  if w.chained then
    let period := 2*w.stride - w.first
    let r := g % period
    if r < w.stride then (2*(g/period),r)
    else (2*(g/period)+1,if r == w.stride then 0 else r - w.stride + w.first)
  else (g / w.stride,g % w.stride)

/-- The row at a position past the inputs. -/
def at_ (i : Nat) : Option (List Nat × List Nat) := w.row ((i-1-w.inputs) / w.rows) ((i-1-w.inputs) % w.rows)

/-- A free column. It belongs to no statement: nothing commits to it. -/
def free (i : Nat) : Bool := w.inputs < i && (w.at_ i).isNone

/-- Without a chain, instance h is `stride` gates from `h*stride`. -/
theorem place_plain (plain : w.chained = false) (h i : Nat) : w.place h i = h*w.stride + i := by
  simp [place, fed, base, plain]

theorem locate_plain (plain : w.chained = false) (g : Nat) : w.locate g = (g / w.stride,g % w.stride) := by
  simp [locate, plain]

def circuit (n : Nat) : CircuitDescription Op where
  size := w.base n
  gate g :=
    let (h,i) := w.locate g.val
    if i = 0 then .apply .one Fin.elim0
    else if i ≤ w.inputs then .input
    else match w.at_ i with
      | none => .input
      | some (a,b) => apply g.val (a.map (w.place h)) (b.map (w.place h))
  outputCount := 0
  output := Fin.elim0

/-- Every row reads only earlier positions, so no computed row became an input. -/
def ordered : Bool :=
  (List.range w.units).all fun u => (List.range w.rows).all fun r =>
    (w.row u r).all fun (a,b) => (a++b).all (· < 1 + w.inputs + u*w.rows + r)

/-- The gates of the selected instances, but for their free columns. -/
def claimed (ids : List Nat) (g : Nat) : Bool := ids.contains (w.locate g).1 && !w.free (w.locate g).2

end Wiring

/-- The committed value of a row, as 128 bytes. The domain and the row's
    length in 16-bit words are hashed with it. The key is Flock's constant. -/
def rowBytes {n : Nat} (value : Bits n) (salt : Bits 1536) : ByteArray :=
  let tag := _root_.Flock.Hm96.pad ("verity/sha512-row/v1".toUTF8.push 0 ++ ByteArray.mk #[1,16] ++
    _root_.Flock.be32 (n/16).toUInt32) 128
  _root_.Flock.Hm96.Default512.commitString (_root_.Flock.Sha512.hash (tag ++ bytesOfBits value)) (bytesOfBits salt)

/-- Bit i of a byte string, least significant bit of each byte first. Zero past its end. -/
def bitAt (b : ByteArray) (i : Nat) : Bool := (b[i/8]?.getD 0).toBitVec.getLsbD (i%8)

def bitsOf (n : Nat) (b : ByteArray) : Bits n := fun i => bitAt b i.val

/-- HM96 rows do not bind their position. The slot is ignored, and only the
    order of the ports in the statement places a commitment. -/
def rowCommitment : Commitment (Bits 1536) 1024 := fun _ {_} value salt => bitsOf 1024 (rowBytes value salt)

/-- One committed row, as positions within an instance. -/
structure Row where
  name : String
  gates : List Nat

/-- What the map reads from the table the verifier set up. -/
structure Table where
  wiring : Wiring
  rows : List Row
  population : Nat
  /-- instances of the population, in the order of the table -/
  ids : List Nat
  /-- by instance of the table, then by row -/
  commitments : List ByteArray

/-- Read the table. The inputs are the words of the first ports. The last
    port is the output, one word per returned value. Other layouts are
    refused, since this map does not describe them. -/
def table (t : _root_.Flock.Stmt) : _root_.Flock.V Table := do
  let c := t.c
  let net := c.unit
  let some (population,_,_) := t.pub.population | throw "statement: no sampled population"
  let draw ← _root_.Flock.J.get t.pub.header "unit_draw" "public file"
  let sample ← _root_.Flock.Draw.UnitSample.ofJson draw
  unless sample.closure.isEmpty && sample.population == population && sample.units.size == t.n &&
      sample.units.toList.Nodup do
    throw "statement: unexpected sample"
  unless c.outNet == c.unitNet && c.typed.isNone && c.tmpl.isNone && net.lookup.isNone do
    throw "statement: not one plain unit netlist"
  -- A cut or wired input of a unit is copied from another column, which this map does not describe.
  unless c.leafCuts.isEmpty && c.wires.all (·.dst.1 != c.unitNet) && net.inGroups.size == 1 do
    throw "statement: a unit input that is no leaf of a port"
  unless c.ports.all (fun p => !p.v2 && p.segs.isNone) && t.pub.tables.isNone do
    throw "statement: not plain word rows"
  let some out := c.ports.back? | throw "statement: no port"
  let read := c.ports.pop
  let words := read.foldl (· + ·.words) 0
  unless c.outPorts == #[(out.name,out.words)] && t.pub.digests.size == t.n*c.ports.size do
    throw "statement: not one committed output"
  let inputs := 16*words
  let leaves := _root_.Flock.portCols net.inGroups
  let returned := _root_.Flock.portCols net.outGroups
  -- the word each input column of a unit reads
  let mut origin := #[]
  for u in [0:c.upv] do
    let mut source := Array.replicate (net.inWords*128) none
    unless leaves.size == (c.leavesIn.getD u #[]).size do throw "statement: not one leaf per input of a unit"
    for ((col,width),leaf) in leaves.zip (c.leavesIn.getD u #[]) do
      unless 0 ≤ leaf && width == 16 && leaf.toNat < words do throw "statement: an input leaf"
      for t in [0:16] do source := source.set! (col+t) (some (1 + 16*leaf.toNat + t))
    origin := origin.push source
  let rows := net.constPos
  let a := (Array.range rows).map net.a.row
  let b := (Array.range rows).map net.b.row
  let sources := origin
  let wire := fun (u r : Nat) =>
    if r < net.inWords*128 then ((sources.getD u #[]).getD r none).map fun from_ => ([from_],[from_])
    else
      let column := fun col => if col == net.constPos then 0 else 1 + inputs + u*rows + col
      some ((a.getD r #[]).toList.map column,(b.getD r #[]).toList.map column)
  let mut found := Array.replicate out.words none
  for u in [0:c.upv] do
    for ((col,width),word) in returned.zip (c.leavesOut.getD u #[]) do
      unless width == 16 && word < out.words do throw "statement: an output leaf"
      found := found.set! word (some (1 + inputs + u*rows + col))
  let some result := found.toList.mapM id | throw "statement: an output word nobody returns"
  let mut ports := []
  let mut at_ := 0
  for p in read do
    ports := ports ++ [⟨p.name,(List.range (16*p.words)).map (1 + 16*at_ + ·)⟩]
    at_ := at_ + p.words
  ports := ports ++ [⟨out.name,result.flatMap fun col => (List.range 16).map (col + ·)⟩]
  let first := 16*((read[0]?.map (·.words)).getD 0)
  let wiring : Wiring := ⟨inputs,c.upv,rows,wire,first,(result.flatMap fun col => (List.range 16).map (col + ·)).toArray,false⟩
  unless wiring.ordered do throw "statement: a row reads a later one"
  return ⟨wiring,ports,population,sample.units.toList,t.pub.digests.toList⟩

abbrev Table.circuit (t : Table) : CircuitDescription Op := t.wiring.circuit t.population

/-- The slot of row p of instance h: its row in the public file, which
    lists the rows of one instance together. A fed instance's first row is
    the row before it, the output of the instance it reads. -/
def Table.slot (t : Table) (h p : Nat) : Nat :=
  if t.wiring.fed h && p == 0 then h*t.rows.length - 1 else h*t.rows.length + p

/-- Row p of instance h as a port of the circuit. -/
def Table.port (t : Table) (h p : Nat) : _root_.Flock.V (Port t.circuit.Gate) := do
  let some r := t.rows[p]? | throw "statement: no such row"
  let gates ← r.gates.mapM fun i =>
    if lt : t.wiring.place h i < t.circuit.size then pure (⟨_,lt⟩ : t.circuit.Gate)
    else throw "statement: a port outside the circuit"
  return ⟨t.slot h p,gates⟩

/-- The ports of the claimed instances with their commitments: every input
    port of every instance in the order of the table, then every output port.
    The last row of an instance is its output. -/
def Table.ports (t : Table) : _root_.Flock.V (Ports t.circuit.Gate 1024) := do
  let width := t.rows.length
  unless 0 < width && t.commitments.length == t.ids.length*width && t.commitments.all (·.size == 128) do
    throw "statement: one commitment per port expected"
  let place := fun (outputs : Bool) => (t.ids.zipIdx.flatMap fun (h,k) =>
    (List.range width).filterMap fun p => if (p+1 == width) == outputs then some (k,h,p) else none).mapM
      fun (k,h,p) => do pure (← t.port h p,bitsOf 1024 (t.commitments.getD (k*width+p) .empty))
  return (← place false) ++ (← place true)

/-- The pinned statement of this table under the row commitment. -/
def Table.statement (t : Table) (ports : Ports t.circuit.Gate 1024) : CircuitStatement t.circuit rowCommitment :=
  ⟨fun g => t.wiring.claimed t.ids g.val = true,ports⟩

/-! ## The chain as a two-stage layout -/

/-- Block j is instances 2j and 2j+1. Its stage-one ports are the first
    instance's inputs, then the second's own input and its output. Its
    stage-two port is the value between them. A child's ports are in the
    order of Flock's table: inputs, then the output. -/
def chain (blocks : Nat) : TwoStage.Shape :=
  ⟨blocks,2,4,1,fun k => if k.val = 0 then [.one 0,.one 1,.two 0] else [.two 0,.one 2,.one 3]⟩

/-- The same netlist, with the population in pairs. -/
def Table.chained (t : Table) : Table := {t with wiring := {t.wiring with chained := true}}

/-- The layout of a chained table of three rows a block: two inputs and
    an output as wide as the first. -/
def Table.layout (t : Table) : _root_.Flock.V (TwoStage.Layout t.circuit) := do
  let w := t.wiring
  let blocks := t.population / 2
  unless w.chained && t.population == 2*blocks && t.rows.length == 3 && w.out.size == w.first do
    throw "statement: not a chain of pairs"
  let block ← (List.range blocks).toArray.mapM fun j => do
    return (← t.port (2*j) 0,← t.port (2*j) 1,← t.port (2*j+1) 1,← t.port (2*j+1) 2,← t.port (2*j) 2)
  -- the row of a position within an instance
  let mut row := Array.replicate w.stride none
  for (r,p) in t.rows.zipIdx do
    for i in r.gates do row := row.set! i (some p)
  let rows := row
  let free := (Array.range w.stride).map w.free
  return {
    toShape := chain blocks
    owner := fun g =>
      let (h,i) := w.locate g.val
      if lt : h/2 < blocks then if free.getD i false then none else some (⟨h/2,lt⟩,⟨h%2,Nat.mod_lt _ (by decide)⟩) else none
    one := fun j => match block[j.val]? with
      | some (x,c,c',z,_) => [x,c,c',z]
      | none => []
    two := fun j => match block[j.val]? with
      | some (_,_,_,_,y) => [y]
      | none => []
    slot := fun g =>
      let (h,i) := w.locate g.val
      (rows.getD i none).map (t.slot h) }


/-- Commitment q of a commitment message. -/
def entry (message : ByteArray) (q : Nat) : ByteArray := message.extract (128*q) (128*(q+1))

/-- The statement of child k of block i under the two commitment
    messages: its gates, and its ports with the stage-one commitments of
    its block and the stage-two commitments. -/
def selected {D : CircuitDescription Op} (L : TwoStage.Layout D) (stageOne stageTwo : ByteArray)
    (i : Fin L.blocks) (k : Fin L.children) : CircuitStatement D rowCommitment :=
  L.statement rowCommitment (fun j q => bitsOf 1024 (entry stageOne (L.ones*j.val+q)))
    (fun q => bitsOf 1024 (entry stageTwo q)) i k

/-- Its commitments, in order, are the ones the shape selects from the
    two messages: what the verifier writes into Flock's public file. -/
theorem selected_commitments {D : CircuitDescription Op} (L : TwoStage.Layout D) (ok : L.sized = true)
    (stageOne stageTwo : ByteArray) (i : Fin L.blocks) (k : Fin L.children) :
    (selected L stageOne stageTwo i k).ports.map (·.2) =
      (L.select (entry stageOne) (entry stageTwo) i k).map (bitsOf 1024) :=
  L.commitments ok (bitsOf 1024) (entry stageOne) (entry stageTwo) i k

end Verity.Flock.Argument
