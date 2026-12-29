import Flock.Statement
import Commitments.Hm96
import security.Definitions.Protocols.Circuit
import verity.protocols.Encoding

/-! The circuit statement of one Flock table. The circuit is the unit
    netlist the verifier set the table up from, repeated for every instance
    of the population. The claimed gates are those of the table's instances.
    The ports are its public row commitments, in the order of the table.
    Flock relates no instance to another.
    SHA-512, HM96 and the padding of the table are not gates of this circuit.
    They are part of how Flock checks the commitments. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open Verity.Security

/-- A row of Flock's netlist computes the product of two parities. -/
inductive Op : Nat → Type where
  | one : Op 0
  | product (a b : Nat) : Op (a+b)

def parity (n : Nat) (x : Nat → Bool) : Bool := n.fold (fun i _ acc => acc ^^ x i) false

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
      Position 0 is the constant. Position 1 is the first input bit. -/
  row : Nat → Nat → List Nat × List Nat

namespace Wiring
variable (w : Wiring)
def stride : Nat := 1 + w.inputs + w.units*w.rows

/-- The row at a position past the inputs. -/
def at_ (i : Nat) : List Nat × List Nat := w.row ((i-1-w.inputs) / w.rows) ((i-1-w.inputs) % w.rows)

/-- The gate at position i of an instance whose positions are the gates `place`. -/
def gate (place : Nat → Nat) (g i : Nat) : Gate Op g :=
  if i = 0 then .apply .one Fin.elim0
  else if i ≤ w.inputs then .input
  else apply g ((w.at_ i).1.map place) ((w.at_ i).2.map place)

/-- A position within instance h as a gate of the whole circuit. -/
def place (h i : Nat) : Nat := h*w.stride + i

/-- n instances, each `stride` gates with its own constant. -/
def circuit (n : Nat) : CircuitDescription Op where
  size := n*w.stride
  gate g := w.gate (w.place (g.val / w.stride)) g.val (g.val % w.stride)
  outputCount := 0
  output := Fin.elim0

/-- Every row reads only earlier positions, so no computed row became an input. -/
def ordered : Bool :=
  (List.range w.units).all fun u => (List.range w.rows).all fun r =>
    ((w.row u r).1 ++ (w.row u r).2).all (· < 1 + w.inputs + u*w.rows + r)

/-- The gates of the selected instances. -/
def claimed (ids : List Nat) (g : Nat) : Bool := ids.contains (g / w.stride)

end Wiring

/-- The committed value of a row, as 128 bytes. The domain and the row's
    length in 16-bit words are hashed with it. The key is Flock's constant. -/
def rowBytes {n : Nat} (value : Bits n) (salt : Bits 1536) : ByteArray :=
  let tag := _root_.Flock.Hm96.pad ("verity/sha512-row/v1".toUTF8.push 0 ++ ByteArray.mk #[1,16] ++
    _root_.Flock.be32 (n/16).toUInt32) 128
  _root_.Flock.Hm96.Default512.commitString (_root_.Flock.Sha512.hash (tag ++ bytesOfBits value)) (bytesOfBits salt)

/-- Bit i of a byte string, least significant bit of each byte first. Zero past its end. -/
def bitAt (b : ByteArray) (i : Nat) : Bool := (b[i/8]?.getD 0).toBitVec.getLsbD (i%8)

def rowBits (n : Nat) (b : ByteArray) : Bits n := fun i => bitAt b i.val

/-- HM96 rows do not bind their position. The slot is ignored, and only the
    order of the ports in the statement places a commitment. -/
def rowCommitment : Commitment (Bits 1536) 1024 := fun _ {_} value salt => rowBits 1024 (rowBytes value salt)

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
def Table.read (t : _root_.Flock.Stmt) : _root_.Flock.V Table := do
  let c := t.c
  let net := c.unit
  let some (population,_,_) := t.pub.population | throw "statement: no sampled population"
  let draw ← _root_.Flock.J.get t.pub.header "unit_draw" "public file"
  let sample ← _root_.Flock.Draw.UnitSample.ofJson draw
  unless sample.closure.isEmpty && sample.population == population && sample.units.size == t.n do
    throw "statement: unexpected sample"
  unless c.outNet == c.unitNet && c.typed.isNone && c.tmpl.isNone && net.lookup.isNone do
    throw "statement: not one plain unit netlist"
  -- A cut or wired input of a unit is copied from another column, and a public
  -- leaf is fixed to the instance's public word. This map describes neither.
  unless c.leafCuts.isEmpty && c.wires.all (·.dst.1 != c.unitNet) && net.inGroups.size == 1 do
    throw "statement: a unit input that is no leaf of a port"
  if _root_.Flock.J.has c.metaJ "public_inputs" then throw "statement: public inputs"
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
  -- An input column that reads no port is zero when its row is empty. With a
  -- row of its own it is a bit the proof leaves free, which computed rows may read.
  for r in [0:min rows (net.inWords*128)] do
    unless origin.all (fun source => (source.getD r none).isSome) || ((a.getD r #[]).isEmpty && (b.getD r #[]).isEmpty) do
      throw "statement: an input column of a unit that reads no port and is not zero"
  let wire := fun (u r : Nat) =>
    if r < net.inWords*128 then
      let from_ := ((sources.getD u #[]).getD r none).toList
      (from_,from_)
    else
      let column := fun col => if col == net.constPos then 0 else 1 + inputs + u*rows + col
      ((a.getD r #[]).toList.map column,(b.getD r #[]).toList.map column)
  unless net.inWords ≤ (net.outGroups.getD 0 default).col do throw "statement: an output group among the inputs"
  let mut found := Array.replicate out.words none
  for u in [0:c.upv] do
    for ((col,width),word) in returned.zip (c.leavesOut.getD u #[]) do
      -- A returned word is computed rows of the unit: past its input columns,
      -- and below the constant's column.
      unless width == 16 && word < out.words && net.inWords*128 ≤ col && col + 16 ≤ rows do
        throw "statement: an output leaf"
      found := found.set! word (some (1 + inputs + u*rows + col))
  let some result := found.toList.mapM id | throw "statement: an output word nobody returns"
  let mut ports := []
  let mut at_ := 0
  for p in read do
    ports := ports ++ [⟨p.name,(List.range (16*p.words)).map (1 + 16*at_ + ·)⟩]
    at_ := at_ + p.words
  ports := ports ++ [⟨out.name,result.flatMap fun col => (List.range 16).map (col + ·)⟩]
  let wiring : Wiring := ⟨inputs,c.upv,rows,wire⟩
  unless wiring.ordered do throw "statement: a row reads a later one"
  return ⟨wiring,ports,population,sample.units.toList,t.pub.digests.toList⟩

/-- The table of a statement, with no instance twice. -/
def table (t : _root_.Flock.Stmt) : _root_.Flock.V Table := do
  let read ← Table.read t
  if read.ids.Nodup then return read else throw "statement: an instance twice in the sample"

theorem table_nodup {t : _root_.Flock.Stmt} {read : Table} (h : table t = .ok read) : read.ids.Nodup := by
  unfold table at h
  cases e : Table.read t with
  | error => rw [e] at h; cases h
  | ok r =>
    rw [e] at h
    change (if r.ids.Nodup then pure r else throw "statement: an instance twice in the sample" : _root_.Flock.V Table) = .ok read at h
    split at h
    · cases h; assumption
    · cases h

abbrev Table.circuit (t : Table) : CircuitDescription Op := t.wiring.circuit t.population

/-- Row p of instance h as a port of the circuit. Its slot is its row in
    the public file, which lists the rows of one instance together. -/
def Table.port (t : Table) (h p : Nat) : _root_.Flock.V (Port t.circuit.Gate) := do
  let some r := t.rows[p]? | throw "statement: no such row"
  let gates ← r.gates.mapM fun i =>
    if lt : t.wiring.place h i < t.circuit.size then pure (⟨_,lt⟩ : t.circuit.Gate)
    else throw "statement: a port outside the circuit"
  return ⟨h*t.rows.length + p,gates⟩

/-- The ports of the claimed instances with their commitments: every input
    port of every instance in the order of the table, then every output port.
    The last row of an instance is its output. -/
def Table.ports (t : Table) : _root_.Flock.V (Ports t.circuit.Gate 1024) := do
  let width := t.rows.length
  unless 0 < width && t.commitments.length == t.ids.length*width && t.commitments.all (·.size == 128) do
    throw "statement: one commitment per port expected"
  let place := fun (outputs : Bool) => (t.ids.zipIdx.flatMap fun (h,k) =>
    (List.range width).filterMap fun p => if (p+1 == width) == outputs then some (k,h,p) else none).mapM
      fun (k,h,p) => do pure (← t.port h p,rowBits 1024 (t.commitments.getD (k*width+p) .empty))
  return (← place false) ++ (← place true)

/-- The pinned statement of this table under the row commitment. -/
def Table.statement (t : Table) (ports : Ports t.circuit.Gate 1024) : CircuitStatement t.circuit rowCommitment :=
  ⟨fun g => t.wiring.claimed t.ids g.val = true,ports⟩

end Verity.Flock.Argument
