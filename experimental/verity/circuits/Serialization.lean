module

public import verity.circuits.Wiring
public import verity.protocols.Encoding

/-! A numbered presentation of the six program forms. Definitions reference
    earlier entries by position. The last definition is the root. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Program
open Dataflow (Numbering Batch)
open Description (parseNumber parseNumber_number)

namespace File

/-- The source of port j is first + j * stride. A stride of zero broadcasts. -/
structure Slice where
  first : Nat
  count : Nat
  stride : Nat := 1
  deriving Repr, DecidableEq

/-- One entry in a program file. In a let, the continuation sees all
    original inputs followed by the outputs of the bound definition. -/
inductive Def where
  | prim (arity op : Nat)
  | ret (inputs : Nat) (wires : List Slice)
  | let (body : Nat) (args : List Slice) (rest : Nat)
  | branch (test yes no : Nat)
  | scan (count carry step : Nat)
  | annotate (tag body : Nat)
  deriving Repr, DecidableEq

/-- The loader checks the expected basis before resolving any operation.
    The identifier covers the operation semantics and tag convention. -/
structure Basis (Op : Nat → Type) where
  id : Nat
  resolve : ∀ arity, Nat → Option (Op arity)

variable {Op : Nat → Type}

private def sources (limit : Nat) (s : Slice) : Option (Family (Fin limit)) :=
  if ok : s.count > 0 ∧ s.first + (s.count - 1) * s.stride < limit then
    some ⟨s.count, fun j => ⟨s.first + j.val * s.stride, by
      have h : j.val ≤ s.count - 1 := by omega
      exact Nat.lt_of_le_of_lt (Nat.add_le_add_left (Nat.mul_le_mul_right _ h) _) ok.2⟩⟩
  else none

private def wires (n : Nat) (xs : List Slice) : Option (Family (Fin n)) :=
  xs.foldlM (fun a s => do return a.append (← sources n s)) Family.empty

/-- The port numbers on a definition are local to that definition. -/
structure Linked (Op : Nat → Type) where
  inputs : Nat
  outputs : Nat
  graph : Dataflow.Program (Instruction Op GatesOnly) Nat (Fin inputs) (Fin outputs)
  orders : graph.Orders

private def repeatBody (count carry : Nat) (body : Linked Op) : Option (Linked Op) := do
  let ⟨i,o,p,d⟩ := body
  if ok : carry ≤ i ∧ carry ≤ o then
    let x := i - carry
    let y := o - carry
    have hi : carry + x = i := by omega
    have ho : carry + y = o := by omega
    let step : Dataflow.Program (Instruction Op GatesOnly) Nat
        (Fin carry ⊕ Fin x) (Fin carry ⊕ Fin y) :=
      .let p (Numbering.name ∘ Fin.cast hi.symm) (.ret (Sum.inr ∘ Fin.cast ho ∘ Numbering.index))
    let loop := Dataflow.Program.scan count step
    let a : Numbering (Batch (Fin carry) count (Fin x)) := inferInstance
    let b : Numbering (Batch (Fin carry) count (Fin y)) := inferInstance
    return ⟨a.size, b.size, .let loop a.index (.ret (Sum.inr ∘ b.name)), ((d,()),())⟩
  else none

private def linkDef (basis : Basis Op) (table : Array (Linked Op)) :
    Def → Option (Linked Op)
  | .prim n code => do
    let some op := basis.resolve n code | none
    return ⟨n,1,.let (.prim (.action op)) id (.ret fun _ => .inr ()),((),())⟩
  | .ret n xs => do
    let some w := wires n xs | none
    return ⟨n,w.count,.ret w.get,()⟩
  | .let a xs b => do
    let ⟨i,o,p,d⟩ ← table[a]?
    let ⟨j,r,q,e⟩ ← table[b]?
    let n := j - o
    let some w := wires n xs | none
    if ok : w.count = i ∧ n + o = j then
      let rest : Dataflow.Program _ _ (Fin n ⊕ Fin o) _ := q.rewire (Numbering.name ∘ Fin.cast ok.2.symm)
      return ⟨n,r,.let p (w.get ∘ Fin.cast ok.1.symm) rest,(d,e,())⟩
    else none
  | .branch i a b => do
    let ⟨n,m,p,d⟩ ← table[a]?
    let ⟨j,k,q,e⟩ ← table[b]?
    if h : i < n ∧ n = j ∧ m = k then
      return by
        rcases h with ⟨lt,rfl,rfl⟩
        exact ⟨n,m,.branch ⟨i,lt⟩ p q,(inferInstance,d,e)⟩
    else none
  | .scan n s i => do repeatBody n s (← table[i]?)
  | .annotate t i => do
    let ⟨n,m,p,d⟩ ← table[i]?
    return ⟨n,m,.annotate t p,(inferInstance,inferInstance,d)⟩

private def link (basis : Basis Op) (ds : List Def) : Option (Linked Op) := do
  let table ← ds.foldlM (fun t entry => do return t.push (← linkDef basis t entry)) #[]
  table.back?

end File

/-- A checked description and the graph obtained from it. -/
structure File {Op : Nat → Type} (basis : File.Basis Op) where
  defs : List File.Def
  root : File.Linked Op
  checked : File.link basis defs = some root

variable {Op : Nat → Type} {basis : File.Basis Op}

def File.build (basis : File.Basis Op) (ds : List File.Def) : Option (File basis) :=
  match h : File.link basis ds with
  | none => none
  | some p => some ⟨ds,p,h⟩

/-- Record named calls and expose only the requested result ports, in order.
    The same program can be executed on values or unrolled with advice. -/
def File.program (p : File basis) (outputs : List (Fin p.root.outputs)) :
    Verity.Program Op p.root.inputs :=
  .let (recordAnnotations id p.root.graph p.root.orders) id <|
    (outputs.foldr output done).rewire Sum.inr

namespace File
open Wiring (Reader)

private def putList {A : Type} (put : A → Word) (xs : List A) : Word :=
  number xs.length ++ xs.flatMap put

private def readMany {A : Type} (read : Reader A) : Nat → List A → Reader (List A)
  | 0, acc => fun s => some (acc.reverse,s)
  | n+1, acc => fun s => do
    let (a,t) ← read s
    readMany read n (a::acc) t

private def readList {A : Type} (read : Reader A) : Reader (List A) := fun s => do
  let (n,t) ← parseNumber s
  readMany read n [] t

private theorem readList_ok {A : Type} {put : A → Word} {read : Reader A}
    (ok : ∀ x s, read (put x ++ s) = some (x,s)) (xs : List A) (s : Word) :
    readList read (putList put xs ++ s) = some (xs,s) := by
  suffices ∀ acc, readMany read xs.length acc (xs.flatMap put ++ s) =
      some (acc.reverse ++ xs,s) by
    simp [readList, putList, List.append_assoc, parseNumber_number, this]
  induction xs with
  | nil => simp [readMany]
  | cons x xs ih => simp [readMany, List.append_assoc, ok, ih]

private def putSlice (x : Slice) : Word :=
  number x.first ++ number x.count ++ number x.stride

private def readSlice : Reader Slice := fun s => do
  let (i,s) ← parseNumber s
  let (n,s) ← parseNumber s
  let (k,s) ← parseNumber s
  return (⟨i,n,k⟩,s)

private theorem readSlice_ok (x : Slice) (s : Word) :
    readSlice (putSlice x ++ s) = some (x,s) := by
  simp [readSlice, putSlice, List.append_assoc, parseNumber_number]

private def putDef : Def → Word
  | .prim n op => number 0 ++ number n ++ number op
  | .ret n xs => number 1 ++ number n ++ putList putSlice xs
  | .let i xs j => number 2 ++ number i ++ putList putSlice xs ++ number j
  | .branch i y n => number 3 ++ number i ++ number y ++ number n
  | .scan n k i => number 4 ++ number n ++ number k ++ number i
  | .annotate t i => number 5 ++ number t ++ number i

private def readDef : Reader Def := fun s => do
  let (tag,s) ← parseNumber s
  let (i,s) ← parseNumber s
  match tag with
  | 0 => let (j,s) ← parseNumber s; return (.prim i j,s)
  | 1 => let (xs,s) ← readList readSlice s; return (.ret i xs,s)
  | 2 =>
    let (xs,s) ← readList readSlice s
    let (j,s) ← parseNumber s
    return (.let i xs j,s)
  | 3 =>
    let (y,s) ← parseNumber s
    let (n,s) ← parseNumber s
    return (.branch i y n,s)
  | 4 =>
    let (k,s) ← parseNumber s
    let (j,s) ← parseNumber s
    return (.scan i k j,s)
  | 5 => let (j,s) ← parseNumber s; return (.annotate i j,s)
  | _ => none

private theorem readDef_ok (x : Def) (s : Word) :
    readDef (putDef x ++ s) = some (x,s) := by
  cases x <;> simp [readDef, putDef, List.append_assoc, parseNumber_number, readList_ok readSlice_ok]

private def encode (id : Nat) (ds : List Def) : Word :=
  number 1 ++ number id ++ putList putDef ds

private def read (id : Nat) : Reader (List Def) := fun s => do
  let (version,s) ← parseNumber s
  let (b,s) ← parseNumber s
  guard (version == 1 && b == id)
  readList readDef s

private theorem read_ok (id : Nat) (ds : List Def) (s : Word) :
    read id (encode id ds ++ s) = some (ds,s) := by
  simp [guard, read, encode, List.append_assoc, parseNumber_number, readList_ok readDef_ok]

private def bytes (xs : Word) : ByteArray :=
  let data := xs.toArray
  Bits.toBytes (n := data.size) fun i => data[i]

private def bits (b : ByteArray) : Word := List.ofFn (Bits.ofBytes b)

private theorem bits_bytes (xs : Word) :
    bits (bytes xs) = xs ++ List.replicate ((xs.length+7)/8*8 - xs.length) false := by
  apply List.ext_getElem
  · simp only [bits, List.length_ofFn, bytes, Bits.toBytes_size, List.size_toArray,
      List.length_append, List.length_replicate]
    omega
  intro i hi hj
  simp only [bits, List.getElem_ofFn]
  simp only [Bits.ofBytes, bytes, ByteArray.getElem_eq_getElem_data, Bits.toBytes,
    Array.getElem_ofFn, UInt8.toBitVec_ofBitVec, BitVec.getLsbD_cast,
    BitVec.getLsbD_ofBoolListLE, List.getD, List.getElem?_ofFn, show i%8 < 8 by omega,
    ↓reduceDIte, Option.getD, show i/8*8+i%8 = i by omega]
  by_cases h : i < xs.length
  · simp [List.getElem_append_left h, h]
  · rw [List.getElem_append_right (by omega), List.getElem_replicate]
    simp [h]

private def parse (id : Nat) (b : ByteArray) : Option (List Def) := do
  let (ds,pad) ← read id (bits b)
  guard (pad.length < 8 && pad.all (!·))
  return ds

private theorem parse_bytes (id : Nat) (ds : List Def) :
    parse id (bytes (encode id ds)) = some ds := by
  have h : ((encode id ds).length+7)/8*8 - (encode id ds).length < 8 := by omega
  simp [parse, bits_bytes, read_ok, guard, h, List.all_eq_true]

private theorem rebuild (p : File basis) : build basis p.defs = some p := by
  cases p with
  | mk ds root ok =>
    unfold build
    split
    · simp_all
    · rename_i r h
      have e := Option.some.inj (h.symm.trans ok)
      subst r
      rfl

end File

/-- Encode the numbered description once, regardless of loop counts or port widths. -/
def serialize (p : File basis) : ByteArray :=
  File.bytes (File.encode basis.id p.defs)

/-- Read one complete file. Validate every definition, including unused entries. -/
def deserialize (basis : File.Basis Op) (b : ByteArray) : Option (File basis) :=
  match File.parse basis.id b with
  | some ds => File.build basis ds
  | none => none

theorem deserialize_serialize (p : File basis) :
    deserialize basis (serialize p) = some p := by
  simp only [deserialize, serialize, File.parse_bytes, File.rebuild]

end Verity.Program
