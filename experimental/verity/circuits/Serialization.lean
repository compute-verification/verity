module

public import verity.circuits.Structured
import all verity.circuits.Structured
public import verity.circuits.Wiring
public import verity.protocols.Encoding

/-! Version 2. A single pass reads the definitions in dependency order.
    Shape decoding uses the length of the full input as a recursion bound. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit
open Verity.Program (Word number)
open Verity.Program.Wiring (Reader)
open Verity.Program.Description (parseNumber parseNumber_number)

namespace Shape
-- Enumerate a shape description, never its positions.
private def put : Shape → Word
  | .axis n => false :: number n
  | .sum a b => true :: false :: (a.put ++ b.put)
  | .prod a b => true :: true :: (a.put ++ b.put)

private def read : Nat → Word → Option (Shape × Word)
  | _+1, false::xs => do
    let (n,t) ← parseNumber xs
    return (.axis n,t)
  | k+1, true::p::xs => do
    let (a,t) ← read k xs
    let (b,u) ← read k t
    return (if p then .prod a b else .sum a b,u)
  | _,_ => none

private theorem read_put (s : Shape) (xs : Word) (n : Nat) (h : s.put.length ≤ n) :
    read n (s.put ++ xs) = some (s,xs) := by
  induction s generalizing n xs with
  | axis m =>
    cases n
    · simp [put] at h
    · simp [put,read,parseNumber_number]
  | sum a b ha hb | prod a b ha hb =>
    simp only [put,List.length_cons,List.length_append] at h
    cases n with
    | zero => omega
    | succ k =>
      simp [read,put,List.append_assoc,ha (b.put ++ xs) k (by omega),hb xs k (by omega)]

end Shape

namespace Program
open Internal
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
    (xs : List A) (s : Word) (ok : ∀ x ∈ xs, ∀ t, read (put x ++ t) = some (x,t)) :
    readList read (putList put xs ++ s) = some (xs,s) := by
  suffices ∀ acc, readMany read xs.length acc (xs.flatMap put ++ s) =
      some (acc.reverse ++ xs,s) by
    simp [readList, putList, List.append_assoc, parseNumber_number, this]
  induction xs with
  | nil => simp [readMany]
  | cons x xs ih =>
    rw [List.forall_mem_cons] at ok
    simp [readMany, List.append_assoc, ok.1, ih ok.2]

-- Positive count selects a single run. Zero introduces a repeated run.
-- Keep one spelling for an ordinary slice.
private def single (x : Slice) := x.count != 0 && x.rows == 1 && x.rowStride == 0

private def putSlice (x : Slice) : Word :=
  if single x then number x.first ++ number x.count ++ number x.stride
  else number x.first ++ number 0 ++ number x.count ++ number x.stride ++
    number x.rows ++ number x.rowStride

private def readSlice : Reader Slice := fun s => do
  let (i,s) ← parseNumber s
  let (n,s) ← parseNumber s
  if n = 0 then
    let (count,s) ← parseNumber s
    let (stride,s) ← parseNumber s
    let (rows,s) ← parseNumber s
    let (step,s) ← parseNumber s
    let x : Slice := ⟨i,count,stride,rows,step⟩
    guard (!single x)
    return (x,s)
  else
    let (k,s) ← parseNumber s
    return (.run i n k,s)

private theorem readSlice_ok (x : Slice) (s : Word) :
    readSlice (putSlice x ++ s) = some (x,s) := by
  unfold putSlice
  split
  · rename_i h
    cases x
    simp [single] at h
    rcases h with ⟨⟨hne,rfl⟩,rfl⟩
    simp [readSlice,List.append_assoc,parseNumber_number,hne,Slice.run]
  · rename_i h
    simp [readSlice,List.append_assoc,parseNumber_number,h,guard]

private def putRow : Row → Word
  | .prim n op => number 0 ++ number n ++ number op
  | .ret i o xs => number 1 ++ i.put ++ o.put ++ putList putSlice xs
  | .let i xs j => number 2 ++ number i ++ putList putSlice xs ++ number j
  | .branch i y n => number 3 ++ number i ++ number y ++ number n
  | .scan n i => number 4 ++ number n ++ number i
  | .annotate t i => number 5 ++ number t ++ number i

private def readRow (fuel : Nat) : Reader Row := fun s => do
  let (tag,s) ← parseNumber s
  match tag with
  | 0 =>
    let (i,s) ← parseNumber s
    let (j,s) ← parseNumber s
    return (.prim i j,s)
  | 1 =>
    let (i,s) ← Shape.read fuel s
    let (o,s) ← Shape.read fuel s
    let (xs,s) ← readList readSlice s
    return (.ret i o xs,s)
  | 2 =>
    let (i,s) ← parseNumber s
    let (xs,s) ← readList readSlice s
    let (j,s) ← parseNumber s
    return (.let i xs j,s)
  | 3 =>
    let (i,s) ← parseNumber s
    let (y,s) ← parseNumber s
    let (n,s) ← parseNumber s
    return (.branch i y n,s)
  | 4 =>
    let (i,s) ← parseNumber s
    let (j,s) ← parseNumber s
    return (.scan i j,s)
  | 5 =>
    let (i,s) ← parseNumber s
    let (j,s) ← parseNumber s
    return (.annotate i j,s)
  | _ => none

private theorem readSlices_ok (xs : List Slice) (s : Word) :
    readList readSlice (putList putSlice xs ++ s) = some (xs,s) :=
  readList_ok xs s (fun x _ => readSlice_ok x)

private theorem readRow_ok (x : Row) (s : Word) (n : Nat) (h : (putRow x).length ≤ n) :
    readRow n (putRow x ++ s) = some (x,s) := by
  cases x with
  | ret i o xs =>
    simp only [putRow,List.length_append] at h
    simp [readRow,putRow,List.append_assoc,parseNumber_number,readSlices_ok,
      Shape.read_put i _ n (by omega),Shape.read_put o _ n (by omega)]
  | _ => simp [readRow,putRow,List.append_assoc,parseNumber_number,readSlices_ok]

private def encode (id : Nat) (ds : List Row) : Word :=
  number 2 ++ number id ++ putList putRow ds

private def read (id : Nat) : Reader (List Row) := fun s => do
  let (version,t) ← parseNumber s
  let (b,t) ← parseNumber t
  guard (version == 2 && b == id)
  readList (readRow s.length) t

private theorem read_ok (id : Nat) (ds : List Row) (s : Word) :
    read id (encode id ds ++ s) = some (ds,s) := by
  have ok : ∀ r ∈ ds, (putRow r).length ≤ (encode id ds ++ s).length := by
    intro r hr
    obtain ⟨l,t,rfl⟩ := List.append_of_mem hr
    simp only [encode,putList,List.flatMap_append,List.flatMap_cons,List.length_append]
    omega
  unfold read
  have e := readList_ok (read := readRow (encode id ds ++ s).length)
    (put := putRow) ds s (fun x h t => readRow_ok x t _ (ok x h))
  simp only [encode,List.append_assoc,parseNumber_number] at e ⊢
  simp only [List.length_append] at e
  simp [guard,parseNumber_number,e]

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

private def parse (id : Nat) (b : ByteArray) : Option (List Row) := do
  let (ds,pad) ← read id (bits b)
  guard (pad.length < 8 && pad.all (!·))
  return ds

private theorem parse_bytes (id : Nat) (ds : List Row) :
    parse id (bytes (encode id ds)) = some ds := by
  have h : ((encode id ds).length+7)/8*8 - (encode id ds).length < 8 := by omega
  simp [parse, bits_bytes, read_ok, guard, h, List.all_eq_true]

variable {Op : Nat → Type} [GateCodec Op] {I O : Shape}

/-- Save the definitions once. The graph, evaluations and proofs are omitted. -/
def serialize (p : Program Op I O) : ByteArray :=
  bytes (encode (GateCodec.id Op) p.rows.toList)

/-- Require a complete file of the expected version, operation family and
    interface. All definitions are checked, including unused ones. -/
def deserialize (b : ByteArray) : Option (Program Op I O) := do
  let some ds := parse (GateCodec.id Op) b | none
  fromRows ds.toArray

theorem deserialize_serialize (p : Program Op I O) :
    deserialize (serialize p) = some p := by
  simp [deserialize,serialize,parse_bytes,fromRows_rows]

end Program
end Verity.Circuit
