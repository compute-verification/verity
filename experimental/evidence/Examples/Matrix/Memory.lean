module

public import verity.protocols.Encoding
meta import verity.protocols.Encoding

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Store

/-- The post-setup store C* at one byte per block. The attester holds
    the registered table directly, so it needs no authentication paths. -/
abbrev Data := Fin 8 → Bits 8

structure Audit where
  registered : Data
  rtt : Nat
  addressChallenge : Fin 2 → Bits 3
  seed : Bits 8
  position : Bits 1

/-- Local measurements in nanoseconds. -/
structure Clocks where
  elapsed : Fin 2 → Nat
  released : Nat
  boundary : Nat
  receiptTime : Nat

private def same {n : Nat} (x y : Bits n) : Bool :=
  (List.finRange n).all fun i => x i == y i

private theorem same_iff {n : Nat} {x y : Bits n} : same x y = true ↔ x = y := by
  simp [same,List.all_eq_true,funext_iff]

def address (q : Bits 3) : Fin 8 :=
  ⟨(if q 0 then 1 else 0) + (if q 1 then 2 else 0) + (if q 2 then 4 else 0),
    by split <;> split <;> split <;> decide⟩

def checkRead (a : Audit) (t : Clocks) (j : Fin 2) (q : Bits 3) (r : Bits 8) : Bool :=
  a.rtt ≤ 354000 && t.elapsed j ≤ 500000 + a.rtt && same r (a.registered (address q))

def block (g : Fin 2) (j : Fin 4) : Fin 8 := ⟨4*g.val + j.val, by omega⟩

def position (q : Bits 1) : Fin 2 := if q 0 then 1 else 0

/-- Two positions, each covering four bytes. The seed can reverse their order. -/
def plan (s : Bits 8) (p : Fin 2) : Fin 2 := if s 0 then 1 - p else p

def opening (d : Data) (g : Fin 2) : Packed 32 :=
  pack (n := 4) (w := 8) fun j => Vector.ofFn (d (block g j))

private def signed (b : Bits 8) : Int :=
  let u := ((List.finRange 8).map fun i => if b i then 2^i.val else (0 : Int)).sum
  if b 7 then u - 256 else u

/-- Two rows use the two nibbles of the seed directly as sign bits.
    Each dot product is serialized as little-endian int32. -/
def sketch (s : Bits 8) (v : Bits 32) (row : Fin 2) : Vector Bool 32 :=
  let z := ((List.finRange 4).map fun j =>
    let x := signed (word (n := 4) (w := 8) v j)
    if s (block row j) then -x else x).sum
  Vector.ofFn fun i => (z % 2^32).toNat.testBit i.val

/-- A transparent receipt carries the seed, index and sketch directly.
    The prover sends both receipts before the attester selects one. -/
def receipt (s : Bits 8) (g : Fin 2) (v : Bits 32) : Vector Bool 73 :=
  let rows := pack (n := 2) (w := 32) (sketch s v)
  Vector.ofFn fun i => if h : i.val < 8 then s ⟨_,h⟩
    else if i.val = 8 then g == 1 else rows.get ⟨i.val - 9, by omega⟩

def receipts (d : Data) (s : Bits 8) : Packed 146 :=
  pack (n := 2) (w := 73) fun p =>
    let g := plan s p
    receipt s g (opening d g).get

def checkPass (a : Audit) (t : Clocks) (s : Bits 8) (passReceipts : Bits 146)
    (q : Bits 1) (v : Bits 32) : Bool :=
  let p := position q
  let g := plan s p
  t.released + 20000000000 ≤ t.boundary &&
  t.released ≤ t.receiptTime && t.receiptTime ≤ t.boundary + 1000000000 &&
  same (word (n := 2) (w := 73) passReceipts p) (receipt s g v).get &&
  (List.finRange 4).all fun j => same (word (n := 4) (w := 8) v j) (a.registered (block g j))

def audit (registered : Data) : Audit :=
  ⟨registered,354000,fun j i => (if j == 0 then 1 else 6 : Nat).testBit i.val,
    fun i => (37 : Nat).testBit i.val, fun _ => false⟩

def data : Data := fun j i => (7 + 31*j.val).testBit i.val
def onTime : Clocks := ⟨fun _ => 854000, 0, 20000000000, 21000000000⟩
def lateRead : Clocks := { onTime with elapsed := fun j => if j == 0 then 854000 else 854001 }
def lateReceipt : Clocks := { onTime with receiptTime := 21000000001 }

theorem honestPass (a : Audit) :
    checkPass a onTime a.seed (receipts a.registered a.seed).get a.position
      (opening a.registered (plan a.seed (position a.position))).get = true := by
  simp [checkPass,receipts,opening,onTime,same_iff,List.all_eq_true,get_ofFn]

-- The opened bytes represent −125, −94, −63 and −32 as int8.
#guard
  let s := (audit data).seed
  let row := sketch s (opening data 1).get
  same (row 0).get (fun i => (62 : Nat).testBit i.val) &&
    same (row 1).get (fun i => (2^32 - 126 : Nat).testBit i.val)

#guard
  let a := audit data
  let passReceipts := (receipts data a.seed).get
  let v := (opening data (plan a.seed (position a.position))).get
  let altered := fun i => if i == 9 then !(passReceipts i) else passReceipts i
  !checkPass a onTime a.seed altered a.position v &&
  !checkPass a onTime a.seed passReceipts a.position (opening data 0).get

end Verity.Store
