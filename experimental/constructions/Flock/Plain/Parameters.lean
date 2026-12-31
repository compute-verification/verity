module

public import constructions.Flock.Field
public import constructions.Flock.Plain.Lincheck
public import constructions.FlockTyped.Link
public import constructions.FlockTyped.Front
public import constructions.FlockTyped.OpeningProver
public import Flock.Piop
public import Flock.Merkle

/- The field, skip domain and salted Merkle scheme are the verifier's.
   Fix the width of hashes on the graph, including siblings and cap entries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped
open _root_.Flock (F128 F256 MerkleScheme)

abbrev E := F128
abbrev K := Wide E
abbrev Hash := Vector UInt8 64
abbrev Vec (n : Nat) (A : Type) := Fin n → A

scoped instance : Zero F128 := ⟨F128.zero⟩
scoped instance : Inv F128 := ⟨F128.inv⟩
scoped instance : Extension F128 := ⟨F256.xinv⟩
scoped instance : Layout UInt8 := Layout.via UInt8.toBitVec UInt8.ofBitVec UInt8.ofBitVec_toBitVec
scoped instance {A : Type} [Layout A] {n : Nat} : Layout (Vector A n) :=
  Layout.via (fun v i => v[i]) Vector.ofFn (fun v => by ext; simp)
scoped instance : Layout K :=
  Layout.via (fun v => (v.c0,v.c1)) (fun p => ⟨p.1,p.2⟩) (fun _ => rfl)

def packing : Packing E where
  bit e v := e.bit v.val
  byte e j := ⟨e.byte j.val, e.byte_lt j.val⟩
  byte_bit e j k := e.testBit_byte j.isLt k.isLt
  basis v := F128.monomial v.val

def domain (q : Nat) : E := ⟨q.toUInt64,0⟩
def low (x : E) := x.lo.toNat
def pinned (i : Fin 7) := _root_.Flock.pinned[i.val]!

-- Tabulate the whole interpolation row before a caller indexes it.
@[noinline] def rowOf (a : Array E) : Row E := fun i => a[i.val]!
def tableOf (a : Array E) : Vector E 64 := Vector.ofFn fun i => a[i.val]!
def interpolation (z : E) := tableOf (_root_.Flock.skipWeights z)
def weights (z : E) := entry (interpolation z)
def skip : SkipDomain E where
  nodes := rowOf _root_.Flock.nodesL
  vanishing z := rowOf (_root_.Flock.combWeights z)
  other z := rowOf (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z)

abbrev scheme := MerkleScheme.hm96Sha512
def saltBits := 8 * scheme.saltBytes

def digest (b : ByteArray) : Hash := Vector.ofFn fun i => b[i.val]!
def node (l r : Hash) : Hash := digest (scheme.node ⟨l.toArray⟩ ⟨r.toArray⟩)
def saltBytes (bits : List Bool) : ByteArray :=
  let a := bits.toArray
  ⟨Array.ofFn (n := bits.length / 8) fun i =>
    Fin.foldl 8 (fun b j => if a[8*i.val+j.val]! then b ||| (1 <<< j.val.toUInt8) else b) (0 : UInt8)⟩
def leaf (row : List Word) (salt : List Bool) : Hash :=
  digest (scheme.leaf (row.map packing.pack).toArray (saltBytes salt))

def equationsHold (xs : List (Equation E)) := xs.all (fun e => decide (e.1 = e.2))

end Constructions.Flock.Plain
