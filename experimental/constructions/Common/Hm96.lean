module

public import constructions.Common.Sha512

/-! Salted HM96 leaves for SHA-512. Words at the hash boundary are big
endian. The binary matrix numbers bits starting at the low bit of byte 0.
Its entry (i,j) is bit i+j of the pinned key. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Hm96
open Verity.Circuit Word64 Sha512
open Shape (axis prod)
open scoped Program

abbrev Salt := axis 24
abbrev Triple := Limb.sum Pair

def swap (bits : Nat) (mask : UInt64) : Code Limb Limb :=
  program x do
    let m ← literal _ mask x
    let l ← band (x,m)
    let y ← shr bits x
    let r ← band (y,m)
    let t ← rot (64-bits) l
    let z ← Word64.xor (t,r)
    return z

def reverseBytes : Code Limb Limb :=
  swap 8 0x00ff00ff00ff00ff ≫ swap 16 0x0000ffff0000ffff ≫ rot 32

def endian (n : Nat) : Code (axis n) (axis n) :=
  (.ret (.ofFn fun (i,_) => i) : Code (axis n) (prod (axis n) Limb)) ≫
    reverseBytes.map n ≫ .ret (.ofFn fun i => (i,0))

abbrev Carry := Limb.sum Triple

/-- Add one key column if the current salt bit is set. The two adjacent
key words cover all 64 shifts. No branch depends on the private salt. -/
def column : Code (Carry.sum (axis 0)) (Carry.sum (axis 0)) :=
  program ((acc,s,x,y),empty) do
    let one ← literal _ 1 s
    let low ← band (s,one)
    let neg ← inv low
    let mask ← plus (neg,one)
    let selected ← band (mask,x)
    let next ← Word64.xor (acc,selected)
    let s' ← shr 1 s
    let h ← band (y,one)
    let hi ← rot 1 h
    let lo ← shr 1 x
    let x' ← Word64.xor (lo,hi)
    let y' ← shr 1 y
    return ((next,s',x',y'),empty)

def chunk : Code Carry (Limb.sum Limb) :=
  program (acc,item) do
    let empty ← (.ret (.ofFn fun (_,i) => Fin.elim0 i) : Code Limb (prod (axis 64) (axis 0))) acc
    let ((next,unused),rest) ← Program.scan 64 column ((acc,item),empty)
    return (next,next)

def limb : Code (prod (axis 24) Triple) Limb :=
  program xs do
    let zero ← literal _ 0 xs
    let (result,unused) ← Program.scan 24 chunk (zero,xs)
    return result

/-- At output limb i and salt limb j, the key starts at limb i+j. -/
def windows : Code (Salt.sum (axis 32)) (prod (axis 8) (prod (axis 24) Triple)) :=
  .ret (.ofFn fun (i,j,t) => match t with
    | .inl _ => .inl j
    | .inr (.inl _) => .inr ⟨i.val+j.val,by omega⟩
    | .inr (.inr _) => .inr ⟨i.val+j.val+1,by omega⟩)

def mask (key : Fin 32 → UInt64) : Code Salt Digest :=
  program salt do
    let s ← endian 24 salt
    let k ← constants _ 32 key salt
    let pairs ← windows (s,k)
    let terms ← Program.map limb 8 pairs
    let result ← (.ret (.ofFn fun i => (i,0)) : Code (prod (axis 8) Limb) Digest) terms
    let out ← endian 8 result
    return out

/-- Hash constants and domain separators are public parameters of the
builder. Only the message and salt are inputs of the resulting circuit. -/
structure Params where
  k : Fin 80 → UInt64
  iv : Fin 8 → UInt64
  key : Fin 32 → UInt64
  saltPrefix : Fin 16 → UInt64
  leafPrefix : Fin 16 → UInt64

/-- HM96 uses the same salt and final digest computation for any
fixed input format. Only the initial hash changes. -/
def leafWith (p : Params) {n : Nat} (first : Code (axis n) Digest) : Code ((axis n).sum Salt) Digest :=
  program (row,salt) do
    let x ← first row
    let m ← mask p.key salt
    let b ← each 8 Word64.xor (x,m)
    let tag ← constants _ 16 p.saltPrefix row
    let tagged ← (.ret (.reshape _ _ (by decide)) : Code (Block.sum Salt) (axis 40)) (tag,salt)
    let c ← hash p.k p.iv 40 tagged
    let domain ← constants _ 16 p.leafPrefix row
    let data ← (.ret (.reshape _ _ (by decide)) :
      Code (Block.sum (Digest.sum Digest)) (axis 32)) (domain,b,c)
    let result ← hash p.k p.iv 32 data
    return result

def leaf (p : Params) (n : Nat) : Code ((axis n).sum Salt) Digest :=
  leafWith p (hash p.k p.iv n)

/-- A short message, already framed as one padded SHA block. -/
def shortLeaf (p : Params) : Code (Block.sum Salt) Digest :=
  leafWith p (program block do
    let h ← constants _ 8 p.iv block
    let x ← compress p.k (h,block)
    return x)

end Constructions.Common.Hm96
