module

public import constructions.Common.Word64

/-! SHA-512 on whole big-endian words. The builder embeds the initial
state and the 80 round constants supplied by the calling specification. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Sha512
open Verity.Circuit Word64
open Shape (axis prod)
open scoped Program

def byteAt (x : UInt64) (k : Nat) := (x >>> (8*k).toUInt64).toUInt8

/-- Convert a sequence of SHA-512 words back to bytes in wire order. -/
def unpack {n : Nat} (x : Fin n → UInt64) : ByteArray :=
  ⟨Array.ofFn (n := 8*n) fun i =>
    byteAt (x ⟨i.val / 8,by omega⟩) (7-i.val%8)⟩

abbrev Digest := axis 8
abbrev Block := axis 16
abbrev State := Digest.sum Block

def sigma (i j : Nat) (last : Code Limb Limb) : Code Limb Limb :=
  program x do
    let a ← rot i x
    let b ← rot j x
    let c ← last x
    let d ← Word64.xor (a,b)
    let y ← Word64.xor (d,c)
    return y

/-- Keep a sliding window of 16 words. -/
def extend : Code Block Block :=
  program w do
    let a ← pick 0 w
    let b ← pick 1 w
    let c ← pick 9 w
    let d ← pick 14 w
    let x ← sigma 1 8 (shr 7) b
    let y ← sigma 19 61 (shr 6) d
    let s ← plus (a,x)
    let t ← plus (s,c)
    let u ← plus (t,y)
    let r ← (.ret (.ofFn fun i => if h : i.val+1 < 16 then .inl ⟨_,h⟩ else .inr 0) :
      Code (Block.sum Limb) Block) (w,u)
    return r

def choose : Code (Limb.sum Pair) Limb :=
  program (e,f,g) do
    let ef ← band (e,f)
    let ne ← inv e
    let ng ← band (ne,g)
    let out ← Word64.xor (ef,ng)
    return out

def majority : Code (Limb.sum Pair) Limb :=
  program (a,b,c) do
    let ab ← band (a,b)
    let ac ← band (a,c)
    let bc ← band (b,c)
    let x ← Word64.xor (ab,ac)
    let y ← Word64.xor (x,bc)
    return y

def insert : Code (Digest.sum Pair) Digest :=
  .ret (.ofFn fun i =>
    if i.val = 0 then .inr (.inl 0)
    else if i.val = 4 then .inr (.inr 0)
    else .inl ⟨i.val-1,by omega⟩)

def round : Code (Digest.sum Pair) Digest :=
  program (s,k,w) do
    let a ← pick 0 s
    let b ← pick 1 s
    let c ← pick 2 s
    let d ← pick 3 s
    let e ← pick 4 s
    let f ← pick 5 s
    let g ← pick 6 s
    let h ← pick 7 s
    let se ← sigma 14 18 (rot 41) e
    let sa ← sigma 28 34 (rot 39) a
    let ch ← choose (e,f,g)
    let maj ← majority (a,b,c)
    let u ← plus (h,se)
    let v ← plus (u,ch)
    let t ← plus (v,k)
    let t1 ← plus (t,w)
    let t2 ← plus (sa,maj)
    let a' ← plus (t1,t2)
    let e' ← plus (d,t1)
    let s' ← insert (s,a',e')
    return s'

def step : Code (State.sum Limb) (State.sum Limb) :=
  program ((s,w),k) do
    let x ← pick 0 w
    let next ← round (s,k,x)
    let more ← extend w
    return ((next,more),x)

variable (k : Fin 80 → UInt64) (iv : Fin 8 → UInt64)

def compress : Code State Digest :=
  program (s,w) do
    let ks ← constants _ 80 k s
    let keys ← (.ret (.ofFn fun (i,_) => i) : Code (axis 80) (prod (axis 80) Limb)) ks
    let ((t,unused),trace) ← Program.scan 80 step ((s,w),keys)
    let y ← each 8 plus (s,t)
    return y

def absorb : Code State (Digest.sum Limb) :=
  program block do
    let h ← compress k block
    let x ← pick 0 h
    return (h,x)

def blocks (n : Nat) := (n + 18) / 16

/-- A single high bit, zeros and the 128-bit message length in bits. -/
def pad (n : Nat) : Code (axis n) (prod (axis (blocks n)) Block) :=
  let len := n * 64
  let tail := constants (axis n) 4 fun i => match i.val with
    | 0 => 0x8000000000000000
    | 1 => (len >>> 64).toUInt64
    | 2 => len.toUInt64
    | _ => 0
  .let tail (.id _) (.ret (.ofFn fun (b,i) =>
    let j := b.val * 16 + i.val
    if h : j < n then .inl ⟨j,h⟩
    else if j = n then .inr 0
    else if j+2 = 16*blocks n then .inr 1
    else if j+1 = 16*blocks n then .inr 2
    else .inr 3))

def hash (n : Nat) : Code (axis n) Digest :=
  program message do
    let h ← constants _ 8 iv message
    let xs ← pad n message
    let (d,unused) ← Program.scan (blocks n) (absorb k) (h,xs)
    return d

def node : Code (Digest.sum Digest) Digest :=
  .ret (.reshape _ _ (by decide)) ≫ hash k iv 16

end Constructions.Common.Sha512
