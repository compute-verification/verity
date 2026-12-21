import verity.protocols.proof.SPOT
import verity.runtime.Runtime
import evidence.Constructions.Subset
import Products
import evidence.Constructions.Accounting.Network

namespace Joint
open Verity
abbrev Root := Bits 512
abbrev Heads := Fin 16 → Fin 32

/-- Fixed CPU profile. Select 24 heads, publish the selected rows' digest,
    then select 16 of those heads. Positions always refer to the original table. -/
abbrev firstWidth := SPOT.challengeBytes 32 24
abbrev secondWidth := SPOT.challengeBytes 24 16
abbrev First := Bits (8*firstWidth)
abbrev Second := Bits (8*secondWidth)

def hash (b : ByteArray) := _root_.Flock.Sha512.hash b

/-- The common claim names the commitment table as well as the sampled
    positions. The argument receives no verifier coins or other replies. -/
structure Claim where
  body : ByteArray
  heads : Heads

structure Public where
  body : ByteArray
  root : Root
  tiles : Fin 2 → PearlPlus.Roots

structure Selection where
  body : ByteArray
  heads : Array Nat
  digest : ByteArray

def select (p : Public) (root : Root) (coins : First) : Option Selection := do
  guard (bytesOfBits root == bytesOfBits p.root && p.body.size == 96*128)
  let heads ← SPOT.subset 32 24 (bytesOfBits coins)
  let rows := heads.foldl (fun b h => b ++ p.body.extract (384*h) (384*(h+1))) ByteArray.empty
  return ⟨p.body,heads,hash (bytesOfBits root ++ rows)⟩

def request (selected : Option Selection) (digest : Root) (coins : Second) : Option Claim := do
  let s ← selected
  guard (s.digest == bytesOfBits digest)
  let indices ← SPOT.subset 24 16 (bytesOfBits coins)
  let ids ← indices.mapM fun j => do
    let h ← s.heads[j]?
    if lt : h < 32 then some (⟨h,lt⟩ : Fin 32) else none
  if eq : ids.size = 16 then return ⟨s.body,fun i => ids[i.cast eq.symm]⟩ else none

structure Challenges where
  first : First
  intermediate : Root
  second : Second

/-- Each period extends the previous digest. The fixed-width fields include
    both products in order, the registration and the Flock public statement. -/
def declare (file : ByteArray) (s : Store) (prior salt : ByteArray)
    (ps : Fin 2 → Product) : Except String Public := do
  let some nl := _root_.Flock.findByte file 10 | throw "public header"
  unless (ps 0).roots.b == (ps 1).roots.b && (ps 0).roots.salt == salt &&
      (ps 1).roots.salt == salt do throw "inconsistent product"
  let mut data := "verity/joint/v1".toUTF8
  for field in [prior,salt,s.reg.commitment,s.reg.root,hash file,(ps 0).roots.b,
      (ps 0).roots.a,(ps 0).roots.transcript,(ps 1).roots.a,(ps 1).roots.transcript] do
    unless field.size == 64 do throw "digest width"
    data := data ++ field
  return ⟨file.extract (nl+1) file.size,← bits 64 (hash data),fun j => (ps j).roots⟩

def linkInputs (window : Nat) (root : Root) (obs : Link.Observation 32) :
    Except String (ByteArray × Root) := do
  let released := Link.release 2 (some []) obs
  unless released.carry.any List.isEmpty do throw "egress overflow"
  let msg := Link.message ⟨Array.replicate 16 1⟩ ⟨Array.replicate 32 2⟩ ⟨Array.replicate NetworkVerifier.saltBytes 3⟩
  let expected ← msg (← Link.headOf window (Link.scheduled (k := 32) root))
  let seen ← bits 64 (← msg (← Link.headOf window released.grid))
  return (expected,seen)

structure Sample where
  claim : Claim
  seed : Root
  challenges : Challenges

/-- Both the live sampling prefix and the full period run this same code. -/
def sample {I : Exchange.Inputs} (p : Public) (root : I Exchange.prover → Root)
    (digest : First → I Exchange.prover → Root) :
    Exchange.Script I (Exchange.Expr (Option Sample)) := do
  let d ← Exchange.publish (pure fun x => .pure (root x))
  let choose := fun r first mid second => do
    let claim ← request (select p r first) mid second
    let seed := hash ("memory".toUTF8 ++ bytesOfBits second ++ bytesOfBits r)
    return (⟨claim, ← (bits 64 seed).toOption, ⟨first,mid,second⟩⟩ : Sample)
  Exchange.spot (8*firstWidth) (8*secondWidth) (pure fun c x => .pure (digest c x)) (choose <$> d)

structure Private (W : Type) where
  proof : W
  root : Root
  digest : Root
  storage : P2Store.Encoded
  wire : Fin 2 → Bits (8*PearlPlus.size)

abbrev Input (W : Type) := Exchange.roles (Private W) ByteArray Poub.P2.Registration Root
abbrev Proof (W : Type) := Exchange.Expr (Option Claim) → Exchange.Script (Input W) Unit
variable {W : Type}

def memory (position : Bool) (result : Exchange.Expr (Option Sample)) :
    Exchange.Script (Input W) Unit := do
  let seed ← Exchange.message? Exchange.verifier [Exchange.memoryAttester]
    ((fun r _ => r.map Sample.seed) <$> result)
  let idx := (fun s r => (Store.index r (bytesOfBits s)).toOption) <$> seed
  P2Store.protocol (·.storage) id idx ((fun s _ => s) <$> seed) position

/-- Both products use the same right operand. The order is fixed by the circuit. -/
def product (p : Public) (rows : Operands) (i : Fin 2) : Exchange.Script (Input W) Unit :=
  PearlPlus.proveTile (p.tiles i) (fun w => w.wire i)
    (fun wire => PearlPlus.opens wire (rows.left i) rows.right)

def period (p : Public) (rows : Operands) (proof : Proof W) (position : Bool) :
    Exchange.Script (Input W) Unit := do
  Exchange.check (pure fun _ => Example.Projection.policy 64 1024)
  let audit : Exchange.Script (Input W) Unit := do
    let r ← sample p (·.root) (fun _ w => w.digest)
    Exchange.parallel (proof ((fun x => x.map Sample.claim) <$> r)) (memory position r)
  let products := Exchange.parallel (product p rows 0) (product p rows 1)
  let egress := Link.certificate (I := Input W) id id
  Exchange.parallel audit (Exchange.parallel products egress)

def play (window : Nat) (store : Store) (p : Public) (c : Challenges)
    (rows : Operands) (wire : Fin 2 → ByteArray) (obs : Link.Observation 32)
    (proof : Proof W) (w : W) : Except String Exchange.Run := do
  let a ← bits PearlPlus.size (wire 0)
  let b ← bits PearlPlus.size (wire 1)
  let (expected,seen) ← linkInputs window p.root obs
  let x : Private W := ⟨w,p.root,c.intermediate,store.encoded,fun i => if i == 0 then a else b⟩
  let s := Exchange.build (period p rows proof (window%2 == 1))
  let tape ← s.tape [⟨_,c.first⟩,⟨_,c.second⟩]
  s.simulate Exchange.parties (fun i _ => Exchange.assign x expected store.reg seen i) (fun _ => tape)

end Joint
