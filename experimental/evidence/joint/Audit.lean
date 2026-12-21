import Constructions.Subset
import Products
import Constructions.Accounting.Network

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

abbrev Proof (W : Type) := Protocol Done (Parties Claim W) Done
abbrev Witness (W : Type) := Root × Root × W
variable {W : Type}

def audit (proof : Proof W) :=
  let publish := Parties.publish (O := Done) (D := Public) 512 (fun _ (w : Witness W) => .pure w.1)
  publish.andThen <| SPOT.audit (8*firstWidth) 512 (8*secondWidth)
    (fun _ _ w => .pure w.2.1)
    (fun (root,p) first => request (select p root first))
    (fun _ w => w.2.2) proof

structure Challenges where
  first : First
  intermediate : Root
  second : Second

def run (proof : Proof W) (t : proof.order.Tape Done) (p : Public) (c : Challenges) (w : W) : Bool :=
  (audit proof).run (Parties.inputs p (p.root,c.intermediate,w)) ((),(c.first,(),c.second),t)

/-- Each period extends the previous digest. The fixed-width fields include
    both products in order, the registration and the Flock public statement. -/
def declare (file : ByteArray) (s : Store) (prior salt : ByteArray)
    (ps : Fin 2 → Product) : Except String Public := do
  let some nl := _root_.Flock.findByte file 10 | throw "public header"
  let mut data := "verity/joint/v1".toUTF8
  for field in [prior,salt,s.reg.commitment,s.reg.root,hash file,(ps 0).roots.b,
      (ps 0).roots.a,(ps 0).roots.transcript,(ps 1).roots.a,(ps 1).roots.transcript] do
    unless field.size == 64 do throw "digest width"
    data := data ++ field
  return ⟨file.extract (nl+1) file.size,← bits 64 (hash data)⟩

/-- One simulated outgoing link carries the declaration digest. Only the
    attester observes the arrivals. Signature transport is outside this test. -/
def network (window : Nat) (root : Root) (obs : Link.Observation 32) : Except String Bool := do
  let released := Link.release 2 (some []) obs
  unless released.carry.any List.isEmpty do return false
  let msg := Link.message ⟨Array.replicate 16 1⟩ ⟨Array.replicate 32 2⟩ ⟨Array.replicate NetworkVerifier.saltBytes 3⟩
  let expected ← msg (← Link.headOf window (Link.scheduled (k := 32) root))
  let seen ← msg (← Link.headOf window released.grid)
  return Link.certificate.run (fun | .verifier => expected | .prover => () | .attester _ => ()) (← bits 64 seen)

/-- One CPU verdict, with the proof implementation selected by the caller.
    The public file has already been decoded. The
    verifier receives the products and observations independently. -/
def verifyPeriod (window : Nat) (file encoded openings prior pinned salt : ByteArray)
    (c : Challenges) (products : Fin 2 → Product)
    (arrivals : Link.Observation 32) (proof : Proof W) (t : proof.order.Tape Done) (w : W) :
    Except String ByteArray := do
  let some nl := _root_.Flock.findByte file 10 | throw "public header"
  let rows ← operands (file.extract (nl+1) file.size) openings
  let store ← register encoded rows.right
  let p ← declare file store prior salt products
  unless bytesOfBits p.root == pinned do throw "changed declaration"
  unless Example.Projection.policy 64 1024 do throw "policy"
  batch rows salt products
  let seed := hash ("memory".toUTF8 ++ bytesOfBits c.second ++ bytesOfBits p.root)
  unless store.probe (← store.index seed) (← bits 64 seed) (window%2 == 1) do throw "memory"
  unless ← network window p.root arrivals do throw "egress"
  unless run proof t p c w do throw "SPOT"
  return pinned

end Joint
