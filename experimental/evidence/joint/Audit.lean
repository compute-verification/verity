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

abbrev Proof (W : Type) := Protocol Done (Parties Claim W) Done
abbrev Witness (W : Type) := Root × (First → Root) × W
variable {W : Type}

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

open Party Protocol

/-- The verifier forwards the derived seed. Only the device has its registration,
    only the prover has the encoded blocks. -/
def Memory : Inputs
  | verifier => Root
  | prover => P2Store.input prover
  | attester 0 => Poub.P2.Registration
  | _ => Unit

def memory (position : Bool) : Protocol Done Memory Done :=
  let seed := send (O := Done) (X := Memory) verifier (attester 0) 512 fun s => .pure s
  seed.andThen <| P2Store.protocol.requireInput fun
    | prover, (_,data) => some data
    | attester 0, (s,r) => (Store.index r (bytesOfBits s)).toOption.map (r,·,s,fun _ => position)
    | verifier, _ | attester (_+1), _ => some ()

/-- The root precedes both challenges. The parent passes just the selected
    statement to the proof and just the derived seed to the memory check. -/
def sample {W : Type} :=
  let publish := Parties.publish (O := Done) (D := Public) 512 (fun _ (w : Witness W) => .pure w.1)
  publish.andThen <| SPOT.sample (8*firstWidth) 512 (8*secondWidth)
    (fun _ first w => .pure (w.2.1 first))
    (fun (root,p) first digest second => do
      let claim ← request (select p root first) digest second
      let seed := hash ("memory".toUTF8 ++ bytesOfBits second ++ bytesOfBits root)
      return (claim, ← (bits 64 seed).toOption))

def Stored : Inputs
  | verifier => Unit
  | p => Memory p

def audited (proof : Proof W) (position : Bool) :=
  let checks := proof.parallel (memory position)
  (sample (W := W) |>.carry Stored).andThen <| checks.requireInput fun
    | verifier, (claim,_) => claim
    | prover, ((claim,w),data) => claim.map fun x => ((x.1,w.2.2),data)
    | attester _, (_,r) => some ((),r)

/-- The simulated attester observes the link. The verifier sees its report. -/
def LinkInput : Inputs
  | verifier => ByteArray
  | attester 1 => Root
  | _ => Unit

def egress : Protocol Done LinkInput Done :=
  Network.protocol 512 (fun b _ => .pure b) (fun expected b => bytesOfBits b == expected)

def linkInputs (window : Nat) (root : Root) (obs : Link.Observation 32) :
    Except String (∀ p, LinkInput p) := do
  let released := Link.release 2 (some []) obs
  unless released.carry.any List.isEmpty do throw "egress overflow"
  let msg := Link.message ⟨Array.replicate 16 1⟩ ⟨Array.replicate 32 2⟩ ⟨Array.replicate NetworkVerifier.saltBytes 3⟩
  let expected ← msg (← Link.headOf window (Link.scheduled (k := 32) root))
  let seen ← bits 64 (← msg (← Link.headOf window released.grid))
  return fun | verifier => expected | attester 1 => seen | prover | attester 0 | attester (_+2) => ()

/-- Joint's CPU construction. The work salt, registration and declaration
    have already been fixed. The probe position here is a fixture parameter. -/
def period (proof : Proof W) (position : Bool) :=
  (((audited proof position).parallel products).parallel egress).requiring fun _ =>
    Example.Projection.policy 64 1024

/-- Prepare the local inputs for a reference CPU run. The verifier gets no
    encoded blocks, secret leaves, proof witness or raw network observations. -/
abbrev InputsFor (W : Type) :=
  Both (Both (Both (Parties Public (Witness W)) Stored) (Both Tile Tile)) LinkInput

def inputsFor (window : Nat) (store : Store) (p : Public) (c : Challenges)
    (rows : Operands) (wire : Fin 2 → ByteArray) (obs : Link.Observation 32) (w : W) :
    Except String (∀ i, InputsFor W i) := do
  let stored : ∀ i, Stored i
    | prover => (store.blocks,store.leaves,Poub.zeros Poub.SALT_BYTES)
    | attester 0 => store.reg
    | verifier | attester (_+1) => ()
  let inputs : Fin 2 → Except String (∀ i, Tile i) := fun j => do
    let opening ← bits PearlPlus.size (wire j)
    return Parties.inputs (p.tiles j,rows.left j,rows.right) opening
  let a ← inputs 0
  let b ← inputs 1
  let link ← linkInputs window p.root obs
  let x := Parties.inputs p (p.root,(fun _ : First => c.intermediate),w)
  return fun i => (((x i,stored i),(a i,b i)),link i)

def tape (proof : Proof W) (position : Bool) (c : Challenges) (t : proof.order.Tape Done) :
    (period proof position).order.Tape Done :=
  let device := (P2Store.protocol (O := Done)).order.assign (fun _ => ()) (fun _ => false)
  (((((),(c.first,(),c.second)),(t,(),device)),((),())),())

end Joint
