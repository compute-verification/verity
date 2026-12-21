import verity.Semantics.SPOT
import Flock.WitnessZk
import verity.Constructions.Flock.Row
import evidence.Examples.RoPE

/- Independent check for this one RoPE layout. Every one of the 32 heads
   owns three rows, each containing 64 BF16 words, with no shared rows. -/
namespace Rows
open Verity.Example.RoPE

abbrev Heads := Fin 16 → Fin 32
abbrev Port := Fin 3

/-- The public file has one row commitment per block and port. -/
def original (body : ByteArray) (r : Fin 96) : ByteArray :=
  body.extract (128*r.val) (128*(r.val+1))

/-- The actual verifier supplies the fixed bytes in groups of c.g heads,
    in three separate regions. Index by position in the sample. -/
def fixed (t : Flock.Stmt) (i : Fin 16) (p : Port) : ByteArray :=
  let bytes := t.regions[p.val]!.bytes (i.val / t.c.g)
  let start := 128 * (i.val % t.c.g)
  bytes.extract start (start + 128)

def matchesRows (t : Flock.Stmt) (body : ByteArray) (heads : Heads) : Bool :=
  (List.finRange 16).all fun i =>
    (List.finRange 3).all fun p =>
      (fixed t i p).data == (project heads (original body) i p).data

theorem correspondence {t : Flock.Stmt} {body : ByteArray} {heads : Heads}
    (ok : matchesRows t body heads = true) (i : Fin 16) (p : Port) :
    fixed t i p = original body (row (heads i) p) := by
  have hp := List.all_eq_true.mp ok i (List.mem_finRange i)
  exact ByteArray.ext (eq_of_beq (List.all_eq_true.mp hp p (List.mem_finRange p)))

#print axioms correspondence

/-- Read the public commitments and block numbers directly from the files
    and the SPOT-derived statement. This fixture uses the identity ordering. -/
def request (I : Flock.Witness.Inputs) (sample : Option Lean.Json) :
    Option (ByteArray × Heads) := do
  let nl ← Flock.findByte I.publicFile 10
  let body := I.publicFile.extract (nl+1) I.publicFile.size
  guard (body.size == 96*128)
  let header ← Lean.Json.parse (← String.fromUTF8? (I.publicFile.extract 0 nl)) |>.toOption
  let blocks ← (header.getObjVal? "units").toOption
  guard ((blocks.getObjValAs? (Array Nat) "indices").toOption == some (Array.range 32))
  let d ← (Flock.Draw.UnitSample.ofJson (← sample)).toOption
  guard (d.population == 32 && d.samplingDesign == .subset 16 && d.closure.isEmpty)
  let ids ← d.units.mapM fun i => if h : i < 32 then some (⟨i,h⟩ : Fin 32) else none
  if h : ids.size = 16 then return (body, fun i => ids[i.cast h.symm]) else none

def inspect (I : Flock.Witness.Inputs) (sample : Option Lean.Json) (t : Flock.Stmt) :
    IO (Flock.Stmt × ByteArray × Heads) := do
  let some (body,heads) := request I sample | throw (IO.userError "different request")
  unless t.n == 16 && t.c.g > 0 && t.regions.size == 3 &&
      t.c.ports.map (fun p => (p.name,p.words)) == #[("x",64),("cs",64),("out",64)] &&
      t.c.ports.all (fun p => !p.v2 && p.segs.isNone) && t.pub.digests.size == 48 do
    throw (IO.userError "unexpected row layout")
  unless matchesRows t body heads do throw (IO.userError "incorrect fixed commitment")
  if matchesRows t body (fun i => heads (i+1)) then throw (IO.userError "shifted positions")
  IO.println "All 48 fixed commitments match their original blocks and ports. Shifted blocks refused."
  return (t,body,heads)

/-- The same opening and assignment must satisfy both checks.
    The caller supplies the Boolean block equations. -/
def commit (bytes salt : ByteArray) : Option ByteArray := do
  if h : bytes.size = 128 ∧ salt.size = 192 then
    let value := Verity.bitsOfBytes bytes ∘ Fin.cast (by rw [h.1]; decide : 16 * (64 : UInt32).toNat = 8 * bytes.size)
    let blind := Verity.bitsOfBytes salt ∘ Fin.cast (by rw [h.2] : 1536 = 8 * salt.size)
    return Verity.bytesOfBits (Verity.Rows.hm96 64 ⟨value,blind⟩).get
  else none

theorem sampled {t : Flock.Stmt} {body : ByteArray} {heads : Heads}
    (same : matchesRows t body heads = true)
    {Trace : Type} (values salts : Trace → Fin 96 → ByteArray)
    (correct : Fin 32 → Trace → Prop) (τ : Trace)
    (openings : ∀ i p, commit (project heads (values τ) i p) (project heads (salts τ) i p) = some (fixed t i p))
    (equations : ∀ i, correct (heads i) τ) :
    Verity.SPOT.sampled heads (fun h w => ∀ p,
      commit (values w (row h p)) (salts w (row h p)) = some (original body (row h p))) correct :=
  ⟨τ,fun i => ⟨fun p => (openings i p).trans (congrArg some (correspondence same i p)),equations i⟩⟩

#print axioms sampled

end Rows
