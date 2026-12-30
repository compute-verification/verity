module

public import constructions.Flock.Prover.Commit
meta import constructions.Flock.Prover.Commit

/-! The commitment phase run at a tiny size: a table of 32 elements in 4
    lanes, committed under the deployed salted scheme, opened at three
    positions, and checked by the verifier's graph. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.CommitCheck
open _root_.Flock
open Verity.Local
open Verifier (QueryWire MerkleWire pathFlow merkleFlow plain)

def ms : MerkleScheme := .hm96Sha512
def lv : Level := { rate := 1, q := 3, cols := 3, d := 4, strata := #[1,0], cap := 1, lanes := 2 }
def table : Array F128 := (Array.range 32).map fun i => ⟨(i * i + 7).toUInt64,(3 * i).toUInt64⟩
def salts : Array ByteArray := (Array.range 16).map fun q => ⟨(Array.range 192).map fun i => (q + i).toUInt8⟩
def positions : Array Nat := #[5,14,5]

/-- Commit to a level's table through the two graphs. -/
def commit (lv : Level) (table : Array F128) (salts : Array ByteArray) : V Commit := do
  let rows ← Flow.eval (truth (C := Unit)) (codeFlow lv (codeRow lv)) fun _ => ⟨.elements,table⟩
  let cm ← Flow.eval (truth (C := Unit)) (treeFlow ms lv.cap lv.d) fun
    | .rows => rows ()
    | _ => ⟨.files,salts⟩
  (cm ()).as Kind.committed

def opened (cm : Commit) : V LevelProof := do
  let o ← Flow.eval (truth (C := Unit)) (openFlow ms (lv.d - lv.cap) positions.size) fun
    | .committed => ⟨.committed,cm⟩
    | _ => ⟨.indices,positions⟩
  (o ()).as Kind.openings

/-- The verifier's check of the openings against a cap. -/
def checked (cap : Array ByteArray) (o : LevelProof) : V Unit := do
  let _ ← Flow.eval (Verifier.truth plain) (merkleFlow plain ms lv.cap lv.d (2 ^ lv.lanes) positions.size) fun
    | .cap => ⟨.files,cap⟩
    | .positions => ⟨.indices,positions⟩
    | .rows => ⟨.rows,o.rows⟩
    | .siblings => ⟨.files,o.siblings⟩
    | .salts => ⟨.files,o.salts⟩
    | .unit => ⟨.unit,()⟩

/-- The digest one path climbs to. -/
def climbed (leaf : ByteArray) (p : Nat) (siblings : Array ByteArray) : V ByteArray := do
  let y ← Flow.eval (Verifier.truth plain) (pathFlow plain ms (lv.d - lv.cap) 0 (.ret fun (_ : Unit) => .digest)) fun
    | .digest => ⟨.bytes,leaf⟩
    | .position => ⟨.index,p⟩
    | _ => ⟨.files,siblings⟩
  (y ()).as Verifier.Kind.bytes

def flip (b : ByteArray) : ByteArray := b.set! 0 (b.get! 0 ^^^ 1)

/-- The honest openings pass. One flipped sibling, row or cap digest fails. -/
def verdicts : V (List Bool) := do
  let cm ← commit lv table salts
  let o ← opened cm
  let ok : V Unit → Bool := fun x => x.toOption.isSome
  return [ok (checked cm.cap o),ok (checked cm.cap { o with siblings := o.siblings.modify 4 flip }),
    ok (checked cm.cap { o with rows := o.rows.modify 1 fun r => r.modify 2 (· + 1) }),
    ok (checked (cm.cap.modify 0 flip) o)]

/-- One path alone, then with a flipped sibling. -/
def paths : V (List Bool) := do
  let cm ← commit lv table salts
  let o ← opened cm
  let leaf := (cm.layers[0]!)[5]!
  let path := o.siblings.extract 0 3
  let good ← climbed leaf 5 path
  let bad ← climbed leaf 5 (path.modify 1 flip)
  return [good == cm.cap[0]!,bad == cm.cap[0]!]

#guard verdicts.toOption == some [true,false,false,false]
#guard paths.toOption == some [true,false]

end Verity.Flock.Argument.Prover.CommitCheck
