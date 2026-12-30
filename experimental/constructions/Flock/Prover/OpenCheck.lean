module

public import constructions.Flock.Prover.Open
public import constructions.Flock.Prover.CommitCheck
public import constructions.Flock.Verifier.OpeningGraph
meta import constructions.Flock.Prover.Open
meta import constructions.Flock.Prover.CommitCheck
meta import constructions.Flock.Verifier.OpeningGraph

/-! The opening run at a tiny schedule: a table of 64 elements, two levels,
    the prover's graph answering live coins, and the verifier's opening
    replaying the rounds it recorded. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.OpenCheck
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open CommitCheck (ms)

/-- Six variables, two folded at level 0; level 1 has the four lanes above. -/
def sch : _root_.Flock.Schedule where
  m := 13
  n := 6
  k0 := 2
  levels := #[{ rate := 1, q := 3, cols := 4, d := 5, strata := #[1,0], cap := 1, lanes := 2 },
    { rate := 1, q := 2, cols := 1, d := 2, strata := #[1], cap := 1, lanes := 4 }]
  ext := 1

def table : Array F128 := (Array.range 64).map fun i => ⟨(i * i + 7).toUInt64,(3 * i + 1).toUInt64⟩
def basis : Array F128 := (Array.range 64).map fun i => ⟨(5 * i + 2).toUInt64,(i * 11).toUInt64⟩
def T : F128 := sumF 64 fun i => table[i]! * basis[i]!

def value (a b i : Nat) : F128 := ⟨(a * i + b).toUInt64,(i * i + a).toUInt64⟩
def saltOf (l q : Nat) : ByteArray := ⟨(Array.range 192).map fun i => (7 * l + q + i).toUInt8⟩
def salts : Array (Array ByteArray) := (Array.range 2).map fun l => (Array.range 32).map (saltOf l)

/-- Live coins, as the verifier's server would draw them. -/
def coins : Channel Nat where
  link := fun _ _ k => pure (fun i => ⟨(k * 7919 + i * 271 + 3).toUInt64,i.toUInt64⟩,k + 1)
  round := fun _ k => pure (fun i => ⟨(k * 2654435761 + i * 40503 + 17).toUInt64,(k * 97 + i * 31337 + 5).toUInt64⟩,k + 1)

def domain : ByteArray := "flock/rep0".toUTF8

/-- The basis's residual at the coins of the fixed variables. -/
def basisAt (orig : Array F256) (_ : Nat) : Array F256 := orig.foldl (fun t r => foldK r t) (embedF basis)

/-- The wires an opening of the table starts from. -/
def given (cm : Commit) : OpenWire → Val (Kind.type Nat)
  | .live => ⟨.live,({ transcript := Transcript.init #[] domain },0)⟩
  | .statement => ⟨.element,T⟩
  | .held => ⟨.committed,cm⟩
  | .table => ⟨.elements,table⟩
  | .basis => ⟨.elements,basis⟩
  | .salts => ⟨.layers,salts⟩
  | _ => ⟨.elements,#[]⟩

def proved : V (LigeritoProof × Commit × Transcript) := do
  let cm ← CommitCheck.commit sch.levels[0]! table salts[0]!
  let out ← Flow.eval truth (openingFlow coins ms sch) (given cm)
  let p ← (out .proof).as Kind.opening
  let s ← (out .live).as Kind.live
  return (p,cm,s.1.transcript)

/-- The verifier's opening, replaying the rounds the prover's sends recorded. -/
def verdict (change : LigeritoProof → LigeritoProof) : V Unit := do
  let (p,cm,t) ← proved
  let _ ← (Verifier.opening none ms sch T cm.cap (change p) basisAt).run (Transcript.init t.rounds domain)

def flipRow (o : LevelProof) : LevelProof := { o with rows := o.rows.modify 0 fun r => r.modify 1 (· + 1) }

#guard (verdict id).toOption.isSome
#guard (verdict fun p => { p with initialProof := flipRow p.initialProof }).toOption.isNone
#guard (verdict fun p => { p with finalProof := { p.finalProof with rows := (flipRow ⟨p.finalProof.rows,#[],#[]⟩).rows } }).toOption.isNone
#guard (verdict fun p => { p with finalProof := { p.finalProof with yr := p.finalProof.yr.modify 2 (· + 1) } }).toOption.isNone

end Verity.Flock.Argument.Prover.OpenCheck
