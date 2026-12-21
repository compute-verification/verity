import Flock.Refusals
import Flock.WitnessZk
import Flock.ZkServer.Coins
import verity.Constructions.Flock.Frames
import verity.Semantics.PlainFlock

/- One plain circuit table, using the reference verifier's setup and
   refusals. The parent supplies the statement and the verifier's record.
   This module has no sampling algorithm, scheduler or file IO. -/
namespace Verity.Flock.Plain
open _root_.Flock
open Lean (Json)

def inputs (circuit publicFile partition program : ByteArray) : V Witness.Inputs := do
  let some tags := Tags.byName? "verity/flock-circuit" | throw "unknown circuit profile"
  if let some why := ProvedScope.wideLeafWhy tags false false then throw why
  let some text := String.fromUTF8? partition | throw "partition encoding"
  return ⟨tags,circuit,publicFile,1,[],some (← JsonParse.parse text),some program⟩

private def coins (i : Witness.Inputs) : Coins := .tree (Zk.coinSpec #[i.tags.table])

private def table (i : Witness.Inputs) (sample : Option Json) : V (SessionSpec × Stmt) := do
  let (spec, #[t]) ← Stmt.setupTables i.tags i.circuitFile i.publicFile (coins i)
    i.count i.tables (sample.map norm) i.partition i.program | throw "expected one table"
  return (spec,t)

private def shape (s : SessionSpec) (t : Stmt) :=
  (s.mPts,t.m,t.c.kLog,2 + s.points*t.regions.size)

structure Profile where
  files : Witness.Inputs
  population : Nat
  dimensions : Nat × Nat × Nat × Nat

def subset (n : Nat) (ids : Array Nat) : Json :=
  Json.mkObj [("k",Lean.toJson ids.size),("law",Json.str "subset"),("population",Lean.toJson n),
    ("units",Lean.toJson ids)]

/-- Fix the population and expected proof dimensions before sampling. -/
def prepare (i : Witness.Inputs) (k : Nat) : V Profile := do
  let n := (← table i none).2.n
  unless 0 < k && k ≤ n do throw "invalid sample size"
  let (spec,t) ← table i (some (subset n (Array.range k)))
  return ⟨i,n,shape spec t⟩

def setup (p : Profile) (sample : Json) : V (SessionSpec × Stmt) := do
  let i := p.files
  let parsed := ProvedScope.circuitOf i.tags i.circuitFile i.tables
  let (spec, #[t]) ← Refusals.setup TemplateQuery.Desc.parse Program.decode false false parsed i.tags
    i.circuitFile i.publicFile .empty (coins i) i.tables i.count (some (norm sample)) i.partition i.program
    none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ())
    | throw "expected one table"
  unless shape spec t == p.dimensions do throw "different proof dimensions"
  return (spec,t)

def verify (p : Profile) (sample : Json) (record : String) (proofs : Array ByteArray) : V Unit := do
  let i := p.files
  let chosen := some (norm sample)
  unless Witness.recordDraw record == chosen do throw "different sample"
  let (spec,t) ← setup p sample
  let statement := Setup.ofCircuit t
  _root_.Flock.verify spec #[statement] record proofs
  let parsed := ProvedScope.circuitOf i.tags i.circuitFile i.tables
  let ks := if i.tags.hiddenOutputs then parsed else HmOut.parse i.tags i.circuitFile i.tables
  Refusals.after (ProvedScope.checkOf parsed i.tags false i.publicFile i.count false false)
    false false i.tags i.tags #[statement.m] chosen (pure ()) i.program parsed ks
    (i.program.map ProvedScope.programDigest) record (pure ()) false i.publicFile i.count (some (coins i))

/-- Rust runs the internal Flock rounds, including the verifier's challenges.
    The enclosing Lean protocol replays the two terminal replies. Decode their
    stream and repetition numbers before checking the original session. -/
def decode (p : Profile) {n : Nat} (frames : Bits (8*n) × Bits (8*n)) :
    V (Array ByteArray) := do
  let read := decodeProof n p.files.tags.table
  return #[← read 0 frames.1,← read 1 frames.2]

def check (p : Profile) (sample : Json) (record : String) {n : Nat}
    (frames : Bits (8*n) × Bits (8*n)) : V Unit :=
  (decode p frames).bind (verify p sample record)

end Verity.Flock.Plain
