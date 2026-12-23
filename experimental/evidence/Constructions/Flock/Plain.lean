import Flock.Refusals
import Flock.WitnessZk
import Flock.ZkServer.Coins
import Lean.Elab.SyntheticMVars
import Lean.Meta.Transform
import evidence.Constructions.Flock.Frames
import verity.protocols.Message

/- One plain circuit table, using the reference verifier's setup and
   refusals. The parent supplies the statement and the verifier's record.
   This module has no sampling algorithm, scheduler or file IO. -/
namespace Verity.Flock

/-- `inlined% f o x` elaborates `f o x` and unfolds it in place: f's body, at
    the fields of the operations o. TEMPORARY. It exists only so that a proof
    written against a plain definition unfolds it to the same term as before
    the masked profile shared its body. Each definition that uses it has a
    `rfl` bridge to the shared one. Once the proofs are about the shared
    ones, delete it and the definitions that use it. -/
elab "inlined% " t:term : term <= expected => do
  let e ← Lean.Elab.Term.elabTermEnsuringType t expected
  Lean.Elab.Term.synthesizeSyntheticMVarsNoPostponing
  let some body ← Lean.Meta.unfoldDefinition? (← Lean.instantiateMVars e)
    | throwError "not the application of a definition"
  -- a field of a constant structure is its value
  let body ← Lean.Meta.transform body (pre := fun e => do
    let .const f _ := e.getAppFn | return .continue
    let some i ← Lean.getProjectionFnInfo? f | return .continue
    let args := e.getAppArgs
    unless !i.fromClass && i.numParams < args.size && args[i.numParams]!.isConst do return .continue
    let some s ← Lean.Meta.unfoldDefinition? args[i.numParams]! | return .continue
    unless s.isAppOf i.ctorName do return .continue
    return .visit (Lean.mkAppN s.getAppArgs[i.numParams+i.i]! (args.extract (i.numParams+1) args.size)).headBeta)
  Lean.Core.betaReduce body

namespace Plain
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

/-- The session's one table. `tags` are the session's, from the statement's. -/
def setupWith (zk : Bool) (tags : Witness.Inputs → Tags) (p : Profile) (sample : Json) :
    V (SessionSpec × Stmt) := do
  let i := p.files
  let parsed := ProvedScope.circuitOf (tags i) i.circuitFile i.tables
  let (spec, #[t]) ← Refusals.setup TemplateQuery.Desc.parse Program.decode zk false parsed (tags i)
    i.circuitFile i.publicFile .empty (coins i) i.tables i.count (some (norm sample)) i.partition i.program
    none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ())
    | throw "expected one table"
  unless shape spec t == p.dimensions do throw "different proof dimensions"
  return (spec,t)

def setup (p : Profile) (sample : Json) : V (SessionSpec × Stmt) :=
  inlined% setupWith false (fun i => i.tags) p sample

theorem setup_eq : setup = setupWith false (fun i => i.tags) := rfl

/-- Whether two samples have one canonical text, or neither is there.
    `Json`'s `==` is a partial function, which no proof evaluates. -/
def sameSample : Option Json → Option Json → Bool
  | none, none => true
  | some a, some b =>
    match canon a, canon b with
    | .ok x, .ok y => x == y
    | _, _ => false
  | _, _ => false

theorem sameSample_iff (a b : Option Json) : sameSample a b = true ↔
    (a = none ∧ b = none) ∨ ∃ x y text, a = some x ∧ b = some y ∧ canon x = .ok text ∧ canon y = .ok text := by
  constructor
  · intro h
    match a, b with
    | none, none => exact .inl ⟨rfl,rfl⟩
    | some x, some y =>
      cases e : canon x with
      | error _ => simp [sameSample, e] at h
      | ok s =>
        cases f : canon y with
        | error _ => simp [sameSample, e, f] at h
        | ok t =>
          simp only [sameSample, e, f, beq_iff_eq] at h
          exact .inr ⟨x,y,s,rfl,rfl,e,h ▸ f⟩
    | none, some _ => cases h
    | some _, none => cases h
  · rintro (⟨rfl,rfl⟩ | ⟨x,y,text,rfl,rfl,e,f⟩)
    · rfl
    · simp [sameSample, e, f]

/-- The verdict of `check` on the session's one table, then the refusals of
    the deployed command, in its order. `files` refuses the form of the files. -/
def verifyWith (zk : Bool) (tags : Witness.Inputs → Tags)
    (check : SessionSpec → Array Setup → String → Array ByteArray → V Unit)
    (files : V Circuit → Witness.Inputs → V Unit)
    (p : Profile) (sample : Json) (record : String) (proofs : Array ByteArray)
    (setup : Profile → Json → V (SessionSpec × Stmt) := setupWith zk tags) : V Unit := do
  let i := p.files
  let chosen := some (norm sample)
  unless sameSample (Witness.recordDraw record) chosen do throw "different sample"
  let (spec,t) ← setup p sample
  let statement := Setup.ofCircuit t
  check spec #[statement] record proofs
  let parsed := ProvedScope.circuitOf (tags i) i.circuitFile i.tables
  let ks := if (tags i).hiddenOutputs then parsed else HmOut.parse (tags i) i.circuitFile i.tables
  Refusals.after (ProvedScope.checkOf parsed (tags i) zk i.publicFile i.count false false)
    zk false (tags i) i.tags #[statement.m] chosen (pure ()) i.program parsed ks
    (i.program.map ProvedScope.programDigest) record (files ks i) zk i.publicFile i.count (some (coins i))

def verify (p : Profile) (sample : Json) (record : String) (proofs : Array ByteArray) : V Unit :=
  inlined% verifyWith false (fun i => i.tags) _root_.Flock.verify (fun _ _ => pure ()) p sample record proofs setup

theorem verify_eq (p : Profile) (sample : Json) (record : String) (proofs : Array ByteArray) :
    verify p sample record proofs =
      verifyWith false (fun i => i.tags) _root_.Flock.verify (fun _ _ => pure ()) p sample record proofs := rfl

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

end Plain
end Verity.Flock
