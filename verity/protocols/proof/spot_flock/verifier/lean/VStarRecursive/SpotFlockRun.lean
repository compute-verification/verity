/-
SPOT over Flock as a spec: `Spot.RunSpec.spec` at `VStar.FlockRun.spec`. The level's coins sample the units of the
registered population, and Flock's run proves the statement at that sample.
-/
module

public import Spot.RunSpec
public import VStarRecursive.FlockRun
meta import Spot.RunSpec
meta import VStarRecursive.FlockRun

@[expose] public section

namespace VStar.SpotFlockRun

open Lean (Json)
open Flock
open Spot.RunSpec (Sampled)

/-- SPOT's statement: Flock's at no sample, with its shape at the level's sample size (`FlockRun.statementOf`), and the
registered population's size. -/
structure Statement where
  flock : FlockRun.Statement
  population : Nat
  deriving Inhabited

def Statement.toJson (x : Statement) : Json := x.flock.toJson.setObjVal! "population" (Lean.toJson x.population)

def decodeStatement (j : Json) : V Statement := do
  let flock ← FlockRun.decodeStatement j
  if flock.sample.isSome then throw "statement.sample: SPOT's statement has no sample; the level's coins make it"
  pure ⟨flock, ← J.nat j "population" "statement"⟩

/-- A record's `unit_draw` for the subset `units` of `population`. -/
def sampleOf (population : Nat) (units : Array Nat) : Json :=
  Json.mkObj [("k", Lean.toJson units.size), ("law", Json.str "subset"), ("population", Lean.toJson population),
    ("units", Json.arr (units.map fun (u : Nat) => (u : Json)))]

/-- Flock's statement at the units the last level sampled; at no level, Flock's at no sample. -/
def statement (x : Statement) (left : Array Sampled) : FlockRun.Statement :=
  match left.back? with
  | some last => { x.flock with sample := some (sampleOf x.population last.units) }
  | none => x.flock

/-- SPOT's statement of the files `files` for a level of `k` units under the setup `setup`: the population is the
setup's at no sample, and the shape is the setup's at the first `k` units, as at every subset of `k`. -/
def statementBy (setup : FlockRun.SetupOf) (pp : FlockRun.Params) (files : Array (String × ByteArray)) (k : Nat) :
    V Statement := do
  let population := (← FlockRun.setupBy setup pp files none).2.n
  if k == 0 || k > population then throw s!"a level of {k} units of a population of {population}"
  let x ← FlockRun.statementBy setup pp files (some (sampleOf population (Array.range k)))
  pure ⟨{ x with sample := none }, population⟩

def statementOf : FlockRun.Params → Array (String × ByteArray) → Nat → V Statement := statementBy FlockRun.zkSetup

/-- The population SPOT's levels must sample among (`Spot.RunSpec.POPULATION`): the statement's. -/
def population (x : Statement) : Option Nat := some x.population

/-- What SPOT's level commits to (`Spot.RunSpec.COMMITMENT`): the SHA-512 of the statement's public file, the registered
population's instances, before any coin. -/
def commitment (x : Statement) : Option ByteArray :=
  (x.flock.files.find? (·.name == "public")).map (·.sha512)

def spec : Core.Spec := Spot.RunSpec.spec FlockRun.spec statement (fun (_ : Unit) _ => ()) population commitment

def hosted : Core.Hosted :=
  Spot.RunSpec.hosted FlockRun.hosted statement (fun (_ : Unit) _ => ()) decodeStatement (fun _ => pure ()) population
    commitment

/-- SPOT over Flock's run with every coin the verifier's device's: the level's (`Spot.RunSpec.Coins.device`) and the
coin tree's (`FlockRun.deviceSpec`). -/
def deviceSpec : Core.Spec :=
  Spot.RunSpec.specBy .device FlockRun.deviceSpec statement (fun (_ : Unit) _ => ()) population commitment

def deviceHosted : Core.Hosted :=
  Spot.RunSpec.hostedBy .device FlockRun.deviceHosted statement (fun (_ : Unit) _ => ()) decodeStatement
    (fun _ => pure ()) population commitment

#guard spec.id == s!"spot({FlockRun.ID})" && spec.parties == [.prover, .verifier]
#guard (sampleOf 32 #[3, 9]).compress == "{\"k\":2,\"law\":\"subset\",\"population\":32,\"units\":[3,9]}"
#guard (statement ⟨default, 32⟩ #[⟨.empty, #[1, 4]⟩]).sample.map (·.compress) == some (sampleOf 32 #[1, 4]).compress
#guard (statement ⟨default, 32⟩ #[]).sample.isNone
#guard deviceSpec.id == s!"spot/device({FlockRun.ID_DEVICE})" && deviceSpec.parties == [.prover, .verifier]
private def FOUR : FlockRun.Statement :=
  { (default : FlockRun.Statement) with files := #["circuit", "public", "partition", "program"].map (⟨·, 0, .empty⟩) }

#guard Spot.RunSpec.levelsReason [⟨64, 3, .subset 1⟩] (population ⟨FOUR, 2⟩) == some Spot.RunSpec.POPULATION
#guard (decodeStatement (Statement.toJson ⟨FOUR, 2⟩)).isOk
#guard (commitment ⟨FOUR, 2⟩).map (·.size) == some 0
#guard Spot.RunSpec.commitmentReason (commitment ⟨FOUR, 2⟩) #[⟨⟨#[7]⟩, #[0]⟩] == some Spot.RunSpec.COMMITMENT
#guard (decodeStatement (Statement.toJson ⟨{ FOUR with sample := some (sampleOf 2 #[0]) }, 2⟩)).isOk == false

end VStar.SpotFlockRun
