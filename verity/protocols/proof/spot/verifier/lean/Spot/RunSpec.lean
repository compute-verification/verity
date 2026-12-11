module

public import CoreProtocol.Host
public import Spot.Draw
public import Spot.Levels
public import Spot.OneStage
meta import Spot.OneStage

/-!
# SPOT's run as a spec

SPOT over the spec `X` of any argument system: at each level the prover commits and the verifier's coins sample the
level's units, `X` runs once on the statement the samples make, and the verifier's bit is that run's.
-/

@[expose] public section

namespace Spot.RunSpec

open Lean (Json)
open Flock (V)
open Core (Party Held Message Order Spec Hosted)

/-- A level: how many units its coins sample among and their sampling design, both fixed before any coin, and the
length of the prover's commitment at it. -/
structure Level where
  /-- Bytes in the prover's commitment. -/
  commitment : Nat
  population : Nat
  design : Flock.Draw.SamplingDesign

/-- What a level leaves: the prover's commitment, and the units the verifier's coins sample. -/
structure Sampled where
  commitment : ByteArray
  units : Array Nat

structure Params (Inner : Type) where
  /-- The levels, the coarsest first. -/
  levels : List Level
  /-- The argument system's own. -/
  inner : Inner

/-- The coins the verifier flips at a level: the bytes its sample reads where no stream runs out
(`Flock.Draw.drawWith`). -/
def Level.coins (l : Level) : Nat :=
  match l.design with
  | .subset k => 2 * k * Flock.Draw.width l.population + 64
  | .bernoulli _ den => 2 * l.population * Flock.Draw.width den + 64
  | .stratified _ strata => strata.foldl (fun n s => n + s.need) 0
  | .work _ strata => strata.foldl (fun n s => n + s.toStratum.need) 0

/-- The prover's device's function that gives a level's commitment, of `asked`. -/
def COMMIT : String := "commit"

/-- What the prover's device is handed for a level's commitment: the units sampled at each level before it, as
`{"sampled": [[unit, ...], ...]}`. -/
def asked (before : Array Sampled) : ByteArray :=
  (Json.mkObj [("sampled", .arr (before.map fun s => .arr (s.units.map fun (u : Nat) => (u : Json))))]).compress.toUTF8

/-- Where a level's coins come from. -/
inductive CoinsFrom where
  /-- The verifier flips them. -/
  | own
  /-- The verifier's device, the challenger: its family's coins opened after the prover's commitment (`COINS`). -/
  | device
  deriving BEq, Inhabited

/-- The verifier's device's function that gives a level's coins, of `{"after", "n"}`: the first `n` bytes of its
family's coins opened after `after`, the prover's commitment at the level. -/
def COINS : String := "coins"

/-- What the verifier hands its device for a level's coins (`COINS`). -/
def coinsAsked (commitment : ByteArray) (n : Nat) : ByteArray :=
  (Json.mkObj [("after", Json.str (Flock.hexOf commitment)), ("n", Lean.toJson n)]).compress.toUTF8

/-- The verifier's coins at level `l`, after the prover's commitment `commitment`: its own flips, or its device's. -/
def coinsMessage {W : Type} (src : CoinsFrom) (parties : List Party) (l : Level) (commitment : Option ByteArray) :
    Message W :=
  match src with
  | .own => .random .verifier (parties.erase .verifier) l.coins
  | .device => { sender := .verifier, receivers := parties.erase .verifier, size := l.coins, program := some COINS,
                 compute := fun _ => pure (coinsAsked (commitment.getD .empty) l.coins) }

def UNREAD : String := "spot: the order does not read a level's commitment and its coins"

def REJECTED : String := "spot: the run on the sample is rejected"

def sampleRefusal (why : String) : String := s!"spot: a level's coins give no sample: {why}"

/-- Why any count of levels but one is refused: an audit samples at least one level (`levels-not-positive`, the name
main's `Sampled.levelsOf` refuses it by), and no soundness theorem covers the accept of a run at more. -/
def levelsRefusal (levels : Nat) : String :=
  if levels == 0 then "levels-not-positive: the parameters name no level: an audit samples at least one level"
  else if levels == 2 then Levels.TWO_LEVELS_REFUSED
  else s!"levels-not-proved: the parameters name {levels} levels, and an audit is accepted at one level"

def POPULATION : String := "spot-population: a level's population is not the statement's"

/-- The refusal of the levels `levels` before any message, where the statement names its population `population`: any
count of levels but one (`levelsRefusal`), or a level among a population other than the statement's (`POPULATION`). -/
def levelsReason (levels : List Level) (population : Option Nat) : Option String :=
  if levels.length != 1 then some (levelsRefusal levels.length)
  else if levels.any fun l => population.any (· != l.population) then some POPULATION
  else none

def COMMITMENT : String := "spot-commitment: a level's commitment is not the statement's"

/-- The refusal of the levels' commitments `left` where the statement binds each to `bound`: one of them other than
it (`COMMITMENT`); none where the statement binds none. -/
def commitmentReason (bound : Option ByteArray) (left : Array Sampled) : Option String :=
  if left.any fun s => bound.any (· != s.commitment) then some COMMITMENT else none

/-- What the levels left, each commitment the message the prover holds at its level's place, where it holds one. -/
def own (before : Array Sampled) (held : Held) : Array Sampled :=
  before.mapIdx fun i s => { s with commitment := ((held[2 * i]?.join).map (·.bytes)).getD s.commitment }

/-- **SPOT's order at `levels`**, after the levels that left `before`. At a level the prover's device commits
(`COMMIT`), and the verifier then sends the level's coins (`coinsMessage`): they sample the level's units
(`Draw.sampleUnits`). After the last level there is one run of `X`, on the statement `statement` gives of what the
levels left, where the prover's input is `input` of it with the commitments the prover itself holds (`own`). The
verifier's bit is that run's, once each level's commitment is the one `bound` reads from the statement, where it
reads one (`commitmentReason`). Where the order cannot read a level's two messages, which it can among a prover and a
verifier, the verifier refuses. -/
def levelsOrderBy (src : CoinsFrom) (X : Spec) {S W : Type} (statement : S → Array Sampled → X.Statement)
    (input : W → Array Sampled → X.Input) (bound : S → Option ByteArray) (parties : List Party) (inner : X.Params) (x : S) :
    List Level → Array Sampled → Order W
  | [], before =>
    .run X.id (fun w held => input w (own before held)) X.parties (X.order inner (statement x before)) <|
      .last fun view => do
        if let some why := commitmentReason (bound x) before then throw why
        if Held.accepts (view.held.extract (2 * before.size) view.held.size) then pure () else throw REJECTED
  | l :: rest, before =>
    .round { sender := .prover, receivers := parties.erase .prover, size := l.commitment, program := some COMMIT,
             compute := fun _ => pure (asked before) }
      fun commitment =>
    .round (coinsMessage src parties l commitment) fun coins =>
      match commitment, coins with
      | some c, some ξ =>
        match Draw.sampleUnits l.design l.population ξ with
        | .ok (units, _) =>
          levelsOrderBy src X statement input bound parties inner x rest (before.push ⟨c, units⟩)
        | .error why => .last fun _ => throw (sampleRefusal why)
      | _, _ => .last fun _ => throw UNREAD

/-- `levelsOrderBy` with the verifier's own coins. -/
def levelsOrder (X : Spec) {S W : Type} (statement : S → Array Sampled → X.Statement)
    (input : W → Array Sampled → X.Input) (parties : List Party) (inner : X.Params) (x : S) :
    List Level → Array Sampled → Order W :=
  levelsOrderBy .own X statement input (fun _ => none) parties inner x

/-- **SPOT over `X`**, written once for every argument system's spec. Its statement is of type `S` and its prover's
input of type `W`; `statement` and `input` give `X`'s from them and from what the levels left. Its order is
`levelsOrder` at the parameters' levels. Any count of levels but one, or a level among a population other than the
one `population` reads from the statement, is the verifier's refusal by name (`levelsReason`), before any message.
`commitment` reads from the statement the bytes each level's commitment must be, where it binds them. -/
def specBy (src : CoinsFrom) (X : Spec) {S W : Type} (statement : S → Array Sampled → X.Statement)
    (input : W → Array Sampled → X.Input) (population : S → Option Nat := fun _ => none)
    (commitment : S → Option ByteArray := fun _ => none) : Spec :=
  let parties := (Party.prover :: .verifier :: X.parties).eraseDups
  { id := match src with
      | .own => s!"spot({X.id})"
      | .device => s!"spot/device({X.id})"
    Params := Params X.Params
    Statement := S
    Input := W
    parties
    order := fun pp x =>
      match levelsReason pp.levels (population x) with
      | some why => .last fun _ => throw why
      | none => levelsOrderBy src X statement input commitment parties pp.inner x pp.levels #[] }

/-- SPOT over `X` with the verifier's own coins (`specBy`). -/
def spec (X : Spec) {S W : Type} (statement : S → Array Sampled → X.Statement)
    (input : W → Array Sampled → X.Input) (population : S → Option Nat := fun _ => none)
    (commitment : S → Option ByteArray := fun _ => none) : Spec :=
  specBy .own X statement input population commitment

/-- A level from its text, `{"commitment", "population", "design"}`, its design a one-stage sampling design's object
(`Draw.flockSamplingDesign`). -/
def levelOfText (j : Json) : V Level := do
  let population ← Flock.J.nat j "population" "level"
  pure { commitment := ← Flock.J.nat j "commitment" "level", population,
         design := ← Draw.flockSamplingDesign (← Flock.J.get j "design" "level") population }

/-- A level from its text (`levelOfText`), its design one main's check covers (`OneStage.coveredDesign`: no Bernoulli
one, at any rate). -/
def levelOf (j : Json) : V Level := do
  let l ← levelOfText j
  pure { l with design := ← OneStage.coveredDesign l.design }

/-- SPOT over a spec with its texts: the parameters are `{"levels": [level, ...], "inner": X's}`. -/
def hostedBy (src : CoinsFrom) (X : Hosted) {S W : Type} (statement : S → Array Sampled → X.spec.Statement)
    (input : W → Array Sampled → X.spec.Input) (read : Json → V S) (given : ByteArray → V W)
    (population : S → Option Nat := fun _ => none) (commitment : S → Option ByteArray := fun _ => none) : Hosted where
  spec := specBy src X.spec statement input population commitment
  params j := do
    pure { levels := (← (← Flock.J.arr j "levels" "spot").mapM levelOf).toList
           inner := ← X.params (← Flock.J.get j "inner" "spot") }
  statement := read
  input := given

/-- SPOT over a spec with its texts, with the verifier's own coins (`hostedBy`). -/
def hosted (X : Hosted) {S W : Type} (statement : S → Array Sampled → X.spec.Statement)
    (input : W → Array Sampled → X.spec.Input) (read : Json → V S) (given : ByteArray → V W)
    (population : S → Option Nat := fun _ => none) (commitment : S → Option ByteArray := fun _ => none) : Hosted :=
  hostedBy .own X statement input read given population commitment

#guard levelsReason [⟨64, 4, .subset 1⟩] (some 5) == some POPULATION
#guard levelsReason [⟨64, 4, .subset 1⟩] (some 4) == none && levelsReason [⟨64, 4, .subset 1⟩] none == none
#guard levelsReason [] (some 4) == some (levelsRefusal 0)
#guard commitmentReason (some ⟨#[1]⟩) #[⟨⟨#[2]⟩, #[0]⟩] == some COMMITMENT
#guard commitmentReason (some ⟨#[1]⟩) #[⟨⟨#[1]⟩, #[0]⟩] == none && commitmentReason none #[⟨⟨#[2]⟩, #[0]⟩] == none

private def levelText (l : Level) : Json :=
  Json.mkObj [("commitment", Lean.toJson l.commitment), ("population", Lean.toJson l.population),
    ("design", l.design.toJson)]

#guard match levelOf (levelText ⟨64, 4, .bernoulli 1 2⟩), OneStage.coveredDesign (.bernoulli 1 2) with
  | .error e, .error refused => e == refused
  | _, _ => false
#guard (levelOf (levelText ⟨64, 4, .subset 1⟩)).isOk

end Spot.RunSpec
