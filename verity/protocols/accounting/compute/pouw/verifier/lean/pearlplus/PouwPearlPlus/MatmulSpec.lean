/-
PoUW of one matrix multiplication as a spec: the prover's device sends the files that the stated tiles of one matrix
multiplication of a pass open from, and the verifier's last round checks each tile (`checkTile`) on them.
-/
module

public import PouwPearlPlus.Open
public import CoreProtocol.ProtocolSpec
meta import PouwPearlPlus.Open
meta import CoreProtocol.ProtocolSpec

@[expose] public section

namespace PouwVerifier.PearlPlus.MatmulSpec

open Lean (Json)
open Flock (V)
open Core (Order Spec)

def ID : String := "verity/pouw/pearl-plus/matmul/v1"

/-- The prover's device's function the spec names: of canonical JSON `{"manifest", "paths"}`, the SHA-512 (hex) of the
pass's manifest as canonical JSON and the paths beside it, it gives those files, each after its length
(`Core.Protocol.frame`). -/
def FILES : String := "files"

/-- What a run of one matrix multiplication states: the pass's manifest, the pass as loaded, the matrix multiplication's
position in it, the tiles of it to open, and which of those are over their inert-work bound. -/
structure Statement where
  manifest : Json
  pass : Pass
  position : Nat
  tiles : List Nat
  over : List Nat

def pathOf (spec : Json) : String := (str? spec "path").getD ""

/-- The manifest entries of the files the tiles open from: `filesOf` of each tile in order, each path once. -/
def entries (x : Statement) : List Json :=
  (x.tiles.flatMap (filesOf x.manifest x.pass)).foldl
    (fun out spec => if out.any (pathOf · == pathOf spec) then out else out ++ [spec]) []

def text (j : Json) : V ByteArray := do pure (← Flock.canon j).toUTF8

/-- What the device's function `FILES` is given. -/
def request (x : Statement) : V ByteArray := do
  text (Json.mkObj [("manifest", .str (Flock.hexOf (Flock.Sha512.hash (← text x.manifest)))),
    ("paths", .arr ((entries x).map fun e => .str (pathOf e)).toArray)])

def FRAMED : String := "matmul: the files are not one for each file the tiles open from"

def NO_MATMUL (pos : Nat) : String := s!"matmul: the pass has no matrix multiplication {pos}"

def ELSEWHERE (tid pos : Nat) : String := s!"tile {tid}: it is not of matrix multiplication {pos}"

def SAID_OVER (tid : Nat) : String := s!"tile {tid}: the statement says it is over its inert-work bound, and it is not"

def UNSAID (tid : Nat) (why : String) : String :=
  s!"tile {tid}: {why}: it is over its inert-work bound, and the statement says it is not"

/-- Tile `tid`'s refusal on its outcome: none where it passes, or is over its bound, as the statement says. -/
def reason (x : Statement) (tid : Nat) : TileOutcome → Option String
  | .pass => if x.over.contains tid then some (SAID_OVER tid) else none
  | .overInertBound why => if x.over.contains tid then none else some (UNSAID tid why)
  | .fail why => some s!"tile {tid}: {why}"

/-- **The last round**: the files are one for each of `entries`, and each tile, opened from them (`opening`, each file
`held` to its entry), is of the statement's matrix multiplication and passes `checkTile`, or is over its bound where
the statement says so. The fixed operand's noise is computed once. -/
def check (x : Statement) (files : ByteArray) : V Unit := do
  let es := entries x
  let got ← Core.Protocol.unframe files
  unless got.size == es.length do throw FRAMED
  let byPath := es.map pathOf |>.zip got.toList
  let file (spec : Json) : Except String ByteArray := do
    let some data := byPath.lookup (pathOf spec) | throw s!"FileNotFoundError: {pathOf spec}"
    held spec data
  let some r := x.pass.records[x.position]? | throw (NO_MATMUL x.position)
  let u := r.matmul
  let wn := Words.fixedNoise x.pass.salt ((x.pass.weightRoots.lookup u.weight).getD .empty) u.k
  let bad := x.tiles.filterMap fun tid =>
    match x.pass.tile? tid with
    | some (pos, _, _) =>
      if pos != x.position then some (ELSEWHERE tid x.position)
      else match opening x.manifest x.pass file tid with
        | .error e => some s!"tile {tid}: the prover's files don't open it: {e}"
        | .ok o => reason x tid (checkTile x.pass wn tid o)
    | none => some (ELSEWHERE tid x.position)
  unless bad.isEmpty do throw ("; ".intercalate bad)

/-- **The order**: the prover's device sends the files (`FILES`), and the verifier's bit is `check` of them. -/
def order (x : Statement) : Order Unit :=
  .round { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
           program := some FILES, compute := fun _ => request x } fun _ =>
  .last fun view => check x (view.held.bytes 0)

/-- **PoUW of one matrix multiplication as a spec**: it has no parameters, and the prover is given nothing; its
device holds the pass's files. -/
def spec : Spec where
  id := ID
  Params := Unit
  Statement := Statement
  Input := Unit
  parties := [.prover, .verifier]
  order _ x := order x

/-- One run of `spec` for each matrix multiplication of a family (`Spec.forEach`). -/
def forEach : Spec := spec.forEach

private def toy (tiles over : List Nat) (position : Nat := 0) : Statement :=
  { manifest := Json.mkObj [], pass := default, position, tiles, over }

#guard forEach.id == "forEach(verity/pouw/pearl-plus/matmul/v1)"
-- the files are one message, one for each file the tiles open from
#guard (check (toy [] []) ⟨#[1]⟩).toOption.isNone
#guard match check (toy [] []) (Core.Protocol.frame #[.empty]) with
  | .error why => why == FRAMED
  | .ok _ => false
-- a matrix multiplication the pass does not have
#guard match check (toy [0] []) (Core.Protocol.frame #[]) with
  | .error why => why == NO_MATMUL 0
  | .ok _ => false
-- a tile the pass does not number among its matrix multiplication's
#guard match check { toy [0] [] with pass := { (default : Pass) with records := [default] } } (Core.Protocol.frame #[])
    with
  | .error why => why == ELSEWHERE 0 0
  | .ok _ => false
-- a tile's outcome against what the statement says of its bound
#guard reason (toy [3] []) 3 .pass == none
#guard reason (toy [3] [3]) 3 .pass == some (SAID_OVER 3)
#guard reason (toy [3] [3]) 3 (.overInertBound "x") == none
#guard reason (toy [3] []) 3 (.overInertBound "x") == some (UNSAID 3 "x")
#guard reason (toy [3] [3]) 3 (.fail "y") == some "tile 3: y"

end PouwVerifier.PearlPlus.MatmulSpec
