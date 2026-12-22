import evidence.Constructions.Accounting.PearlPlusMaterialization

/-! Run the reference checker's single-tile test instance with and
without a served output. These test parameters always earn zero credit. -/
open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus Verity.PearlPlus

private def runCase (label : String) (manifest : Json) (o : TileOpening)
    (expected : TileOutcome) : IO Unit := do
  let answer := check {testRun with manifests := [manifest]} (fun _ _ => .ok o)
  let [v] := answer.verdicts | throw (IO.userError s!"{label}: no tile {answer.reason}")
  unless v.outcome == expected && answer.accept == (expected == .pass) &&
      answer.work.map (·.credited) == (if expected == .pass then some 0 else none) do
    throw (IO.userError s!"{label}: {repr v.outcome}, credit {answer.work.map (·.credited)}")
  IO.println s!"{label}: {repr v.outcome}, credit {answer.work.map (·.credited)}"

-- A short final chunk per row and a short final segment across rows.
private def layout : IO Unit := do
  let c := Array.range 33
  let u := c.map (· + 100)
  let row := Words.le32s (c.extract 0 32 ++ u.extract 0 32 ++ #[32,132])
  let bytes := payload ⟨Array.replicate 4 c, Array.replicate 4 u⟩
  let [a,b] := segments bytes | throw (IO.userError "segment count")
  unless bytes == row ++ row ++ row ++ row && a.size == 1152 && b.size == 160 &&
      a.extract 128 a.size ++ b.extract 128 b.size == bytes do
    throw (IO.userError "chunk or segment layout")
  IO.println "4 × 33 words per array. Segments carry 1024 and 32 data bytes."

-- The reference test uses a bare source. Holding a record checks the
-- commitment and source for consistency. This test has no trusted clock.
private def commitment : IO Unit := do
  let root := Flock.Sha512.hash (runMessage testPlan.passes)
  let held : CoinRecord := {commitment := root, source := testPlan.source}
  let input := {testRun with held := some held, source := none}
  let .ok pl := plan input | throw (IO.userError "held commitment")
  unless testRun.held.isNone && pl.root == root && pl.source == testPlan.source do
    throw (IO.userError "coin record")
  let changed := {held with commitment := root.set! 0 (root[0]! ^^^ 1)}
  let .error r := plan {input with held := some changed}
    | throw (IO.userError "changed commitment")
  unless r.refused == some AFTER_COIN do throw (IO.userError "unexpected refusal")
  IO.println "Matching coin record passed planning. A one-bit change to its commitment failed."

def main : IO Unit := do
  layout
  commitment
  let calls ← IO.ofExcept (testManifest.getObjVal? "matmuls")
  let call ← IO.ofExcept (calls.getArrVal? 0)
  let manifest := fun x => testManifest.setObjVal! "matmuls" (.arr #[x])
  runCase "Y checked" testManifest testOpening .pass
  let withoutY := Json.obj ((← IO.ofExcept call.getObj?).erase "y")
  let empty := {testOpening with y := .ok []}
  let standalone := checkTile {testPass with yRoots := [none]} (.ok testNoise) 0 empty
  unless standalone == .pass do throw (IO.userError "standalone tile")
  let answer := check {testRun with manifests := [manifest withoutY]} (fun _ _ => .ok empty)
  unless !answer.accept && answer.plan.isNone && answer.work.isNone &&
      answer.reason == some "ValueError: matmul 0: a credited call commits no y root" do
    throw (IO.userError s!"missing root: {answer.reason}")
  IO.println "No Y root on a credited call passes the tile alone and fails before sampling."
  runCase "Y opening absent" testManifest empty (.fail "y opening")
  -- Bind the altered word to its own valid tree, so the arithmetic decides.
  let value := testRowY.set! 2 (testRowY[2]! ^^^ 1) ++ zeroSalt
  let domain ← IO.ofExcept (rowsDomain (yBinding testSalt 0) 0 1 HM96 false)
  let root ← IO.ofExcept (domain.root ROW_SCHEMA #[value])
  let changed := call.setObjVal! "y" (Json.mkObj [("root", .str (hex root))])
  runCase "Y differs by one bit" (manifest changed)
    {testOpening with y := .ok [⟨0,value,[]⟩]} (.fail "y[0, 0] is not the unscale of the tile's U")
