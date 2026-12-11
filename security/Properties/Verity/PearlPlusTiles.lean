module

public import CoreProtocol.Blobs
public import PouwPearlPlus.Protocol

/-!
# Pearl+'s check in the game: each tile opened from the blobs its evidence names

Pearl+'s check in the game is the code's `PouwVerifier.PearlPlus.check` on the code's plan, under Pearl+'s id, parameters,
commitment, digest and published outputs, read from either of two evidence forms: each pass's files by their SHA-512,
which the code's check reads (`PouwVerifier.PearlPlus.Protocol.checkBlobs`), or each tile's files by their blobs' indices
in what the prover sent, as the list's runs of the unit hold them, one run per (pass, position).
-/

@[expose] public section

namespace Verity.PearlPlusTiles

open Core PouwVerifier.PearlPlus
open Lean (Json)
open Flock (V)

/-- One tile's files: tile `tile` of pass `pass`, and for each path its manifest names the index of its blob among those
the prover sent. -/
structure TileFiles where
  pass : Nat
  tile : Nat
  files : List (String × Nat)

/-- Pearl+'s evidence in the game: each pass's files by SHA-512 (the code's), or each tile's by blob index. -/
inductive Evidence where
  | passes (e : Protocol.Evidence)
  | tiles (ts : List TileFiles)

/-- One tile's files from `{"files":[{"blob":N,"path":P},...],"pass":I,"tile":T}`. -/
def tileFilesOf (j : Json) : V TileFiles := do
  let pass ← j.getObjValAs? Nat "pass"
  let tile ← j.getObjValAs? Nat "tile"
  let fs ← j.getObjValAs? (Array Json) "files"
  let files ← fs.toList.mapM fun f => do pure ((← f.getObjValAs? String "path"), (← f.getObjValAs? Nat "blob"))
  pure { pass, tile, files }

/-- The evidence: the code's form where it decodes (`Protocol.evidenceOf`), else `{"tiles":[...]}`, each tile's files. -/
def evidenceOf (b : ByteArray) : V Evidence :=
  match Protocol.evidenceOf b with
  | .ok e => pure (.passes e)
  | .error _ => do
    let j ← canonicalJson b
    let ts ← j.getObjValAs? (Array Json) "tiles"
    .tiles <$> ts.toList.mapM tileFilesOf

/-- Tile `tid` of pass `i`'s file at manifest entry `spec`: the blob its evidence names for the entry's path, `held` to
the entry; the first entry of `ts` for the tile is its files. -/
def tileFile (ts : List TileFiles) (bs : Blobs) (i tid : Nat) (spec : Json) : Except String ByteArray := do
  let some t := ts.find? (fun t => t.pass == i && t.tile == tid) | throw s!"pass {i} tile {tid}: no files"
  let f := (str? spec "path").getD ""
  let some n := t.files.lookup f | throw s!"FileNotFoundError: {f}"
  let some (_, b) := bs.entries[n]? | throw s!"{f}: no blob {n}"
  held spec b

/-- The opener on each tile's files: tile `tid` of pass `i` opens from the blobs `tileFile` reads for it. -/
def opener (c : Protocol.Commitment) (ts : List TileFiles) (bs : Blobs) (pl : Plan) (i tid : Nat) :
    Except String TileOpening :=
  opening (c.manifests.getD i .null) pl.passes[i]! (tileFile ts bs i tid) tid

/-- **Pearl+'s check on each tile's files**: `plan` on the input the code reads (`Protocol.inputOf`), and the code's
`check` on that plan at the opener on each tile's files (`opener`); it accepts with the credit `check` publishes and the
code's profile where `check` accepts with one, and rejects otherwise. -/
def checkTiles (p : Protocol.Params) (c : Protocol.Commitment) (ts : List TileFiles) (bs : Blobs) :
    Outcome Credit Protocol.Profile :=
  let i := Protocol.inputOf p c
  match plan i with
  | .error r => .reject r.reason
  | .ok pl =>
    let ans := check i (opener c ts bs pl)
    match ans.accept, ans.work with
    | true, some w => .accept w { draws := p.draws, drawn := pl.drawn, passes := pl.passes.length }
    | _, _ => .reject (ans.reason.getD "the run is not accepted")

/-- **Pearl+'s check in the game**, on either evidence form: on each pass's files it is the code's check,
`Protocol.checkBlobs`, outcome for outcome; on each tile's files it is `checkTiles`. Either way it accepts only where
the code's `check` on the code's plan accepts at an opener reading the prover's blobs, with the credit `check` states. -/
def checkBlobs (p : Protocol.Params) (c : Protocol.Commitment) : Evidence → Blobs → Outcome Credit Protocol.Profile
  | .passes e, bs => Protocol.checkBlobs p c e bs
  | .tiles ts, bs => checkTiles p c ts bs

/-- **Pearl+'s run verdict in the game**: the code's Pearl+ protocol (`PouwVerifier.PearlPlus.Protocol.protocol`) with
`checkBlobs` and its evidence in place of the code's; its id, parameters, commitment, digest and published outputs are
the code's. -/
def protocol : BlobProtocol where
  id := Protocol.protocolId
  Params := Protocol.Params
  Commitment := Protocol.Commitment
  Evidence := Evidence
  Public := Credit
  Profile := Protocol.Profile
  params := Protocol.paramsOf
  commitment := Protocol.commitmentOf
  evidence := evidenceOf
  digest := Protocol.Commitment.digest
  check p c e := checkBlobs p c e Blobs.empty
  checkBlobs := checkBlobs
  publicJson := Protocol.publicJson
  profileJson := Protocol.profileJson

end Verity.PearlPlusTiles
