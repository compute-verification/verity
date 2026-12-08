module

public import Flock.HmRow
public import Flock.Statement
meta import Flock.HmRow

/-!
What a statement keeps without parsing its own output. The keyed coin tree a session reads (`Stmt.coinTree`,
`SessionSpec.coinTree`) is the setup's coins' (`Coins.tree?`), which is what the setup's `Hello` names
(`CoinTree.ofHello (helloOf …)`): the tree's spec for `.tree`, none for a seed's or fresh coins. The public header is
kept as `Flock.norm` of what `JsonParse.parse` read, which has the same value at every key, the same `unit_draw` once `drawn`
puts the sample in, and the same canonical bytes (`publicDigest` hashes those).
-/

@[expose] public section

namespace Flock.Test.CoinsTree

open Lean (Json)

def specs : List CoinTree.Spec :=
  [⟨#["rep0", "rep1"], 3, 64⟩, ⟨#[], 0, 1⟩, ⟨#["a\"b", "ünï", "x"], 20, 65536⟩]

def coinsAll : List Coins := .seed :: .fresh :: specs.map .tree

def helloAt (t : Tags) (c : Coins) (tables : Array String) : String :=
  (helloOf t (ByteArray.mk #[1, 2, 3]) 10 c tables).toOption.getD ""

#guard coinsAll.all fun c => (helloOf Tags.circuitPlainLeaves ByteArray.empty 10 c).toOption.isSome
#guard Tags.all.all fun t => coinsAll.all fun c =>
  [#[t.table], #["t0", "t1", "t2"]].all fun tabs => CoinTree.ofHello (helloAt t c tabs) == c.tree?

def headers : List String :=
  ["{\"format\":\"f\",\"statement\":\"s\",\"instances\":4,\"rows\":false,\"units\":{\"indices\":[0,1,2,3]}}",
   "{\"units\":{\"indices\":[3,2]},\"rows\":false,\"instances\":2,\"statement\":\"s\",\"format\":\"f\",\"z\":{\"b\":1,\"a\":[{\"y\":0,\"x\":null}]}}",
   "{\"m\":1,\"c\":2,\"x\":3,\"a\":4,\"q\":5,\"b\":6,\"k\":7,\"d\":8,\"unit_draw\":{\"law\":\"subset\",\"k\":1}}"]

def keys : List String := ["format", "statement", "instances", "rows", "units", "z", "m", "a", "b", "unit_draw", "none"]

def parsed : List Json := headers.filterMap fun h => (JsonParse.parse h).toOption

#guard parsed.length == headers.length
#guard parsed.all fun j => (canon (Flock.norm j)).toOption == (canon j).toOption && (canon j).toOption.isSome
#guard parsed.all fun j => keys.all fun k => ((Flock.norm j).getObjVal? k).toOption == (j.getObjVal? k).toOption
#guard parsed.all fun j =>
  let d := Json.mkObj [("law", Json.str "subset"), ("population", Lean.toJson (4 : Nat))]
  (((Flock.norm j).setObjVal! "unit_draw" d).getObjVal? "unit_draw").toOption == some d &&
    (canon ((Flock.norm j).setObjVal! "unit_draw" d)).toOption == (canon (j.setObjVal! "unit_draw" d)).toOption

end Flock.Test.CoinsTree
