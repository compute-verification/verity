module

public import Proofs.Constructions.PearlPlus.Prove.Coins
public import Proofs.Constructions.PearlPlus.Prove.Tree
public import Proofs.Constructions.PearlPlus.Prove.Product

/-!
# A pass's manifest and files

A pass is a sequence of calls under one salt. `multiply` computes every call's product and `retain` commits a pass: its
rows, outputs, tiles and records, as the manifest `Load.load` reads and the files its openings come from.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus
open Lean (Json)

/-- A fixed operand B: `n` rows of `k` BF16 words, little-endian, registered under `id`. -/
structure Operand where
  id : Nat
  n : Nat
  k : Nat
  rows : ByteArray

/-- One call: `m` rows of activations, BF16 words as wide as the fixed operand `weight`. -/
structure Call where
  weight : Nat
  m : Nat
  rows : ByteArray

/-- The fixed operands, and each pass's calls. Pass s is round s, and every pass calls every operand. -/
structure Workload where
  operands : List Operand
  passes : List (List Call)

/-- The hiding salts: the operands' rows in sequence, and each pass's leaves in sequence. -/
structure Tapes where
  operands : Tape
  passes : Nat → Tape

/-- What the declaration fixes: the number of samples, and the scheme's instance, the served one unless it is a test. -/
structure Declared where
  draws : Nat
  scheme : Scheme := {}

/-- A table of `rows` rows of `width` BF16 words, zero-padded to `m` rows of `k`. -/
def padded (data : ByteArray) (rows width m k : Nat) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (2 * m * k)
  for i in [0:m] do
    if i < rows then out := out ++ data.extract (2 * width * i) (2 * width * (i + 1))
    let missing := 2 * k * (i + 1) - out.size
    out := out ++ ⟨Array.replicate missing 0⟩
  return out

/-- The committed operands, each with its padded width, and their one root. -/
structure Operands where
  trees : List (Operand × Tree)
  root : ByteArray

def operands (w : Workload) (salts : Tape) : Except String Operands := do
  let mut out := []
  let mut next := 0
  for b in w.operands do
    let first := next
    let k := kUnit b.k
    let t ← rowTree (weightBinding b.id) (-2) b.n k (padded b.rows b.n b.k b.n k) fun i => salts (first + i)
    out := out ++ [(b, t)]
    next := next + b.n
  pure ⟨out, ← weightsRoot (out.map fun (b, t) => (b.id, t.root))⟩

/-- A call computed: its place, its A rows as committed, and its product. -/
structure Computed where
  matmul : Matmul
  real : Nat
  kept : Nat
  a : ByteArray
  product : Product
  deriving Inhabited

/-- Every call's product under the salt. A fixed operand's noise is derived once. -/
def multiply (d : Declared) (w : Workload) (bs : Operands) (salt : ByteArray) : Except String (List (List Computed)) := do
  let noise ← bs.trees.mapM fun (b, t) => do pure (b.id, ← Words.fixedNoise salt t.root (kUnit b.k))
  let align := min d.scheme.tileM 16
  w.passes.zipIdx.mapM fun (calls, s) => calls.zipIdx.mapM fun (c, position) => do
    let some (b, t) := bs.trees.find? (·.1.id == c.weight) | throw s!"no fixed operand {c.weight}"
    let some wn := noise.lookup c.weight | throw s!"no noise for fixed operand {c.weight}"
    let k := kUnit b.k
    let u : Matmul := ⟨← callPlace s position, (c.m + align - 1) / align * align, k, b.n, b.id⟩
    if let some why := d.scheme.domainReason u then throw why
    let a := padded c.rows c.m b.k u.m k
    let wide (rows : ByteArray) (count : Nat) := (List.range count).map (f32Row rows k)
    pure ⟨u, c.m, b.k, a, ← product salt t.root wn u.index k
      (List.range u.m) (wide a u.m) (List.range u.n) (wide t.rows u.n)⟩

def num (n : Nat) : Json := .num ⟨n, 0⟩

def numbers (xs : List Nat) : Json := .arr (xs.map num).toArray

/-- The prover's files, by path. -/
abbrev Files := List (String × ByteArray)

/-- A file's manifest entry. Rows carry no digest: their root binds them. -/
def entry (path : String) (data : ByteArray) (digest : Bool := true) : Json :=
  Json.mkObj ([("path", .str path), ("bytes", num data.size)] ++
    if digest then [("sha256", .str (Flock.hexOf (Flock.Sha256.hash data)))] else [])

/-- A committed table's files at `path`, and its manifest entries. -/
def Tree.files (t : Tree) (path : String) : Files × List (String × Json) :=
  let (r, n, y) := (s!"{path}.rows.bf16", s!"{path}.tree", s!"{path}.salts")
  ([(r, t.rows), (n, t.nodes), (y, t.salts)],
   [("root", .str (hex t.root)), ("rows", entry r t.rows false), ("tree", entry n t.nodes), ("salts", entry y t.salts)])

/-- A pass as the prover keeps it. -/
structure Retained where
  manifest : Json
  files : Files
  deriving Inhabited


/-- Commits one pass. Its leaves take the salts of `salts` in this order: per call A's rows then y's, and last the tiles. -/
def retain (d : Declared) (bs : Operands) (commitment : CoinCommitment) (opening : CoinOpening) (salt : ByteArray)
    (calls : List Computed) (salts : Tape) : Except String Retained := do
  let mut next := 0
  let mut files : Files := []
  let mut matmuls : Array Json := #[]
  let mut records : List UnitRecord := []
  let mut digests : Array ByteArray := #[]
  for c in calls do
    let (u, first) := (c.matmul, next)
    let a ← rowTree (activationBinding salt u.index) u.index u.m u.k c.a fun i => salts (first + i)
    let y ← rowTree (yBinding salt u.index) u.index c.real u.n (← c.product.y c.real) fun i => salts (first + u.m + i)
    let r := c.product.record u c.real c.kept
    let (aFiles, aEntry) := a.files s!"calls/{u.index}"
    let (yFiles, yEntry) := y.files s!"y/{u.index}"
    files := files ++ aFiles ++ yFiles
    matmuls := matmuls.push <| Json.mkObj ([("index", num u.index), ("m", num u.m), ("k", num u.k),
      ("n", num u.n), ("weight", num u.weight), ("real_rows", num r.realRows), ("k_kept", num r.kKept),
      ("excluded_a", numbers r.excludedA), ("root_a", .str (hex a.root)), ("y", Json.mkObj yEntry)] ++
      aEntry.filter (·.1 != "root"))
    records := records ++ [r]
    digests := digests ++ ((d.scheme.tiles u.m u.n).map fun (rows, cols) => Words.leaf (c.product.tile rows cols)).toArray
    next := next + u.m + c.real
  let mut weights : List (String × Json) := []
  for (b, t) in bs.trees do
    let ex := ((records.find? (·.matmul.weight == b.id)).map (·.excludedB)).getD []
    let (bFiles, bEntry) := t.files s!"weights/{b.id}"
    files := files ++ bFiles
    weights := weights ++ [(toString b.id, Json.mkObj ([("n", num b.n), ("k", num b.k), ("excluded_b", numbers ex)] ++ bEntry))]
  let first := next
  let t ← tree (transcriptDomain salt bs.root digests.size HM96) TILE_SCHEMA (join digests) digests fun i => salts (first + i)
  files := files ++ [("leaves", t.rows), ("tree_t", t.nodes), ("salts_t", t.salts)]
  let splits := bs.trees.map fun (b, _) => (b.id, b.k)
  let test := if d.scheme == {} then [] else [("instance", Json.mkObj
    [("k_min", num d.scheme.kMin), ("tile", numbers [d.scheme.tileM, d.scheme.tileN])])]
  pure ⟨Json.mkObj (test ++ [("schema", .str MANIFEST_SCHEMA), ("scheme", .str NAME), ("coins", commitmentJson commitment),
    ("salt_opening", openingJson opening), ("salt", .str (hex salt)), ("weights", Json.mkObj weights),
    ("matmuls", .arr matmuls), ("records_root", .str (hex (recordsRoot salt bs.root splits records))),
    ("commitment", Json.mkObj [("root", .str (hex t.root)), ("count", num digests.size)]),
    ("leaves", entry "leaves" t.rows), ("tree_t", entry "tree_t" t.nodes), ("salts_t", entry "salts_t" t.salts)]), files⟩

end Verity.Constructions.PearlPlus.Prove
