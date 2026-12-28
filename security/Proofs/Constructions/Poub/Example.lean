import Proofs.Constructions.Poub.Graph
import Proofs.Constructions.Poub.Complete

/-!
# PoUB, an honest run of the graph

An honest prover as pure functions (`roots`, `openings`): from the six challenges, every pass's seed, its receipts and
its root; from the closing coins, each window's draw and its openings. Its run through the graph by Core's interpreter is
accepted, at the smallest session the check admits: `P2Session.SESSION`, which the check pins (six windows of four
passes, 1,024 samples a window), over the eight-block store of `Complete.lean`, each pass reading one of its two units,
so 24 receipts, every one sampled. The check is by evaluation (`#guard`), not by the kernel.

Every message crosses the byte boundary (`Boundary.bytes`). The declaration does not: `select` returns the auditor's
params and the held registration and plan, whatever the message. The attester's key is the one that verifies its
signature on this run's close (`signed`): the deployed LMS tree, `2^20` one-time keys, can't be made in an evaluation, so
the key is computed from the signature, as `Complete.lean` does, and declared after.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph.Example

open Rounds Rounds.Execution
open _root_.Poub
open Lean (Json toJson)

def bytes (n k : Nat) : ByteArray := ⟨(Array.range n).map fun i => (i * i + 7 * k + i / 251).toUInt8⟩

/-- The store's eight blocks: `Complete.lean`'s two units. -/
def blocks (j : Nat) : ByteArray := storeOf (fun _ => .empty) Honest.store j

def held : P2Session.Held := ⟨Honest.registration blocks, (Plan.make? #[(0, 1)] 2).getD (Plan.whole 2)⟩

/-- The salt the prover puts under every receipt leaf. Any 192 bytes pass. -/
def salt : ByteArray := bytes SALT_BYTES 3

def hexes (xs : Array ByteArray) : Json := .arr (xs.map fun x => .str (Flock.hexOf x))

def lineOf (j : Json) : ByteArray := (j.compress ++ "\n").toUTF8

/-! ## The honest prover -/

/-- Pass `i`'s receipt leaf under `seed`: each planned unit's receipt, in plan order. -/
def leafOf (seed : ByteArray) : ByteArray :=
  let signs := P2.unitSigns seed held.reg.rows
  (Array.range held.plan.length).foldl (fun b q =>
    let g := held.plan.block q
    b ++ P2.unitReceipt seed g (P2.int32s (P2.unitSketch signs (storeUnit blocks g)))) ByteArray.empty

/-- Every pass's seed, leaf and root, window by window: pass `i`'s seed is the window's challenge, `i` and the root
before it, the registration's digest before the first. -/
def passes (ch : List ByteArray) : List (List (ByteArray × ByteArray × ByteArray)) :=
  ((List.range P2Session.SESSION.windows).foldl (fun (acc : List (List (ByteArray × ByteArray × ByteArray)) × ByteArray) t =>
    let (ps, previous) := (List.range P2Session.SESSION.passes).foldl (fun (acc : List (ByteArray × ByteArray × ByteArray) × ByteArray) i =>
      let seed := _root_.Poub.seed ((ch.getD t .empty).extract 0 Codec.COIN_BYTES) i acc.2
      let leaf := leafOf seed
      let d := treeDomain seed held.plan
      let root := d.root #[d.leaf 0 0 SCHEMA (_root_.Poub.hidden leaf salt)]
      (acc.1 ++ [(seed, leaf, root)], root)) ([], acc.2)
    (acc.1 ++ [ps], previous)) ([], held.reg.digest)).1

/-- **The prover's roots**, a function of the challenges alone: each pass's line `{"root": hex}`. -/
def roots (ch : List ByteArray) : List (List ByteArray) :=
  (passes ch).map (·.map fun (_, _, root) => lineOf (Json.mkObj [("root", .str (Flock.hexOf root))]))

/-- **The prover's openings**, a function of the challenges and the closing coins: for each window the receipts its
coins draw, each with its unit's four blocks and their paths, and its leaf. -/
def openings (ch coins : List ByteArray) : List ByteArray :=
  let ls := Honest.leaves blocks
  (passes ch).zipIdx.map fun (ps, t) =>
    let ds := (receiptSample P2Session.SESSION.samples (coins.getD t .empty)
      (Array.replicate ps.length held.plan.length)).getD #[]
    let opening := fun ((i, q) : Nat × Nat) =>
      let js := (Array.range 4).map (4 * held.plan.block q + ·)
      Json.mkObj [("pass", toJson i), ("position", toJson q), ("blocks", hexes (js.map blocks)),
        ("paths", .arr (js.map fun j => hexes (PousVerifier.Merkle.path ls j))),
        ("leaf", .str (Flock.hexOf ((ps.getD i default).2.1))), ("leaf_salt", .str (Flock.hexOf salt)),
        ("receipt_path", .arr #[])]
    lineOf (Json.mkObj [("openings", .arr (ds.map opening))])

/-! ## The run -/

def challenges : List ByteArray := (List.range 6).map (bytes 64)
def coins : List ByteArray := (List.range 6).map (bytes (Session.sampleBytes 1024 1))

def second : Nat := 10 ^ 9

/-- The attester's device at a key: its clock (each window's roots just after its challenge, its boundary at the
window's length, its close two seconds after), and its signature on a record. -/
def device (key : ByteArray) (sign : ByteArray → ByteArray) : Measurement :=
  { start := 0, root := fun t _ => t * P2Session.SESSION.windowNs + 1,
    boundary := fun t => (t + 1) * P2Session.SESSION.windowNs,
    close := fun t => (t + 1) * P2Session.SESSION.windowNs + 2 * second, key, sign }

def session : ByteArray := bytes 64 9

def request : Json :=
  let S := P2Session.SESSION
  Json.mkObj [("node", .str (Flock.hexOf held.reg.node)), ("deadline_ns", toJson S.deadlineNs),
    ("passes", toJson S.passes), ("samples", toJson S.samples), ("window_ns", toJson S.windowNs),
    ("windows", toJson S.windows)]

def commitment : P2Protocol.Commitment := ⟨held, .empty⟩

/-- A signature at the deployed LMS parameters, and the key it verifies under (`Complete.lean`'s). -/
def signed (record : ByteArray) : Option (ByteArray × ByteArray) := (do
  let I := bytes 16 5
  let k : Lms.PrivateKey := ⟨Lms.deployed, I, bytes 64 7, Array.replicate (2 ^ 20 + 2) (zeros 64)⟩
  let m ← MemoryAttester.memoryAttesterMessage I session record
  let sig ← Lms.signAt k 0 m
  pure (I ++ (← Lms.rootOf Lms.deployed I m sig), sig.encode) : Except String _).toOption

def sign (record : ByteArray) : ByteArray := ((signed record).map (·.2)).getD .empty

/-- The params before the attester's key is declared; the close's record doesn't read the key. -/
def params0 : P2Protocol.Params := ⟨0, request, session, held.reg.root, #[]⟩

/-- The key that verifies the attester's signature on the honest run's close. -/
def key : ByteArray :=
  let e := evidenceOf params0 commitment challenges (roots challenges) coins (openings challenges coins)
    (device .empty sign)
  ((signed (P2Close.closeRecord e.log.size e.close.chain)).map (·.1)).getD .empty

def params : P2Protocol.Params := { params0 with trusted := #[key] }

inductive Ask : Party → Type → Type
  | seed : Ask "attester" Message
  | sample : Ask "attester" Message
  | measurement : Ask "attester" Measurement
  | witness : Ask "prover" Unit

def seedMsg : Message := bitsOf (challenges.foldl (· ++ ·) .empty)
def coinsMsg : Message := bitsOf (frame coins)

def graph : Graph Ask 1 :=
  p2 Boundary.bytes (fun _ => some (params, commitment)) "prover" "attester" "verifier" .witness
    (.seed, seedMsg.length) .sample .measurement
    (fun _ s => (Boundary.bytes.challenges s).map fun ch => bitsOf (frame ((roots ch).map frame)))
    (fun _ s c => do some (bitsOf (frame (openings (← Boundary.bytes.challenges s) (← Boundary.bytes.coins c)))))

def provider : Provider Ask Id := fun q =>
  match q with
  | .seed => some seedMsg
  | .sample => some coinsMsg
  | .measurement => some (device key sign)
  | .witness => some ()

/-- The honest prover: its roots at its first turn, its openings at its second. -/
def honest : Answers Ask :=
  ⟨"prover", fun _ => provider, fun j =>
    if j = 0 then some (bitsOf (frame ((roots challenges).map frame)))
    else some (bitsOf (frame (openings challenges coins)))⟩

-- The messages cross the byte boundary as they were made.
#guard Boundary.bytes.challenges seedMsg == some challenges
#guard Boundary.bytes.coins coinsMsg == some coins

-- The deployed check accepts the attester's log of the honest run, crediting 24 receipts of 8,224 bytes.
#guard match verify params commitment (evidenceOf params commitment challenges (roots challenges) coins
    (openings challenges coins) (device key sign)) with
  | .accept out _ => out.qBytes == 24 * P2.UNIT_BYTES
  | _ => false

-- The graph's run is accepted.
#guard ((play honest graph fun _ => some []).run []).1 () == some [true]

end Verity.Constructions.Poub.InGraph.Example
