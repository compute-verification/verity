module

public import constructions.FlockTyped.Example.Toy
public import Proofs.Constructions.FlockTyped.DeployedSession

/-! The seven-gate statement, under a toy commitment with no security, through the library's `session` and `flock` at the
deployed field, domain and hash. Its coins are a fixed stream, for a run only. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Deployed
open _root_.Flock (F128)

/-- Word i of a fixed stream (splitmix64). -/
def stream (i : ℕ) : UInt64 :=
  let z := (i.toUInt64 + 1) * 0x9e3779b97f4a7c15
  let z := (z ^^^ (z >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

/-- The i-th coin of the draw `tag`. -/
def coin (tag i : ℕ) : F128 := ⟨stream (2 * (tag * 2 ^ 20 + i)), stream (2 * (tag * 2 ^ 20 + i) + 1)⟩
def coins (tag n : ℕ) : List F128 := (List.range n).map (coin tag)
def wideCoins (tag n : ℕ) : List (Wide F128) := (List.range n).map fun i => ⟨coin tag (2 * i), coin tag (2 * i + 1)⟩

def queryCoins (tag : ℕ) (lv : Level) : QueryCoins F128 :=
  ⟨coins tag lv.queries, coins (tag + 1) (Nat.log2 (lv.queries - 1) + 1), coin (tag + 2) 0⟩

/-- An opening's coins, of the lengths of the schedule `levels`. -/
def openingCoins (S : Constraints) (tag : ℕ) (levels : List Level := schedule S.m) : OpeningCoins F128 :=
  let level (l : ℕ) : Level := levels.getD l noLevel
  let last := levels.length - 1
  { point := coins tag (S.m - 7)
    batch := coin (tag + 1) 0
    folds := (List.range last).map fun l =>
      let tag := tag + 10 * (l + 1)
      { rounds := wideCoins tag (level l).lanes
        samples := (List.range 2).map fun j => (coins (tag + 1 + j) ((level (l + 1)).cols + 4), coin (tag + 3) j)
        query := queryCoins (tag + 4) (level l) }
    rounds := wideCoins (tag + 2) 4
    query := queryCoins (tag + 3) (level last) }

def repetitionCoins (S : Constraints) (tag : ℕ) : RepetitionCoins F128 S where
  zerocheck := ⟨fun i => coin tag i, coin (tag + 1) 0, fun i => coin (tag + 2) i⟩
  lincheck := ⟨coin (tag + 3) 0, coin (tag + 3) 1, coin (tag + 3) 2, fun i => coin (tag + 4) i⟩
  ringSwitch := ⟨fun k j => coin (tag + 5) (7 * k + j), fun k => coin (tag + 6) k⟩
  opening := openingCoins S (tag + 100)

def sessionCoins (S : Constraints) : SessionCoins F128 S :=
  ⟨fun p j => coin 0 (100 * p + j), repetitionCoins S 1000, repetitionCoins S 2000⟩

def timed {α : Type} (name : String) (f : Unit → α) : IO α := do
  let start ← IO.monoMsNow
  let result ← IO.lazyPure f
  IO.println s!"{name}: {(← IO.monoMsNow) - start} ms"
  (← IO.getStdout).flush
  return result

/-- A table whose blocks are all the given bits, kept from being inlined: a compiled `encode` computes its block again
    at every read. -/
@[noinline] def readBlock (S : Constraints) (bits : Array Bool) : Table S := tableOf S bits

/-- `run`'s session, on the block computed once, is the session on `encode`. -/
theorem session_block (least saltBits : ℕ) (tape : List Bool) (c : SessionCoins F128 (constraints toy statement least)) :
    session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega) (node := hmNode)
        (leaf := hmLeaf) (saltBits := saltBits) (low := low) (D := circuit) (commit := toyCommitment)
        (constraints := (constraints toy · least)) (encode := fun _ _ => readBlock _ (block toy statement opening))
        statement opening tape c =
      session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := omega) (node := hmNode)
        (leaf := hmLeaf) (saltBits := saltBits) (low := low) (D := circuit) (commit := toyCommitment)
        (constraints := (constraints toy · least)) (encode := (encode toy · least)) statement opening tape c := by
  unfold session
  beta_reduce
  rw [show readBlock _ (block toy statement opening) = encode toy statement least opening from rfl]

/-- One run at 2^`least` bits, 22 or more, and `saltBits` a leaf: what `flock` decides of the honest session. The deployed
    leaf takes 1536: `#eval run 22 1536`. -/
def run (least saltBits : ℕ) : IO Bool := do
  let S := constraints toy statement least
  IO.println s!"m = {S.m}, kLog = {S.kLog}, regions = {S.regions.length}"
  let salts := 2 * ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum
  let tape := (List.range salts).map fun i => stream i &&& 1 == 1
  let c := sessionCoins S
  let bits ← timed "block" fun _ => block toy statement opening
  let response ← timed "session" fun _ => session (lagrange := lagrange) (skip := skip) (pinned := pinned)
    (packing := packing) (ω := omega) (node := hmNode) (leaf := hmLeaf) (saltBits := saltBits) (low := low)
    (D := circuit) (commit := toyCommitment) (constraints := (constraints toy · least))
    (encode := fun _ _ => readBlock _ bits) statement opening tape c
  timed "flock" fun _ => flock (lagrange := lagrange) (skip := skip) (pinned := pinned)
    (packing := packing) (ω := omega) (node := hmNode) (leaf := hmLeaf) (saltBits := saltBits) (low := low)
    (D := circuit) (commit := toyCommitment) (constraints := (constraints toy · least)) statement response c

end Constructions.FlockTyped.Example
