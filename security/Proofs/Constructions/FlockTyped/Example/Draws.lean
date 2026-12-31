module

public import Base.Field
public import constructions.FlockTyped.Inner
public import constructions.FlockTyped.OpeningSchedule

/-! Deterministic test inputs shared by plain and masked sessions and the standalone column checks. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open _root_.Flock (F128)

/-- Word i of a fixed stream (splitmix64). -/
def stream (i : Nat) : UInt64 :=
  let z := (i.toUInt64 + 1) * 0x9e3779b97f4a7c15
  let z := (z ^^^ (z >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

/-- Enough prover randomness for both repetitions, including the shared tree. -/
def tape (levels : List Level) (saltBits : Nat) : List Bool :=
  let count := 2 * (levels.map fun lv => 2 ^ lv.d * saltBits).sum
  (List.range count).map fun i => stream i &&& 1 == 1

/-- The i-th coin of the draw `tag`. -/
def coin (tag i : Nat) : F128 := ⟨stream (2 * (tag * 2 ^ 20 + i)), stream (2 * (tag * 2 ^ 20 + i) + 1)⟩
def coins (tag n : Nat) : List F128 := (List.range n).map (coin tag)
def wideCoins (tag n : Nat) : List (Wide F128) := (List.range n).map fun i => ⟨coin tag (2 * i), coin tag (2 * i + 1)⟩

def queryCoins (tag : Nat) (lv : Level) : QueryCoins F128 :=
  ⟨coins tag lv.queries, coins (tag + 1) (Nat.log2 (lv.queries - 1) + 1), coin (tag + 2) 0⟩

/-- An opening's coins, of the lengths of the schedule `levels`. -/
def openingCoins (S : Constraints) (tag : Nat) (levels : List Level := schedule S.m) : OpeningCoins F128 :=
  let level (l : Nat) : Level := levels.getD l noLevel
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

def repetitionCoins (S : Constraints) (tag : Nat) (levels : List Level := schedule S.m) : RepetitionCoins F128 S where
  zerocheck := ⟨fun i => coin tag i, coin (tag + 1) 0, fun i => coin (tag + 2) i⟩
  lincheck := ⟨coin (tag + 3) 0, coin (tag + 3) 1, coin (tag + 3) 2, fun i => coin (tag + 4) i⟩
  ringSwitch := ⟨fun k j => coin (tag + 5) (7 * k + j), fun k => coin (tag + 6) k⟩
  opening := openingCoins S (tag + 100) levels

def sessionCoins (S : Constraints) (levels : List Level := schedule S.m) : SessionCoins F128 S :=
  ⟨fun p j => coin 0 (100 * p + j), repetitionCoins S 1000 levels, repetitionCoins S 2000 levels⟩

/-- `count` bits of the fixed stream from its word `start`. -/
def streamBits (start count : Nat) : List Bool := (List.range count).map fun i => stream (start + i) &&& 1 == 1

/-- A repetition's pads, every salt of `saltBits` bits. -/
def pads (k saltBits tag : Nat) : Pads F128 k where
  h i := coin tag i
  hPad i := coin (tag + 1) i
  μ i := coin (tag + 2) i
  μPad i := coin (tag + 3) i
  salts j := streamBits ((tag + 4) * 2 ^ 32 + j * saltBits) saltBits
  tauSalt := streamBits ((tag + 5) * 2 ^ 32) saltBits

end Constructions.FlockTyped.Example
