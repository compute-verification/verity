module

/-! The opening's levels and their schedule: each level's rate, queries, columns and lanes, and the strata its queries
are drawn in. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- A level: log₂ of its inverse rate, its queries, its columns and its lanes, log₂ both. -/
structure Level where (rate queries cols lanes : Nat)

/-- What a schedule reads past its last level. -/
abbrev noLevel : Level := ⟨0, 0, 0, 0⟩

/-- log₂ of its codeword's rows. -/
def Level.d (lv : Level) : Nat := lv.cols + lv.rate

/-- The queries in strata of 2^c each, greedily, c at most d. -/
def strataOf (d : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem =>
    if rem = 0 then [] else
      let c := min (Nat.log2 rem) d
      c :: strataOf d fuel (rem - 2 ^ c)

def Level.strata (lv : Level) : List Nat := strataOf lv.d lv.queries lv.queries

/-- The depth of the level's cap: its first stratum. -/
def Level.cap (lv : Level) : Nat := lv.strata.headD 0

def queriesAt : List Nat := [218, 106, 71, 53, 43, 36, 32]

def levelsAt (m : Nat) : Nat := if m ≤ 24 then 3 else if m ≤ 27 then 4 else if m ≤ 30 then 5 else if m ≤ 33 then 6 else 7

/-- Level 0's lanes. -/
def firstLanes (m : Nat) : Nat := if m = 28 then 4 else if m = 29 then 5 else 6

def levelAt (m l : Nat) : Level where
  rate := if m = 22 ∧ l = 2 then 4 else l + 1
  queries := if m = 22 ∧ l = 2 then 53 else queriesAt.getD l 32
  cols := m - 7 - firstLanes m - 3 * l
  lanes := if l = 0 then firstLanes m else 4

/-- **The schedule** at m, for 22 ≤ m ≤ 35: each level folds its lanes and splits, so the next has three columns'
    bits fewer; the last level's columns are the last word's. -/
def schedule (m : Nat) : List Level := (List.range (levelsAt m)).map (levelAt m)

/-- Level l's lanes, the schedule's at m. -/
def lanesAt (m l : Nat) : Nat := (levelAt m l).lanes

def lastCols (m : Nat) : Nat := (levelAt m (levelsAt m - 1)).cols

end Constructions.FlockTyped
