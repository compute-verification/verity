import Proofs.Constructions.FlockTyped.Deployed
import Mathlib.Tactic.IntervalCases
import Proofs.Constructions.FlockTyped.OpeningCheck

/-! The typed opening against the deployed verifier's (`Flock.ligerito`), begun with its schedule: `fast100` is the typed
`schedule`, level by level, with the same strata and cap depths (`schedule_deployed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed

/-- A deployed schedule's numbers, row by row: n, k0 and ext, then each level's rate, queries, columns, lanes, rows'
    log₂, cap depth and strata. -/
def deployedRows (s : _root_.Flock.Schedule) : List (List Nat) :=
  [s.n, s.k0, s.ext] :: s.levels.toList.map fun l => [l.rate, l.q, l.cols, l.lanes, l.d, l.cap] ++ l.strata.toList

/-- The typed schedule's numbers, in the same rows. -/
def scheduleRows (m : Nat) : List (List Nat) :=
  [m - 7, firstLanes m, lastCols m] :: (schedule m).map fun l => [l.rate, l.queries, l.cols, l.lanes, l.d, l.cap] ++ l.strata

/-- **The deployed schedule is the typed one** at every m it serves. -/
theorem schedule_deployed (m : Nat) (low : 22 ≤ m) (high : m ≤ 35) :
    (_root_.Flock.fast100 m).map deployedRows = some (scheduleRows m) := by
  interval_cases m <;> decide +kernel

end Constructions.FlockTyped.Deployed
