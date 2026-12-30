module

import evidence.Examples.Rounds.Run

/-- Run the direct and recursive period checks as a standalone executable. -/
public def main : IO Unit := Rounds.Examples.Matrix.runChecks
