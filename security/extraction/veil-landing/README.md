# Staged VEIL landing (recoverable, not applied)

- `Veil.lean.staged`: the new top module (MaskedPhase, Admissible, Coupled, `veil` defined through
  `Veil.innerGame`, `veil_sound`). It no longer imports `ZkSession.Compose`. Built in an isolated slice package
  together with `Proofs.Flock.Veil` (`rep_sound`); not built in this tree. `Veil.lean.diff` is its diff against the
  committed `security/Proofs/Veil.lean`.
- `padcode.py`: rewrites ZkSession Table, Session, OracleP, SessionDefs and the Level0/ZkSession imports to take a
  `PadCode` and `Veil.veil`. Not applied.
- `mkinner.py`: generated `Veil/Inner.lean` from ZkSession's Inner and InnerSound.
- `*.slice.diff`: the slice's edits to Level0 and Algebraic (import `Proofs.Veil`, open `Veil`).

Landing still needs: the 44 callers of the old ZkSession inner-proof names moved to `Veil`, deletion of
`ZkSession/{Compose,Inner,InnerSound}.lean` and of the duplicated coin lemmas in Flock's phases, and one rebuild.
