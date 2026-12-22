import Proofs.Flock.Soundness.ExecPlacement
import Proofs.Flock.VBridge.Unit

/-!
# A unit copy's rows in an accepted statement

The first step from an accepted `Flock.Stmt` to `Placed` (`Executable.lean`). The deployed placement
(`Layout.placement`) holds for every layout of an accepted statement, whichever setup accepted it
(`Stmt.setupH`, `Stmt.setupHidden`): template instance `g`'s unit copies, stacked, are rows of the statement's
level-0 matrices at `Layout.col`. `unit_rows` reads one copy out of the stack: in every block of a satisfying
witness, copy `u`'s columns satisfy the unit's rows and its constant holds one.

`Placed.lean` builds `Placed` on it; the unit's input columns and the executable's `table` are read there and
in `PlacedSetup.lean` and `PlacedTable.lean`.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockVBridge Flock

variable {st : Stmt} (L : Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog)))

/-- **Copy `u` of template instance `g` satisfies the unit's rows**, with its constant at one, at the copy's
columns in any block of a witness satisfying the accepted statement. -/
theorem unit_rows {g : ℕ} (hg : g < st.c.g) {u : ℕ} (hu : u < st.c.upv) {z : Witness (L.model regs).m}
    (hz : (L.model regs).Satisfies z) (o : Fin (2 ^ (L.model regs).nbl)) :
    (unitRows st L.unit_built).Sat (fun c => bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c)))) ∧
      bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu (unitRows st L.unit_built).one))) = true := by
  have hsat := rowsSat_of_satisfies (L.placement regs hg) hz o
  refine ⟨sat_stack _ _ hu hsat, ?_⟩
  rw [stack_one _ _ hu hsat, (L.placement regs hg).one_eq hz o]
  rfl

end FlockChain
