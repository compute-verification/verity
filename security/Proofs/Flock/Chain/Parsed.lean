import Proofs.Flock.Chain.Executable

/-!
# What the executable's `table` reads from an accepted statement

`table` (`evidence/Constructions/Flock/Statement.lean`) is a program over a `Flock.Stmt`. `table_wiring`
reads its result back: the wiring has one unit copy per unit of a template instance and one row per column
of the unit net below its constant, every computed row reads the unit net's `A` and `B` rows through
`column`, and the statement it accepted is flat (no template) with no lookup. The input rows, the ports and
the instance ids are not read back here.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Flock.Argument

theorem bind_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {v : β} (h : x >>= f = .ok v) :
    ∃ a, f a = .ok v := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, h⟩

/-- The executable's position, within an instance, of unit copy `u`'s logical column: the constant's column
is position `0`, shared by the copies. -/
def column (t : Table) (u col : ℕ) : ℕ :=
  if col = t.wiring.rows then 0 else 1 + t.wiring.inputs + u * t.wiring.rows + col

-- `cases h <;> fail` closes a refused branch and fails on a live one; the linters read `fail` as dead.
set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
/-- **The wiring `table` returns**, for the unit copies and the computed rows. -/
theorem table_wiring {st : _root_.Flock.Stmt} {t : Table} (h : table st = .ok t) :
    st.c.tmpl = none ∧ st.c.unit.lookup = none ∧ t.wiring.units = st.c.upv ∧ t.wiring.rows = st.c.unit.constPos ∧
      ∀ u r, st.c.unit.inWords * 128 ≤ r → r < st.c.unit.constPos → t.wiring.row u r =
        ((st.c.unit.a.row r).toList.map (column t u), (st.c.unit.b.row r).toList.map (column t u)) := by
  unfold table at h
  repeat' (first
    | (cases h <;> fail)
    | (split at h)
    | (obtain ⟨_, h⟩ := bind_ok h))
  dsimp only at h
  repeat' (first
    | (cases h <;> fail)
    | (split at h)
    | (obtain ⟨_, h⟩ := bind_ok h))
  cases h
  have hf : (st.c.outNet == st.c.unitNet && st.c.typed.isNone && st.c.tmpl.isNone && st.c.unit.lookup.isNone) = true := by
    assumption
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hf
  refine ⟨hf.1.2, hf.2, rfl, rfl, fun u r h1 h2 => ?_⟩
  simp [column, Nat.not_lt.2 h1, h2, Array.getD_eq_getD_getElem?]

end FlockChain
