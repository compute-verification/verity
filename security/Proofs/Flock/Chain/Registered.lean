import Proofs.Flock.Chain.PlacedTable

/-!
# The table of a selected child, from the verifier's own setup

What the executable's table of a statement is, as a function of the statement's public file: its claimed
instances are the units of the sample the file's header holds, its population is the file's, and its commitments
are the file's digests (`table_reads`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

/-- **What a table the executable parses takes of the statement's public file**: the population the file was
sampled from, the units of the sample in its header as the claimed instances, and its digests as the
commitments. -/
theorem table_reads {st : Stmt} {t : Table} (h : table st = .ok t) :
    ∃ population a b draw sample, st.pub.population = some (population, a, b) ∧
      J.get st.pub.header "unit_draw" "public file" = .ok draw ∧ Draw.UnitSample.ofJson draw = .ok sample ∧
      sample.population = population ∧ t.population = population ∧ t.ids = sample.units.toList ∧
      t.commitments = st.pub.digests.toList := by
  replace h : Table.read st = .ok t := by
    unfold table at h
    obtain ⟨r, hr, h⟩ := except_bind_ok h
    split at h
    · cases h; exact hr
    · cases h
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, hdraw, h⟩ := except_bind_ok h
  obtain ⟨sample, hsample, h⟩ := except_bind_ok h
  obtain ⟨hc1, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h <;> dsimp only at h
  · cases h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨src, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨found, -, h⟩ := except_bind_ok h
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h <;> dsimp only at h
  · cases h
  obtain ⟨ps, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain rfl := Except.ok.inj h
  simp only [Bool.and_eq_true, beq_iff_eq] at hc1
  exact ⟨population, a, b, draw, sample, rfl, hdraw, hsample, hc1.1.2, rfl, rfl, rfl⟩

end FlockChain
