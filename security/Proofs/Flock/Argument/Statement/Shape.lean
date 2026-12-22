import Proofs.Flock.Argument.Statement.Tabled
import Proofs.Flock.Argument.Statement.Plain

/-!
# The proof's size, from the circuit

`subset_shape`: a statement set up at a one-unit subset sample has the size its circuit fixes, eight blocks and
a region per port, whatever the public file. `plain_kLog`: `Plain.setup` holds the block size to the profile's
registered dimensions.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge

theorem log2ceil_one : log2ceil 1 = 0 := by decide

/-- **The size of a statement set up at the one-unit subset sample is its circuit's**: `2^3` blocks and a
region per port. -/
theorem subset_shape {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {n h : ℕ} (g : 0 < st.c.g)
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st) : st.m = st.c.kLog + 3 ∧ st.regions.size = st.c.ports.size := by
  obtain ⟨pop, -, hd⟩ := HiddenExec.setupHidden_sampled hs
  obtain ⟨-, D, hof, size⟩ := drawn_fields hd
  obtain ⟨⟨a', ha', hm'⟩, hcl, -⟩ := Composed.ofJson_shape hof
  obtain ⟨a'', ha'', hm''⟩ := subset_units n h
  rw [ha''] at ha'
  cases ha'
  have units : D.units = #[h] := Except.ok.inj (hm'.symm.trans hm'')
  have one : D.proved.size = 1 := by
    rw [Draw.UnitSample.proved, hcl (subset_closure n h), units]
    rfl
  obtain ⟨hn, hnbl⟩ := HiddenExec.setupHidden_n hs
  rw [hn, size, one, Nat.add_sub_cancel_left, Nat.div_self g] at hnbl
  refine ⟨?_, (Hidden.public_exposes hs).2.1⟩
  rw [(Hidden.setupHidden_spec hs).m, hnbl, Nat.max_self, log2ceil_one]
  rfl

/-- **`Plain.setup` accepts only the block size its profile registers.** -/
theorem plain_kLog {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {spec : SessionSpec} {t : Stmt}
    (hh : p.files.tags.hiddenOutputs = true) (hm : p.files.tags.hm96Rows = true) (hc : p.files.count ≤ 1)
    (h : Verity.Flock.Plain.setup p sample = .ok (spec, t)) : t.c.kLog = p.dimensions.2.2.1 := by
  unfold Verity.Flock.Plain.setup at h
  obtain ⟨⟨spec', sts⟩, hs, h⟩ := except_bind_ok h
  obtain ⟨st, -, rfl, rfl⟩ := setupHidden_of_setup hh hm hc hs
  obtain ⟨same, h⟩ := ite_else_throw h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
  exact congrArg (·.2.2.1) (beq_iff_eq.1 same)

end FlockArgument
