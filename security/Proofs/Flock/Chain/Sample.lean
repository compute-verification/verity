import Proofs.Flock.Chain.PlacedTable
import Proofs.Flock.Claims.Complete.Json.Stmt

/-!
# The instances of the executable's table are the sample's units

For a statement `Stmt.setupHidden` set up at a sample `d` and the table the executable reads of it:
`table_sample` says the table's instances are the units `d` decodes to, of `d`'s population, and
`table_commitments` that its commitments are the public file's rows of those units. `table_shape`: the wiring
and the rows are read from the circuit alone, so two statements of one circuit give the same.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Discharge
open Verity.Flock.Argument (Table table)

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {d : Lean.Json}

/-- **The statement's header names the sample it was set up at.** -/
theorem setupHidden_unit_draw
    (h : Stmt.setupHidden tags cf pf coins tables (some d) partition program = .ok st) :
    st.pub.header.getObjVal? "unit_draw" = .ok d := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled h
  unfold HmOut.loadPublic at hl
  obtain ⟨pub, hpub, hl⟩ := except_bind_ok hl
  have hpp : pop = pub := by
    dsimp only at hl
    repeat' split at hl
    all_goals first | exact (Except.ok.inj hl).symm | cases hl
  subst hpp
  exact FlockComplete.JsonRT.unitSample_of hpub hd

/-- **The table's instances are the sample's units.** -/
theorem table_sample (h : Stmt.setupHidden tags cf pf coins tables (some d) partition program = .ok st)
    {t : Table} (hp : Parsed t st) :
    ∃ D, Draw.UnitSample.ofJson d = .ok D ∧ t.ids = D.units.toList ∧ t.population = D.population ∧
      D.closure.isEmpty = true := by
  obtain ⟨d', D, hget, hD, hids, hpop, hcl⟩ := hp.sample
  have hd := setupHidden_unit_draw h
  unfold _root_.Flock.J.get at hget
  rw [hd] at hget
  obtain rfl := Except.ok.inj hget
  exact ⟨D, hD, hids, hpop, hcl⟩

/-- **The table's commitments are the public file's rows of the sample's units**, for a statement whose rows
are each instance's own: the digests of each proved unit, `ports` a unit, in the sample's order. -/
theorem table_commitments (h : Stmt.setupHidden tags cf pf coins tables (some d) partition program = .ok st)
    {t : Table} (hp : Parsed t st) :
    ∃ pop D, HmOut.loadPublic tags st.c pf = .ok pop ∧ Draw.UnitSample.ofJson d = .ok D ∧
      t.commitments = (D.proved.foldl (fun acc u =>
        acc ++ pop.digests.extract (u * st.c.ports.size) (u * st.c.ports.size + st.c.ports.size)) #[]).toList := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled h
  obtain ⟨D, hD, -, -, htab, hdig⟩ := Layout.sampled_spec hd
  have hnone : pop.tables = none := by
    have := hp.commitments.2.1
    rw [htab] at this
    cases hpt : pop.tables with
    | none => rfl
    | some _ => rw [hpt] at this; cases this
  rw [hnone] at hdig
  exact ⟨pop, D, hl, hD, by rw [hp.commitments.1, hdig]; rfl⟩

/-- **Two statements of one circuit give tables of one wiring and one list of rows**: `Table.read` reads both
from the circuit alone. -/
theorem read_shape {st st' : Stmt} (hc : st'.c = st.c) {t t' : Table}
    (h : Verity.Flock.Argument.Table.read st = .ok t) (h' : Verity.Flock.Argument.Table.read st' = .ok t') :
    t.wiring = t'.wiring ∧ t.rows = t'.rows := by
  unfold Verity.Flock.Argument.Table.read at h h'
  dsimp only at h h'
  rw [hc] at h'
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  rcases hp' : st'.pub.population with _ | ⟨population', a', b'⟩ <;> rw [hp'] at h' <;> dsimp only at h'
  · cases h'
  obtain ⟨draw, -, h⟩ := except_bind_ok h
  obtain ⟨draw', -, h'⟩ := except_bind_ok h'
  obtain ⟨sample, -, h⟩ := except_bind_ok h
  obtain ⟨sample', -, h'⟩ := except_bind_ok h'
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨-, h'⟩ := ite_then_throw h'
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h h' <;> dsimp only at h h'
  · cases h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨src, hsrc, h⟩ := except_bind_ok h
  obtain ⟨src', hsrc', h'⟩ := except_bind_ok h'
  obtain rfl := Except.ok.inj (hsrc.symm.trans hsrc')
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h'⟩ := except_bind_ok h'
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨found, hfound, h⟩ := except_bind_ok h
  obtain ⟨found', hfound', h'⟩ := except_bind_ok h'
  obtain rfl := Except.ok.inj (hfound.symm.trans hfound')
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h h' <;> dsimp only at h h'
  · cases h
  obtain ⟨ps, hps, h⟩ := except_bind_ok h
  obtain ⟨ps', hps', h'⟩ := except_bind_ok h'
  obtain rfl := Except.ok.inj (hps.symm.trans hps')
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain rfl := Except.ok.inj h
  obtain rfl := Except.ok.inj h'
  exact ⟨rfl, rfl⟩

/-- `read_shape` for the tables `table` returns. -/
theorem table_shape {st st' : Stmt} (hc : st'.c = st.c) {t t' : Table} (h : table st = .ok t)
    (h' : table st' = .ok t') : t.wiring = t'.wiring ∧ t.rows = t'.rows := by
  have key : ∀ {s : Stmt} {x : Table}, table s = .ok x → Verity.Flock.Argument.Table.read s = .ok x := by
    intro s x hx
    unfold table at hx
    obtain ⟨r, hr, hx⟩ := except_bind_ok hx
    split at hx
    · cases hx; exact hr
    · cases hx
  exact read_shape hc (key h) (key h')

end FlockChain
