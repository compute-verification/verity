import Proofs.Flock.Argument.Statement.Parse
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Soundness.Discharge.Composed.CustodyJ
import Proofs.Flock.Soundness.Discharge.Layout.Drawn
import Proofs.Flock.Soundness.Refine.Walk
import evidence.Constructions.Flock.Plain

/-!
# The executable's table of a statement set up at a sample

For a statement `Stmt.setupHidden` sets up and the table the executable reads of it. `table_reads`: the
table's instances are the units of the sample in the statement's header, of the sample's population, its
commitments are the statement's digests, and the statement has no shared rows. `table_ports`: it has a row
per port. `table_shape`: the wiring and the rows are read from the circuit alone, so two statements of one
circuit give the same. At the executable's own one-unit subset sample, `table_subset`: the table claims that
unit alone; `table_rows`: its commitments are that unit's 128-byte slices of the public file's body, which
holds a commitment per instance and port.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge
open Lean (Json)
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

theorem read_of_table {st : Stmt} {t : Table} (h : table st = .ok t) : Table.read st = .ok t := by
  unfold table at h
  obtain ⟨r, hr, h⟩ := except_bind_ok h
  split at h
  · cases h; exact hr
  · cases h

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
theorem table_shape {st st' : Stmt} (hc : st'.c = st.c) {t t' : Table} (h : Verity.Flock.Argument.table st = .ok t)
    (h' : Verity.Flock.Argument.table st' = .ok t') : t.wiring = t'.wiring ∧ t.rows = t'.rows :=
  read_shape hc (read_of_table h) (read_of_table h')

open FlockLevel3 FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument.Table (read)

/-- **What a table the executable parses takes of the statement's public file**: the population the file was
sampled from, the units of the sample in its header as the claimed instances, and its digests as the
commitments. -/
theorem table_reads {st : Stmt} {t : Table} (h : table st = .ok t) :
    ∃ population a b draw sample, st.pub.population = some (population, a, b) ∧
      J.get st.pub.header "unit_draw" "public file" = .ok draw ∧ Draw.UnitSample.ofJson draw = .ok sample ∧
      sample.population = population ∧ t.population = population ∧ t.ids = sample.units.toList ∧
      t.commitments = st.pub.digests.toList ∧ st.pub.tables = none := by
  replace h := read_of_table h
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
  obtain ⟨hc5, h⟩ := ite_else_throw h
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
  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hc5
  exact ⟨population, a, b, draw, sample, rfl, hdraw, hsample, hc1.1.2, rfl, rfl, rfl, hc5.2⟩

/-- **A table the executable parses has a row per port of the statement's circuit.** -/
theorem table_ports {st : Stmt} {t : Table} (h : table st = .ok t) : t.rows.length = st.c.ports.size := by
  replace h := read_of_table h
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, -, h⟩ := except_bind_ok h
  obtain ⟨sample, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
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
  obtain ⟨ps, hps, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain rfl := Except.ok.inj h
  rw [← Array.forIn_toList, List.forIn_pure_yield_eq_foldl] at hps
  obtain rfl := Except.ok.inj hps
  have hsize : 0 < st.c.ports.size := by
    refine Nat.pos_of_ne_zero fun h0 => ?_
    rw [Array.eq_empty_of_size_eq_zero h0] at hback
    cases hback
  dsimp only
  rw [List.length_append, List.length_singleton]
  have key : ∀ (l : List Port) (b : List Verity.Flock.Argument.Row × ℕ),
      (List.foldl (fun (b : List Verity.Flock.Argument.Row × ℕ) (a : Port) =>
        (b.1 ++ [{ name := a.name, gates := List.map (fun x => 1 + 16 * b.2 + x) (List.range (16 * a.words)) }],
          b.2 + a.words)) b l).1.length = b.1.length + l.length := by
    intro l
    induction l with
    | nil => intro b; rfl
    | cons a l ih => intro b; rw [List.foldl_cons, ih]; simp; omega
  rw [key]
  simp
  omega

set_option maxHeartbeats 2000000 in
/-- The population a decoded sample holds is its `population` field. -/
theorem ofJson_population {j : Lean.Json} {D : Draw.UnitSample} (h : Draw.UnitSample.ofJson j = .ok D) :
    J.nat j "population" "unit_draw" = .ok D.population := by
  unfold Draw.UnitSample.ofJson at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    assumption

set_option maxHeartbeats 2000000 in
/-- The public file `HmOut.loadPublic` returns is `HmRow.loadPublic`'s of the circuit with no output word. -/
theorem loadPublic_row {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public}
    (h : HmOut.loadPublic tags c f = .ok pop) : HmRow.loadPublic tags { c with outPorts := #[] } f = .ok pop := by
  unfold HmOut.loadPublic at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    assumption

theorem subset_population (n h : ℕ) :
    J.nat (norm (Verity.Flock.Plain.subset n #[h])) "population" "unit_draw" = .ok n := rfl

theorem subset_units (n h : ℕ) :
    ∃ a, J.arr (norm (Verity.Flock.Plain.subset n #[h])) "units" "unit_draw" = .ok a ∧
      a.mapM (J.asNat · "U2: a drawn unit") = .ok #[h] := by
  refine ⟨#[Lean.toJson h], ?_, by rw [Array.mapM_eq_mapM_toList]; rfl⟩
  have e : (Lean.toJson #[h] : Lean.Json) = .arr #[Lean.toJson h] := by
    show Lean.Json.arr (#[h].map Lean.toJson) = _
    simp
  have : norm (Verity.Flock.Plain.subset n #[h]) = norm (Lean.Json.mkObj [("k", Lean.toJson (1 : ℕ)),
      ("law", .str "subset"), ("population", Lean.toJson n), ("units", .arr #[Lean.toJson h])]) := by
    unfold Verity.Flock.Plain.subset
    rw [e]
    rfl
  rw [this]
  rfl

/-- **The table of a statement set up at the one-unit subset sample claims that unit**: its instances are
`[h]` and its population is the sample's. -/
theorem table_subset {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st)
    (ht : table st = .ok t) : t.population = n ∧ t.ids = [h] ∧ t.commitments = st.pub.digests.toList := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  have hu := FlockComplete.JsonRT.unitSample_of (loadPublic_row hl) hd
  obtain ⟨population, a, b, draw, sample, -, hg, hof, hp, htp, hti, htc, -⟩ := table_reads ht
  have hdraw : draw = norm (Verity.Flock.Plain.subset n #[h]) := by
    simp only [J.get, hu] at hg
    exact (Except.ok.inj hg).symm
  subst hdraw
  have hn : sample.population = n :=
    Except.ok.inj ((ofJson_population hof).symm.trans (subset_population n h))
  obtain ⟨⟨a', ha', hm'⟩, -, -⟩ := Composed.ofJson_shape hof
  obtain ⟨a'', ha'', hm''⟩ := subset_units n h
  rw [ha''] at ha'
  cases ha'
  have hun : sample.units = #[h] := Except.ok.inj (hm'.symm.trans hm'')
  exact ⟨htp.trans (hp.symm.trans hn), by rw [hti, hun], htc⟩

theorem subset_closure (n h : ℕ) :
    (norm (Verity.Flock.Plain.subset n #[h])).getObjVal? "closure" = .error "property not found: closure" := by
  have e : (Lean.toJson #[h] : Lean.Json) = .arr #[Lean.toJson h] := by
    show Lean.Json.arr (#[h].map Lean.toJson) = _
    simp
  have : norm (Verity.Flock.Plain.subset n #[h]) = norm (Lean.Json.mkObj [("k", Lean.toJson (1 : ℕ)),
      ("law", .str "subset"), ("population", Lean.toJson n), ("units", .arr #[Lean.toJson h])]) := by
    unfold Verity.Flock.Plain.subset
    rw [e]
    rfl
  rw [this]
  rfl

set_option maxHeartbeats 4000000 in
/-- The digests of a sampled statement with no shared rows are its sampled units' rows of the population's. -/
theorem drawn_digests {c : Circuit} {pub pub' : Public} {d : Lean.Json} {D : Draw.UnitSample}
    (hof : Draw.UnitSample.ofJson d = .ok D) (ht : pub.tables = none) (h : HmRow.drawn c pub d = .ok pub') :
    pub'.digests = D.proved.foldl (fun acc u => acc ++ pub.digests.extract (u * c.ports.size) (u * c.ports.size + c.ports.size)) #[] := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    dsimp only
    have hd := ‹Draw.UnitSample.ofJson d = Except.ok _›
    rw [hof] at hd
    cases hd
    simp [ht]

set_option maxHeartbeats 4000000 in
/-- A sampled statement has shared rows when its population has. -/
theorem drawn_tables {c : Circuit} {pub pub' : Public} {d : Lean.Json} (h : HmRow.drawn c pub d = .ok pub')
    (ht : pub'.tables = none) : pub.tables = none := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    simpa using ht

/-- The digests of a loaded public file with no shared rows are the 128-byte slices of its body, a row of
every instance in turn. -/
theorem loadPublic_digests {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public}
    (h : HmRow.loadPublic tags c f = .ok pop) (ht : pop.tables = none) :
    ∃ nl, findByte f 10 = some nl ∧
      pop.digests = (Array.range (pop.n * c.ports.size)).map fun i =>
        (f.extract (nl + 1) f.size).extract (128 * i) (128 * i + 128) := by
  unfold HmRow.loadPublic at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    dsimp only at ht ⊢
  all_goals first
    | (refine ⟨_, ‹findByte f 10 = some _›, ?_⟩
       simp [HmRow.BC_BYTES]
       done)
    | (exfalso
       have hp := ‹(pure _ : V (Option Tables)) = Except.ok _›
       simp only [pure, Except.pure, Except.ok.injEq] at hp
       rw [ht] at hp
       cases hp)

set_option maxHeartbeats 4000000 in
/-- A sample is drawn from a population of the registered file's instances. -/
theorem drawn_population {c : Circuit} {pub pub' : Public} {d : Lean.Json} {D : Draw.UnitSample}
    (hof : Draw.UnitSample.ofJson d = .ok D) (h : HmRow.drawn c pub d = .ok pub') : D.population = pub.n := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    have hd := ‹Draw.UnitSample.ofJson d = Except.ok _›
    rw [hof] at hd
    cases hd
    have hc := ‹¬(_ || _) = true›
    simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hc
    exact hc.1

/-- Row `j` of unit `h` among the slices of three-row units. -/
theorem slices_getD (f : ℕ → ByteArray) {n h j : ℕ} (hh : h < n) (hj : j < 3) :
    ((((Array.range (n * 3)).map f).extract (h * 3) (h * 3 + 3)).toList).getD j .empty = f (3 * h + j) := by
  have : h * 3 + j < n * 3 := by omega
  simp [List.getD_eq_getElem?_getD, hj, this]
  congr 1
  omega

set_option maxHeartbeats 4000000 in
/-- The length of the body of a loaded public file with no shared rows. -/
theorem loadPublic_size {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public} {nl : ℕ}
    (h : HmRow.loadPublic tags c f = .ok pop) (ht : pop.tables = none) (hnl : findByte f 10 = some nl) :
    (f.extract (nl + 1) f.size).size = 128 * (pop.n * c.ports.size) + 2 * pop.n * c.outWords := by
  unfold HmRow.loadPublic at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    dsimp only at ht ⊢
    have e := ‹findByte f 10 = some _›
    rw [hnl] at e
    cases e
  all_goals first
    | (have hc := ‹¬(_ != _) = true›
       simpa [HmRow.BC_BYTES] using hc)
    | (exfalso
       have hp := ‹(pure _ : V (Option Tables)) = Except.ok _›
       simp only [pure, Except.pure, Except.ok.injEq] at hp
       rw [ht] at hp
       cases hp)

/-- **The commitments of the table of a statement set up at the one-unit subset sample**: the 128-byte slices
of the file's body, after its header line, that are unit `h`'s rows. The body is `n` instances of a
128-byte commitment per port. -/
theorem table_rows {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st)
    (ht : table st = .ok t) :
    ∃ nl, findByte pf 10 = some nl ∧ h < n ∧
      (pf.extract (nl + 1) pf.size).size = 128 * (n * st.c.ports.size) ∧
      t.commitments = (((Array.range (n * st.c.ports.size)).map fun i =>
        (pf.extract (nl + 1) pf.size).extract (128 * i) (128 * i + 128)).extract (h * st.c.ports.size)
          (h * st.c.ports.size + st.c.ports.size)).toList := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  obtain ⟨population, a, b, draw, sample, -, hg, hof, -, -, -, htc, hnone'⟩ := table_reads ht
  have hdraw : draw = norm (Verity.Flock.Plain.subset n #[h]) := by
    simp only [J.get, FlockComplete.JsonRT.unitSample_of (loadPublic_row hl) hd] at hg
    exact (Except.ok.inj hg).symm
  subst hdraw
  obtain ⟨⟨a', ha', hm'⟩, hcl, -⟩ := Composed.ofJson_shape hof
  obtain ⟨a'', ha'', hm''⟩ := subset_units n h
  rw [ha''] at ha'
  cases ha'
  have hun : sample.units = #[h] := Except.ok.inj (hm'.symm.trans hm'')
  have hpr : sample.proved = #[h] := by
    rw [Draw.UnitSample.proved, hcl (subset_closure n h), hun]
    rfl
  have hdr : HmRow.drawn { st.c with outPorts := #[] } pop (norm (Verity.Flock.Plain.subset n #[h])) = .ok st.pub := hd
  have hnone := drawn_tables hdr hnone'
  obtain ⟨nl, hnl, hdig⟩ := loadPublic_digests (loadPublic_row hl) hnone
  have hpn : pop.n = n := by
    rw [← drawn_population hof hdr]
    exact Except.ok.inj ((ofJson_population hof).symm.trans (subset_population n h))
  have hlt : h < n := by
    rw [← hpn, ← drawn_population hof hdr]
    exact (Layout.ofJson_lt hof).1 h (by rw [hun]; simp)
  have hsize := loadPublic_size (loadPublic_row hl) hnone hnl
  rw [hpn] at hsize hdig
  refine ⟨nl, hnl, hlt, by simpa [Circuit.outWords] using hsize, ?_⟩
  rw [htc, drawn_digests hof hnone hdr, hpr, ← hdig]
  simp

end FlockArgument
