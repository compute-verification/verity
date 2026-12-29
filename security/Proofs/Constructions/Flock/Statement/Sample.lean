import Proofs.Constructions.Flock.Statement.Loops
import evidence.Constructions.Flock.Statement
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Soundness.Discharge.Composed.CustodyJ
import Proofs.Flock.Soundness.Discharge.Layout.Drawn
import Proofs.Flock.Soundness.Refine.Walk
import evidence.Constructions.Flock.Plain

/-!
# The executable's table of a statement set up at a sample

`table_shape`: the wiring and rows are read from the circuit alone. `table_reads`: the instances are the sample's units
and the commitments the statement's digests. `table_subset` and `table_rows`: at a one-unit subset sample, the table
claims that unit alone, and its commitments are that unit's slices of the public file's body.
-/

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge
open Lean (Json)
open Verity.Flock.Argument (Table table)

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {d : Lean.Json}

theorem read_of_table {st : Stmt} {t : Table} (h : table st = .ok t) : Table.read st = .ok t := by
  unfold table at h
  obtain ⟨r, hr, h⟩ := except_bind_ok h
  split at h
  · cases h; exact hr
  · cases h

/-- Two statements of one circuit give tables of one wiring and the same rows. -/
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

/-- What a table takes of the statement's public file: the population the file was sampled from, the units of the sample
in its header as the claimed instances, and its digests as the commitments. -/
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

/-- A table the executable parses has a row per port of the statement's circuit. -/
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

theorem subset_population (n h : ℕ) :
    J.nat (norm (Verity.Flock.Plain.subset n #[h])) "population" "unit_draw" = .ok n := rfl

/-- The one-unit subset sample's canonical text is its fields' in order. -/
private theorem subset_norm (n h : ℕ) : norm (Verity.Flock.Plain.subset n #[h]) =
    norm (Lean.Json.mkObj [("k", Lean.toJson (1 : ℕ)), ("law", .str "subset"), ("population", Lean.toJson n),
      ("units", .arr #[Lean.toJson h])]) := by
  unfold Verity.Flock.Plain.subset
  rw [show (Lean.toJson #[h] : Lean.Json) = .arr #[Lean.toJson h] by
    show Lean.Json.arr (#[h].map Lean.toJson) = _
    simp]
  rfl

/-- What the one-unit subset sample decodes to: its population, no closure, and the one unit, drawn and proved. -/
theorem subset_decoded {n h : ℕ} {D : Draw.UnitSample}
    (hof : Draw.UnitSample.ofJson (norm (Verity.Flock.Plain.subset n #[h])) = .ok D) :
    D.population = n ∧ D.closure = #[] ∧ D.units = #[h] ∧ D.proved = #[h] := by
  obtain ⟨⟨a, ha, hm⟩, hcl, -⟩ := Composed.ofJson_shape hof
  have ha' : J.arr (norm (Verity.Flock.Plain.subset n #[h])) "units" "unit_draw" = .ok #[Lean.toJson h] := by
    rw [subset_norm]
    rfl
  rw [ha'] at ha
  cases ha
  have hu : D.units = #[h] := by
    rw [Array.mapM_eq_mapM_toList] at hm
    exact (Except.ok.inj hm).symm
  have hc : D.closure = #[] := hcl (by rw [subset_norm]; rfl)
  refine ⟨Except.ok.inj ((ofJson_population hof).symm.trans (subset_population n h)), hc, hu, ?_⟩
  rw [Draw.UnitSample.proved, hc, hu]
  rfl

/-- The table of a statement set up at the one-unit subset sample claims that unit alone, of the sample's population. -/
theorem table_subset {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st)
    (ht : table st = .ok t) : t.population = n ∧ t.ids = [h] ∧ t.commitments = st.pub.digests.toList := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  have hu := FlockComplete.JsonRT.unitSample_of (FlockComplete.JsonRT.hmOut_loadPublic hl) hd
  obtain ⟨population, a, b, draw, sample, -, hg, hof, hp, htp, hti, htc, -⟩ := table_reads ht
  have hdraw : draw = norm (Verity.Flock.Plain.subset n #[h]) := by
    simp only [J.get, hu] at hg
    exact (Except.ok.inj hg).symm
  subst hdraw
  obtain ⟨hn, -, hun, -⟩ := subset_decoded hof
  exact ⟨htp.trans (hp.symm.trans hn), by rw [hti, hun], htc⟩

set_option maxHeartbeats 4000000 in
/-- What a sampled statement's public file holds: as many instances as the sample proves, and, when it has no shared
rows, its sampled units' rows of the population's digests. -/
theorem drawn_spec {c : Circuit} {pub pub' : Public} {d : Lean.Json} (h : HmRow.drawn c pub d = .ok pub') :
    ∃ D, Draw.UnitSample.ofJson d = .ok D ∧ D.population = pub.n ∧
      pub'.population = some (pub.n, pub.digests, pub.outputs) ∧ pub'.n = D.proved.size ∧
      (pub'.tables = none ↔ pub.tables = none) ∧
      (pub.tables = none → pub'.digests = D.proved.foldl (fun acc u =>
        acc ++ pub.digests.extract (u * c.ports.size) (u * c.ports.size + c.ports.size)) #[]) := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    have hc := ‹¬(_ || _) = true›
    simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hc
    exact ⟨_, ‹Draw.UnitSample.ofJson d = Except.ok _›, hc.1, rfl, rfl, by simp, fun ht => by simp [ht]⟩

/-- The digests of a loaded public file with no shared rows are the 128-byte slices of its body, a row of every instance
in turn. -/
theorem loadPublic_slices {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public}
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

/-- The commitments of the table at the one-unit subset sample are unit `h`'s rows of the file's body, which is `n`
instances of a 128-byte commitment per port. -/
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
    simp only [J.get, FlockComplete.JsonRT.unitSample_of (FlockComplete.JsonRT.hmOut_loadPublic hl) hd] at hg
    exact (Except.ok.inj hg).symm
  subst hdraw
  obtain ⟨hpop, -, hun, hpr⟩ := subset_decoded hof
  have hdr : HmRow.drawn { st.c with outPorts := #[] } pop (norm (Verity.Flock.Plain.subset n #[h])) = .ok st.pub := hd
  obtain ⟨D, hof', hpn, -, -, hshared, hdigests⟩ := drawn_spec hdr
  obtain rfl := Except.ok.inj (hof.symm.trans hof')
  have hnone := hshared.1 hnone'
  rw [hpop] at hpn
  obtain ⟨nl, hnl, hdig⟩ := loadPublic_slices (FlockComplete.JsonRT.hmOut_loadPublic hl) hnone
  have hlt : h < n := by
    rw [← hpop]
    exact (Layout.ofJson_lt hof).1 h (by rw [hun]; simp)
  have hsize := loadPublic_size (FlockComplete.JsonRT.hmOut_loadPublic hl) hnone hnl
  rw [← hpn] at hsize hdig
  refine ⟨nl, hnl, hlt, by simpa [Circuit.outWords] using hsize, ?_⟩
  rw [htc, hdigests hnone, hpr, ← hdig]
  simp

end FlockArgument
