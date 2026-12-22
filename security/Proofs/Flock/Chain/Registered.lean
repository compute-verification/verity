import Proofs.Flock.Chain.RunPremises
import evidence.Constructions.Flock.Spot
import evidence.Constructions.Flock.Reading
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Soundness.Discharge.Composed.CustodyJ

/-!
# The table of a selected child, from the verifier's own setup

What the executable's table of a statement is, as a function of the statement's public file: its claimed
instances are the units of the sample the file's header holds, its population is the file's, and its commitments
are the file's digests (`table_reads`). At the statement the verifier sets up for a selected child
(`Registered.setting`), that is `Selects.population` and `Selects.ids`, and the three digests are the
commitments the registration selects for the child from the two commitment messages (`Premises.selected`).
Two tables of one circuit file have the same wiring and rows (`Premises.same_circuit`), which at a registered
table are its chain's (`rows_of_registered`). `Premises.selects` states every field of `Selects` for one
child; the one hypothesis it leaves is that the registration's filler is a 128-byte commitment.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

theorem read_of_table {st : Stmt} {t : Table} (h : table st = .ok t) : Table.read st = .ok t := by
  unfold table at h
  obtain ⟨r, hr, h⟩ := except_bind_ok h
  split at h
  · cases h; exact hr
  · cases h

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

set_option maxHeartbeats 1000000 in
/-- **The wiring and the rows of a statement's table are its circuit's**: two statements of one circuit have
tables of the same wiring and rows, whatever their public files and samples. -/
theorem table_circuit {st st' : Stmt} {t t' : Table} (h : table st = .ok t) (h' : table st' = .ok t')
    (hc : st.c = st'.c) : t.wiring = t'.wiring ∧ t.rows = t'.rows := by
  replace h := read_of_table h
  replace h' := read_of_table h'
  unfold Table.read at h h'
  dsimp only at h h'
  rw [hc] at h
  generalize st'.c = c at h h'
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  rcases hp' : st'.pub.population with _ | ⟨population', a', b'⟩ <;> rw [hp'] at h' <;> dsimp only at h'
  · cases h'
  obtain ⟨draw, -, h⟩ := except_bind_ok h
  obtain ⟨sample, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨draw', -, h'⟩ := except_bind_ok h'
  obtain ⟨sample', -, h'⟩ := except_bind_ok h'
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h'⟩ := ite_else_throw h'
  obtain ⟨-, h'⟩ := ite_then_throw h'
  obtain ⟨-, h'⟩ := ite_else_throw h'
  rcases hback : c.ports.back? with _ | out <;> rw [hback] at h h' <;> dsimp only at h h'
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
  obtain ⟨found, hf, h⟩ := except_bind_ok h
  obtain ⟨found', hf', h'⟩ := except_bind_ok h'
  obtain rfl := Except.ok.inj (hf.symm.trans hf')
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

/-- **`Selects.wiring` and `Selects.rows` between two runs of one circuit file**: the tables of two settings
with the same tags, circuit file and tables have the same wiring and rows. -/
theorem Premises.same_circuit {s s' : Verity.Flock.Argument.Setting} {t t' : Stmt} {tb tb' : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {l' : Verity.Security.Ports tb'.circuit.Gate 1024}
    {sch sch' : _root_.Flock.Schedule} {m k0 m' k0' : ℕ} {l₀ l₁ l₀' l₁' : Accounting.Level}
    {rest rest' : List Accounting.Level} {ext ext' : ℕ} (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (P' : Premises s' t' tb' l' sch' m' k0' l₀' l₁' rest' ext')
    (tags : s.profile.files.tags = s'.profile.files.tags)
    (circuit : s.profile.files.circuitFile = s'.profile.files.circuitFile)
    (tables : s.profile.files.tables = s'.profile.files.tables) :
    tb.wiring = tb'.wiring ∧ tb.rows = tb'.rows := by
  have h := HiddenExec.setupHidden_parseC P.tags.flat
    (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup).1
  have h' := HiddenExec.setupHidden_parseC P'.tags.flat
    (setupHidden_of_plain P'.tags.hidden P'.tags.hm96 P'.count P'.setup).1
  rw [tags, circuit, tables] at h
  exact table_circuit P.table P'.table (Except.ok.inj (h.symm.trans h'))

/-- **`Selects.wiring` and `Selects.rows` at a registered table**: a table with the wiring and rows of a table
whose layout the verifier accepts has its chain's wiring, and its rows are the chain's three. -/
theorem rows_of_registered {t tb : Table} {L : Verity.Security.Sampled.PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    (registered : t.layout = .ok L) (wiring : tb.wiring = t.wiring) (rows : tb.rows = t.rows) :
    tb.wiring = t.chain.wiring ∧
      tb.rows.map (·.gates) =
        [(List.range t.chain.first).map (· + 1), (t.rows.map (·.gates)).getD 1 [], t.chain.out.toList] := by
  obtain ⟨-, -, -, r, hr, -⟩ := Verity.Flock.Argument.Table.layout_eq registered
  refine ⟨wiring, ?_⟩
  rw [rows, hr]
  rfl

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

/-- **The digests the chain's table gives a child are the commitments the registration selects for it**
from the two commitment messages, as bits. The two functions are `first` and `second` of
`evidence.Constructions.Flock.Binding` at the chain's layout, which this module cannot import. -/
theorem table_selected (c : Verity.Flock.Argument.Chain) (r₁ : List ℕ) {blocks : ℕ} (stageOne stageTwo : ByteArray)
    (i : Fin blocks) (k : Fin 2) :
    (c.table r₁ i k (fun j q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageOne (4 * j.val + q)))
        (fun q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageTwo q))).map (·.2) =
      ((Verity.Flock.Argument.pairs blocks).select (Verity.Flock.Argument.entry stageOne) (Verity.Flock.Argument.entry stageTwo) i k).map (Verity.Flock.Argument.rowBits 1024) := by
  fin_cases k <;>
    simp [Verity.Flock.Argument.Chain.table, Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read, Verity.Flock.Argument.pairs]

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

/-- `Rows.change` keeps the body it is given. -/
theorem change_body {x y : Verity.Flock.Argument.Rows} {names : Array String} {body : ByteArray}
    (h : Verity.Flock.Argument.Rows.change x names body = .ok y) : y.body = body := by
  unfold Verity.Flock.Argument.Rows.change at h
  dsimp only at h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  cases h
  rfl

theorem foldl_append (cs : List ByteArray) (b : ByteArray) :
    cs.foldl (· ++ ·) b = b ++ cs.foldl (· ++ ·) ByteArray.empty := by
  induction cs generalizing b with
  | nil => simp
  | cons c cs ih => rw [List.foldl_cons, ih, List.foldl_cons, ih (b := ByteArray.empty ++ c), ByteArray.empty_append,
      ByteArray.append_assoc]

theorem concat_size (w : ℕ) : ∀ (cs : List ByteArray), (∀ c ∈ cs, c.size = w) →
    (cs.foldl (· ++ ·) ByteArray.empty).size = w * cs.length
  | [], _ => by simp
  | c :: cs, hs => by
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.size_append, hs c (by simp),
        concat_size w cs (fun c hc => hs c (by simp [hc])), List.length_cons, Nat.mul_succ]
      omega

/-- Chunk `h` of a concatenation of chunks of one width. -/
theorem concat_extract (w : ℕ) : ∀ (cs : List ByteArray) (h : ℕ) (hh : h < cs.length), (∀ c ∈ cs, c.size = w) →
    (cs.foldl (· ++ ·) ByteArray.empty).extract (w * h) (w * h + w) = cs[h]
  | c :: cs, 0, _, hs => by
      have hc := hs c (by simp)
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.extract_append]
      simp [← hc]
  | c :: cs, h + 1, hh, hs => by
      have hc := hs c (by simp)
      rw [List.foldl_cons, foldl_append, ByteArray.empty_append, ByteArray.extract_append, hc,
        show w * (h + 1) - w = w * h by rw [Nat.mul_succ]; omega,
        show w * (h + 1) + w - w = w * h + w by rw [Nat.mul_succ]; omega,
        concat_extract w cs h (by simpa using hh) (fun c hc => hs c (by simp [hc]))]
      have : c.extract (w * (h + 1)) (w * (h + 1) + w) = ByteArray.empty := by
        rw [ByteArray.extract_eq_empty_iff, hc, Nat.mul_succ]; omega
      rw [this, ByteArray.empty_append]
      simp

/-- **The slices of the file the registration writes for an instance are the rows it was given**: when the
file's body, after byte `nl`, has the length of `2 * blocks` instances of three 128-byte rows. -/
theorem file_slices {r : Verity.Flock.Argument.Registered} {h : ℕ} {rows : List ByteArray} {pub : ByteArray}
    (hf : r.file h rows = .ok pub) (hh : h < 2 * r.blocks) (three : r.rows.size = 3)
    (filler : r.filler.size = 128) {nl : ℕ}
    (size : (pub.extract (nl + 1) pub.size).size = 384 * (2 * r.blocks)) (j : ℕ) (hj : j < 3) :
    (pub.extract (nl + 1) pub.size).extract (128 * (3 * h + j)) (128 * (3 * h + j) + 128) =
      rows.getD j ByteArray.empty := by
  unfold Verity.Flock.Argument.Registered.file at hf
  dsimp only at hf
  split at hf
  case isFalse => cases hf
  rename_i checked
  obtain ⟨y, hy, hf⟩ := except_bind_ok hf
  have hb := change_body hy
  obtain rfl : y.file = pub := Except.ok.inj hf
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at checked
  obtain ⟨len, sz⟩ := checked
  have sz' : ∀ c ∈ rows, c.size = 128 := fun c hc => sz c hc
  generalize hcat : rows.foldl (· ++ ·) ByteArray.empty = cat at hb
  generalize hoth : Array.foldl (fun b _ => b ++ r.filler) ByteArray.empty r.rows = other at hb
  have hbody : y.body =
      ((List.range (2 * r.blocks)).map fun g => if (g == h) = true then cat else other).foldl (· ++ ·)
        ByteArray.empty := by
    rw [hb, List.foldl_map]
  have hcat_size : cat.size = 384 := by rw [← hcat, concat_size 128 rows sz', len, three]
  have hother : other.size = 384 := by
    have : other = ((r.rows.toList.map fun _ => r.filler)).foldl (· ++ ·) ByteArray.empty := by
      rw [← hoth, ← Array.foldl_toList, List.foldl_map]
    rw [this, concat_size 128 _ (by simp [filler])]
    simp [three]
  have hchunks : ∀ c ∈ (List.range (2 * r.blocks)).map fun g => if (g == h) = true then cat else other,
      c.size = 384 := by
    intro c hc
    obtain ⟨g, -, rfl⟩ := List.mem_map.1 hc
    split <;> assumption
  have hbsize : y.body.size = 384 * (2 * r.blocks) := by
    rw [hbody, concat_size 384 _ hchunks]
    simp
  have hfile : y.file = (y.header ++ "\n").toUTF8 ++ y.body := rfl
  have hsuf : y.file.extract (nl + 1) y.file.size = y.body := by
    rw [hfile] at size ⊢
    have hk : nl + 1 = (y.header ++ "\n").toUTF8.size := by
      simp only [ByteArray.size_extract, ByteArray.size_append] at size
      omega
    exact ByteArray.extract_append_eq_right hk ByteArray.size_append
  rw [hsuf]
  have h1 : y.body.extract (128 * (3 * h + j)) (128 * (3 * h + j) + 128) =
      (y.body.extract (384 * h) (384 * h + 384)).extract (128 * j) (128 * j + 128) := by
    rw [extract_extract' (by omega) (by omega)]
    congr 1 <;> omega
  rw [h1, hbody, concat_extract 384 _ h (by simpa using hh) hchunks]
  simp only [List.getElem_map, List.getElem_range, beq_self_eq_true, ite_true]
  rw [← hcat, concat_extract 128 rows j (by omega) sz']
  simp [List.getD_eq_getElem?_getD, show j < rows.length by omega]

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

/-- **The table of a run's statement at a one-unit subset sample**: it claims that unit alone, of the sample's
population, and its commitments are that unit's 128-byte slices of the public file's body. -/
theorem Premises.child {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
    {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext n h : ℕ}
    (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) (sample : s.sample = Verity.Flock.Plain.subset n #[h]) :
    tb.population = n ∧ tb.ids = [h] ∧
      ∃ nl, findByte s.profile.files.publicFile 10 = some nl ∧ h < n ∧
        (s.profile.files.publicFile.extract (nl + 1) s.profile.files.publicFile.size).size =
          128 * (n * t.c.ports.size) ∧
        tb.commitments = (((Array.range (n * t.c.ports.size)).map fun i =>
          (s.profile.files.publicFile.extract (nl + 1) s.profile.files.publicFile.size).extract (128 * i)
            (128 * i + 128)).extract (h * t.c.ports.size) (h * t.c.ports.size + t.c.ports.size)).toList := by
  have hs := P.setup
  rw [sample] at hs
  have hst := (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count hs).1
  obtain ⟨hp, hi, -⟩ := table_subset hst P.table
  exact ⟨hp, hi, table_rows hst P.table⟩

/-- **`Selects.population`, `Selects.ids` and `Selects.commitments` at a registered child**: the table of the
statement the verifier sets up for child `k` of block `i` has population `2 * blocks` and claims instance
`2i + k` alone; and when the table has three rows and the registration's filler is a 128-byte
commitment, its three digests are the commitments the registration selects for the child from the
two commitment messages, which as bits are the digests of the chain's table (`table_selected`). -/
theorem Premises.selected {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
    {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) :
    tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧
      (tb.rows.length = 3 → r.filler.size = 128 → ∀ j < 3,
        tb.commitments.getD j .empty = (r.commitments stageOne stageTwo i k).getD j .empty) := by
  obtain ⟨pub, written, hpub, -, sample⟩ := Verity.Flock.Argument.Registered.setting_eq r h
  obtain ⟨hp, hi, nl, -, hlt, hsize, hc⟩ := P.child sample
  refine ⟨hp, hi, fun rows filler j hj => ?_⟩
  have ports : t.c.ports.size = 3 := (table_ports P.table).symm.trans rows
  rw [hpub, ports] at hsize hc
  have three : r.rows.size = 3 := by
    have hf := written
    unfold Verity.Flock.Argument.Registered.file at hf
    dsimp only at hf
    split at hf
    case isFalse => cases hf
    rename_i checked
    simp only [Bool.and_eq_true, beq_iff_eq] at checked
    rw [← checked.1]
    fin_cases k <;> rfl
  rw [hc, slices_getD _ hlt hj]
  exact file_slices written hlt three filler (by rw [hsize]; omega) j hj

/-- **The fields of `Selects` at a registered child.** For the statement the verifier sets up for child `k`
of block `i`, and a registered table of the same tags, circuit file and tables whose layout the verifier
accepts: the child's table has the registered chain's wiring and three rows, population `2 * blocks`, claims
instance `2i + k` alone, its ports are the ones read from it, and, when the registration's filler is a
128-byte commitment, its three digests are the chain's table's at the two commitment messages. -/
theorem Premises.selects {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s s' : Verity.Flock.Argument.Setting} {t t' : Stmt}
    {tb tb' : Table} {l : Verity.Security.Ports tb.circuit.Gate 1024}
    {l' : Verity.Security.Ports tb'.circuit.Gate 1024} {sch sch' : _root_.Flock.Schedule} {m k0 m' k0' : ℕ}
    {l₀ l₁ l₀' l₁' : Accounting.Level} {rest rest' : List Accounting.Level} {ext ext' : ℕ}
    (h : r.setting stageOne stageTwo i k = .ok s) (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (P' : Premises s' t' tb' l' sch' m' k0' l₀' l₁' rest' ext')
    (tags : s.profile.files.tags = s'.profile.files.tags)
    (circuit : s.profile.files.circuitFile = s'.profile.files.circuitFile)
    (tables : s.profile.files.tables = s'.profile.files.tables)
    {L : Verity.Security.Sampled.PortLayout (tb'.chain.circuit (2 * (tb'.population / 2)))}
    (registered : tb'.layout = .ok L) :
    tb.wiring = tb'.chain.wiring ∧ tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧
      tb.ports = .ok l ∧
      tb.rows.map (·.gates) =
        [(List.range tb'.chain.first).map (· + 1), (tb'.rows.map (·.gates)).getD 1 [], tb'.chain.out.toList] ∧
      (r.filler.size = 128 →
        [Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 0 .empty), Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 1 .empty),
            Verity.Flock.Argument.rowBits 1024 (tb.commitments.getD 2 .empty)] =
          (tb'.chain.table ((tb'.rows.map (·.gates)).getD 1 []) (blocks := r.blocks) i k
            (fun j q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageOne (4 * j.val + q)))
            (fun q => Verity.Flock.Argument.rowBits 1024 (Verity.Flock.Argument.entry stageTwo q))).map (·.2)) := by
  obtain ⟨hw, hr⟩ := P.same_circuit P' tags circuit tables
  obtain ⟨hw', hrows⟩ := rows_of_registered registered hw hr
  obtain ⟨hp, hi, hc⟩ := P.selected h
  refine ⟨hw', hp, hi, P.ports, hrows, fun filler => ?_⟩
  have three : tb.rows.length = 3 := by simpa using congrArg List.length hrows
  refine Eq.trans ?_ (table_selected tb'.chain _ (blocks := r.blocks) stageOne stageTwo i k).symm
  rw [hc three filler 0 (by omega), hc three filler 1 (by omega), hc three filler 2 (by omega)]
  have hk : k.val = 0 ∨ k.val = 1 := by have := k.isLt; change k.val < 2 at this; omega
  rcases hk with hk | hk <;>
    simp [Verity.Flock.Argument.Registered.commitments, Verity.Flock.Argument.Registered.shape,
      Verity.Security.Sampled.PortShape.select, Verity.Security.Sampled.PortShape.read,
      Verity.Flock.Argument.pairs, hk]

end FlockChain
