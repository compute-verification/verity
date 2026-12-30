module

import all Lean.Data.Json.Basic
import all Lean.Data.Json.FromToJson.Basic
import all Init.Data.Ord.String
import all Init.Data.String.Defs
public import Proofs.Constructions.Flock.Statement.Loops
public import constructions.Flock.Statement
public import Proofs.Flock.Claims.Complete.Json.Stmt
public import Proofs.Flock.Soundness.Discharge.Composed.CustodyJ
public import Proofs.Flock.Soundness.Discharge.Layout.Drawn
public import Proofs.Flock.Soundness.Refine.Walk
public import evidence.Constructions.Flock.Plain

/-!
# The executable's table of a statement set up at a sample

A table's wiring and rows are read from the circuit alone and the rest from the public file (`SampledPublic`):
`read_public` and `read_transfer`. `table_subset`: at a one-unit subset sample, the table claims that unit alone, and
its commitments are that unit's slices of the public file's body.
-/

@[expose] public section

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge
open Lean (Json)
open Verity.Flock.Argument (Table table)
open FlockComplete (ok_bind)

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {d : Lean.Json}

/-- What `Table.read` accepts a public file for: it holds a sample `D` of a population of `n` with no closure and no
shared rows, and a digest per instance and port. -/
structure SampledPublic (st : Stmt) (n : ℕ) (D : Draw.UnitSample) : Prop where
  population : ∃ a b, st.pub.population = some (n, a, b)
  draw : ∃ d, J.get st.pub.header "unit_draw" "public file" = .ok d ∧ Draw.UnitSample.ofJson d = .ok D
  closure : D.closure = #[]
  drawn : D.population = n
  units : D.units.size = st.n
  plain : st.pub.tables = none
  digests : st.pub.digests.size = st.n * st.c.ports.size

/-- A table is read from its statement's circuit and public file: the instances are the sample's units, and the
commitments the file's digests. -/
theorem read_public {st : Stmt} {t : Table} (h : Table.read st = .ok t) : ∃ n D, SampledPublic st n D ∧
    t = ⟨t.wiring, t.rows, n, D.units.toList, st.pub.digests.toList⟩ := by
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, hdraw, h⟩ := except_bind_ok h
  obtain ⟨sample, hsample, h⟩ := except_bind_ok h
  obtain ⟨h1, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨h5, h⟩ := ite_else_throw h
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h <;> dsimp only at h
  · cases h
  obtain ⟨h6, h⟩ := ite_else_throw h
  obtain ⟨src, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨found, -, h⟩ := except_bind_ok h
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h <;> dsimp only at h
  · cases h
  obtain ⟨ps, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain rfl := Except.ok.inj h
  simp only [Bool.and_eq_true, beq_iff_eq, Array.isEmpty_iff, Option.isNone_iff_eq_none] at h1 h5 h6
  exact ⟨population, sample, ⟨⟨a, b, hp⟩, ⟨draw, hdraw, hsample⟩, h1.1.1, h1.1.2, h1.2, h5.2, h6.2⟩, rfl⟩

/-- `Table.read` accepts a statement of a circuit it accepted before, with the same wiring and rows, when it accepts
the public file. -/
theorem read_transfer {st st' : Stmt} (hc : st'.c = st.c) {t : Table} (h : Table.read st = .ok t) {n : ℕ}
    {D : Draw.UnitSample} (P : SampledPublic st' n D) :
    Table.read st' = .ok ⟨t.wiring, t.rows, n, D.units.toList, st'.pub.digests.toList⟩ := by
  obtain ⟨⟨a, b, population⟩, ⟨d, draw, sample⟩, closure, drawn, units, plain, digests⟩ := P
  rw [hc] at digests
  unfold Verity.Flock.Argument.Table.read at h ⊢
  dsimp only at h ⊢
  rw [hc, population]
  dsimp only
  rw [draw, ok_bind, sample, ok_bind]
  rcases hp : st.pub.population with _ | ⟨_, _, _⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨h1, h⟩ := ite_else_throw h
  obtain ⟨h2, h⟩ := ite_else_throw h
  obtain ⟨h3, h⟩ := ite_then_throw h
  obtain ⟨h4, h⟩ := ite_else_throw h
  rw [ite_eq_left (by simp [closure, drawn, units]), ite_eq_left h1, ite_eq_left h2, ite_eq_right h3,
    ite_eq_left (by simp only [Bool.and_eq_true] at h4 ⊢; exact ⟨h4.1, by rw [plain]; rfl⟩)]
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h <;> dsimp only at h ⊢
  · cases h
  obtain ⟨h5, h⟩ := ite_else_throw h
  rw [ite_eq_left (by simp only [Bool.and_eq_true] at h5 ⊢; exact ⟨h5.1, by simpa using digests⟩)]
  obtain ⟨src, hsrc, h⟩ := except_bind_ok h
  rw [hsrc, ok_bind]
  obtain ⟨_, hzero, h⟩ := except_bind_ok h
  rw [hzero, ok_bind]
  obtain ⟨h6, h⟩ := ite_else_throw h
  rw [ite_eq_left h6]
  obtain ⟨found, hfound, h⟩ := except_bind_ok h
  rw [hfound, ok_bind]
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h <;> dsimp only at h ⊢
  · cases h
  obtain ⟨ps, hps, h⟩ := except_bind_ok h
  rw [hps, ok_bind]
  obtain ⟨h7, h⟩ := ite_else_throw h
  rw [ite_eq_left h7]
  obtain rfl := Except.ok.inj h
  rfl

/-- Two statements of one circuit give tables of one wiring and the same rows. -/
theorem table_shape {st st' : Stmt} (hc : st'.c = st.c) {t t' : Table} (h : table st = .ok t)
    (h' : table st' = .ok t') : t.wiring = t'.wiring ∧ t.rows = t'.rows := by
  obtain ⟨n, D, P, -⟩ := read_public (read_of_table h')
  obtain rfl := Except.ok.inj ((read_of_table h').symm.trans (read_transfer hc (read_of_table h) P))
  exact ⟨rfl, rfl⟩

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
  refine ⟨Except.ok.inj ((ofJson_population hof).symm.trans (show _ = Except.ok n from rfl)), hc, hu, ?_⟩
  rw [Draw.UnitSample.proved, hc, hu]
  rfl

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

set_option maxHeartbeats 4000000 in
/-- The body of a loaded public file with no shared rows: its length, and the digests, which are its 128-byte slices, a
row of every instance in turn. -/
theorem loadPublic_body {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public}
    (h : HmRow.loadPublic tags c f = .ok pop) (ht : pop.tables = none) : ∃ nl, findByte f 10 = some nl ∧
      (f.extract (nl + 1) f.size).size = 128 * (pop.n * c.ports.size) + 2 * pop.n * c.outWords ∧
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
    | (with_reducible have hc := ‹¬((f.extract _ f.size).size != _) = true›
       with_reducible have hf := ‹findByte f 10 = some _›
       refine ⟨_, hf, by simpa [HmRow.BC_BYTES] using hc, ?_⟩
       simp [HmRow.BC_BYTES])
    | (exfalso
       with_reducible have hp := ‹(pure _ : V (Option Tables)) = Except.ok _›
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

/-- The public file of a statement set up at the one-unit subset sample, with no shared rows, is the unit's, and its
digests are the unit's rows of the file's body, which is `n` instances of a 128-byte commitment per port. -/
theorem subset_public {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st) (plain : st.pub.tables = none) :
    ∃ D nl, SampledPublic st n D ∧ D.units = #[h] ∧ st.n = 1 ∧ h < n ∧ findByte pf 10 = some nl ∧
      (pf.extract (nl + 1) pf.size).size = 128 * (n * st.c.ports.size) ∧
      st.pub.digests = ((Array.range (n * st.c.ports.size)).map fun i =>
        (pf.extract (nl + 1) pf.size).extract (128 * i) (128 * i + 128)).extract (h * st.c.ports.size)
          (h * st.c.ports.size + st.c.ports.size) := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  have hdr : HmRow.drawn { st.c with outPorts := #[] } pop (norm (Verity.Flock.Plain.subset n #[h])) = .ok st.pub := hd
  obtain ⟨D, hof, hpn, population, size, shared, digests⟩ := drawn_spec hdr
  obtain ⟨hn, closure, units, proved⟩ := subset_decoded hof
  obtain rfl : pop.n = n := hpn.symm.trans hn
  have none := shared.1 plain
  obtain ⟨nl, hnl, body, hdig⟩ := loadPublic_body (FlockComplete.JsonRT.hmOut_loadPublic hl) none
  have lt : h < pop.n := hn ▸ (Layout.ofJson_lt hof).1 h (by rw [units]; simp)
  have one : st.n = 1 := by rw [(HiddenExec.setupHidden_n hs).1, size, proved]; rfl
  have rows := digests none
  rw [proved, hdig] at rows
  simp only [List.foldl_toArray', List.foldl_cons, List.foldl_nil, Array.empty_append] at rows
  refine ⟨D, nl, ⟨⟨_, _, population⟩, ⟨_, ?_, hof⟩, closure, hn, by rw [units, one]; rfl, plain, ?_⟩, units, one, lt, hnl,
    by simpa [Circuit.outWords] using body, rows⟩
  · simp only [J.get, FlockComplete.JsonRT.unitSample_of (FlockComplete.JsonRT.hmOut_loadPublic hl) hd]
  · have := Nat.mul_le_mul_right st.c.ports.size (Nat.succ_le_of_lt lt)
    rw [Nat.succ_mul] at this
    rw [rows, one]
    simp
    omega

/-- The table of a statement set up at the one-unit subset sample claims that unit alone, of the sample's population,
and its commitments are the unit's rows of the public file's body. -/
theorem table_subset {t : Table} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st) (ht : table st = .ok t) :
    t.population = n ∧ t.ids = [h] ∧ ∃ nl, h < n ∧
      (pf.extract (nl + 1) pf.size).size = 128 * (n * st.c.ports.size) ∧
      t.commitments = (((Array.range (n * st.c.ports.size)).map fun i =>
        (pf.extract (nl + 1) pf.size).extract (128 * i) (128 * i + 128)).extract (h * st.c.ports.size)
          (h * st.c.ports.size + st.c.ports.size)).toList := by
  obtain ⟨_, _, P', -⟩ := read_public (read_of_table ht)
  obtain ⟨D, nl, P, units, -, lt, -, size, rows⟩ := subset_public hs P'.plain
  have same := Except.ok.inj ((read_of_table ht).symm.trans (read_transfer rfl (read_of_table ht) P))
  exact ⟨congrArg Table.population same, (congrArg Table.ids same).trans (congrArg Array.toList units), nl, lt, size,
    (congrArg Table.commitments same).trans (congrArg Array.toList rows)⟩

end FlockArgument
