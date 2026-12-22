import Proofs.Flock.Chain.PlacedTable
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Claims.JsonNorm
import evidence.Constructions.Flock.Plain

/-!
# The instances of the executable's table are the sample's units

For a statement `Stmt.setupHidden` set up at a sample `d` and the table the executable reads of it:
`table_sample` says the table's instances are the units `d` decodes to, of `d`'s population, and
`table_commitments` that its commitments are the public file's rows of those units. `table_shape`: the wiring
and the rows are read from the circuit alone, so two statements of one circuit give the same.
`table_subset_one` is the first two at the executable's own one-unit subset sample (`ofJson_subset_one`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Discharge FlockDeploy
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
theorem table_shape {st st' : Stmt} (hc : st'.c = st.c) {t t' : Table} (h : Verity.Flock.Argument.table st = .ok t)
    (h' : Verity.Flock.Argument.table st' = .ok t') : t.wiring = t'.wiring ∧ t.rows = t'.rows := by
  have key : ∀ {s : Stmt} {x : Table}, Verity.Flock.Argument.table s = .ok x → Verity.Flock.Argument.Table.read s = .ok x := by
    intro s x hx
    unfold Verity.Flock.Argument.table at hx
    obtain ⟨r, hr, hx⟩ := except_bind_ok hx
    split at hx
    · cases hx; exact hr
    · cases hx
  exact read_shape hc (key h) (key h')

/-- A rebuilt object of distinct keys holds each field's rebuilt value under its key, nothing under another
key, and as many fields. -/
theorem normObj_fields {l : List (String × Json)} (hd : l.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq)) :
    ∃ N : Std.TreeMap.Raw String Json compare, Flock.norm (Json.mkObj l) = .obj N ∧
      (∀ k v, (k, v) ∈ l → N[k]? = some (Flock.norm v)) ∧
      (∀ k, (l.map Prod.fst).contains k = false → N[k]? = none) ∧ N.toArray.size = l.length := by
  have hwf : (Std.TreeMap.Raw.ofList l compare).WF := Std.TreeMap.Raw.WF.ofList
  let L' := (Std.TreeMap.Raw.ofList l compare).toList.map fun p => (p.1, Flock.norm p.2)
  have hd' : L'.Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) :=
    (List.pairwise_map).2 (Std.TreeMap.Raw.distinct_keys_toList hwf)
  have heq : ∀ k, (normObj L')[k]? = (Std.TreeMap.Raw.ofList L' compare)[k]? := fun k =>
    Std.TreeMap.Raw.Equiv.getElem?_eq (wf_normObj L') Std.TreeMap.Raw.WF.ofList
      ((Std.TreeMap.Raw.equiv_iff_toList_eq (wf_normObj L') Std.TreeMap.Raw.WF.ofList).2 (toList_normObj L'))
  refine ⟨normObj L', norm_obj _, fun k v hm => ?_, fun k hk => ?_, ?_⟩
  · rw [heq]
    refine Std.TreeMap.Raw.getElem?_ofList_of_mem (Std.ReflCmp.compare_self) hd' ?_
    refine List.mem_map.2 ⟨(k, v), ?_, rfl⟩
    exact (Std.TreeMap.Raw.mem_toList_iff_getElem?_eq_some hwf).2
      (Std.TreeMap.Raw.getElem?_ofList_of_mem (Std.ReflCmp.compare_self) hd hm)
  · rw [heq]
    refine Std.TreeMap.Raw.getElem?_ofList_of_contains_eq_false ?_
    show (L'.map Prod.fst).contains k = false
    rw [List.map_map, show (Prod.fst ∘ fun p : String × Json => (p.1, Flock.norm p.2)) = Prod.fst from rfl,
      Std.TreeMap.Raw.map_fst_toList_eq_keys, Std.TreeMap.Raw.contains_keys hwf,
      ← Std.TreeMap.Raw.isSome_getElem?_eq_contains hwf, Std.TreeMap.Raw.getElem?_ofList_of_contains_eq_false hk]
    rfl
  · rw [Std.TreeMap.Raw.size_toArray (wf_normObj L')]
    show (Std.TreeMap.Raw.ofList (Std.TreeMap.Raw.ofList L' compare).toList compare).size = _
    rw [Std.TreeMap.Raw.size_ofList (Std.TreeMap.Raw.distinct_keys_toList Std.TreeMap.Raw.WF.ofList),
      Std.TreeMap.Raw.length_toList Std.TreeMap.Raw.WF.ofList, Std.TreeMap.Raw.size_ofList hd', List.length_map,
      Std.TreeMap.Raw.length_toList hwf, Std.TreeMap.Raw.size_ofList hd]

/-- **The executable's one-unit subset sample decodes to that unit**, of its population, with no closure. -/
theorem ofJson_subset_one {n h : ℕ} {D : Draw.UnitSample}
    (hD : Draw.UnitSample.ofJson (Flock.norm (Verity.Flock.Plain.subset n #[h])) = .ok D) :
    D.units = #[h] ∧ D.population = n ∧ D.closure = #[] := by
  have hd : [("k", Lean.toJson (#[h] : Array ℕ).size), ("law", Json.str "subset"), ("population", Lean.toJson n),
      ("units", Lean.toJson (#[h] : Array ℕ))].Pairwise (fun a b => ¬ compare a.1 b.1 = .eq) := by simp
  obtain ⟨N, hN, hget, hnot, hsz⟩ := normObj_fields hd
  have hobj : Flock.norm (Verity.Flock.Plain.subset n #[h]) = .obj N := hN
  rw [hobj] at hD
  have key : ∀ k v, N[k]? = some v → (Json.obj N).getObjVal? k = .ok v := fun k v hk => by
    simp only [Json.getObjVal?, Std.TreeMap.Raw.get?_eq_getElem?, hk]
    rfl
  have hl : (Json.obj N).getObjVal? "law" = .ok (Json.str "subset") :=
    key _ _ (hget "law" (Json.str "subset") (by simp))
  have hp : (Json.obj N).getObjVal? "population" = .ok (Lean.toJson n) :=
    key _ _ (hget "population" (Lean.toJson n) (by simp))
  have hk : (Json.obj N).getObjVal? "k" = .ok (Lean.toJson 1) :=
    key _ _ (hget "k" (Lean.toJson (#[h] : Array ℕ).size) (by simp))
  have hu : (Json.obj N).getObjVal? "units" = .ok (Json.arr #[Lean.toJson h]) := by
    have := hget "units" (Lean.toJson (#[h] : Array ℕ)) (by simp)
    have e : Flock.norm (Lean.toJson (#[h] : Array ℕ)) = Json.arr #[Lean.toJson h] := by
      rw [show Lean.toJson (#[h] : Array ℕ) = Json.arr ((#[h] : Array ℕ).map Lean.toJson) from rfl, norm_arr]
      simp only [List.map_toArray, List.map_cons, List.map_nil]
      rfl
    rw [e] at this
    exact key _ _ this
  have hc : (Json.obj N).getObjVal? "closure" = .error "property not found: closure" := by
    simp only [Json.getObjVal?, Std.TreeMap.Raw.get?_eq_getElem?, hnot "closure" (by simp)]
    rfl
  have ho : (Json.obj N).getObj? = .ok N := rfl
  have hsz' : N.toArray.size = 4 := hsz
  unfold Draw.UnitSample.ofJson at hD
  have hnat : ∀ (x : ℕ) c, J.asNat (Lean.toJson x) c = .ok x := fun _ _ => rfl
  have hm : Array.mapM (fun x => J.asNat x "U2: a drawn unit") #[Lean.toJson h] = .ok #[h] := by
    rw [Array.mapM_eq_mapM_toList]
    simp only [List.mapM_cons, List.mapM_nil, hnat]
    rfl
  simp only [J.nat, J.arr, J.str, J.get, J.asStr, J.asArr, hl, hp, hk, hu, hc, ho, hsz', bind, Except.bind,
    Json.getArr?, Json.getStr?, pure, Except.pure, hnat, hm] at hD
  repeat' split at hD
  all_goals first
    | (obtain rfl := Except.ok.inj hD; exact ⟨rfl, rfl, rfl⟩)
    | cases hD

/-- **The table of a statement set up at the executable's one-unit subset sample**: it claims that unit alone,
of the sample's population, and its commitments are the public file's rows of that unit. -/
theorem table_subset_one {n u : ℕ}
    (h : Stmt.setupHidden tags cf pf coins tables (some (Flock.norm (Verity.Flock.Plain.subset n #[u]))) partition
      program = .ok st) {t : Table} (hp : Parsed t st) :
    t.ids = [u] ∧ t.population = n ∧ ∃ pop, HmOut.loadPublic tags st.c pf = .ok pop ∧
      t.commitments = (pop.digests.extract (u * st.c.ports.size) (u * st.c.ports.size + st.c.ports.size)).toList := by
  obtain ⟨D, hD, hids, hpop, -⟩ := table_sample h hp
  obtain ⟨hu, hn, hcl⟩ := ofJson_subset_one hD
  obtain ⟨pop, D', hl, hD', hcom⟩ := table_commitments h hp
  obtain rfl := Except.ok.inj (hD.symm.trans hD')
  refine ⟨by rw [hids, hu], hpop.trans hn, pop, hl, ?_⟩
  rw [hcom]
  unfold Draw.UnitSample.proved
  rw [hcl, hu]
  simp

end FlockChain
