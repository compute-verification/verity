import Proofs.Flock.Argument.Statement.Parse
import Proofs.Flock.Argument.Statement.Sample

/-!
# The table of a one-unit sample, from another statement of the same circuit

`Statement.table` reads the wiring and the rows from the circuit alone, so what it accepts of the circuit on
one statement it accepts on every other (`read_transfer`, with none of its loops walked). What it asks of the
public file, a statement set up at the executable's own one-unit subset sample has (`subset_public`), unless
the file has shared rows. `table_of_circuit`: such a statement has a table and ports where another statement of
its circuit has a table.
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

theorem ok_bind {α β : Type} (a : α) (f : α → V β) : ((Except.ok a : V α) >>= f) = f a := rfl

/-- **`Table.read` accepts a statement of a circuit it accepted before**, with the same wiring and rows, when
the statement's public file is what the map reads: a sampled population with no closure and no shared rows, and
a digest per instance and port. -/
theorem read_transfer {st st' : Stmt} (hc : st'.c = st.c) {t : Table} (h : read st = .ok t) {n : ℕ}
    {a : Array ByteArray} {b : Array ℕ} {d : Lean.Json} {D : Draw.UnitSample}
    (population : st'.pub.population = some (n, a, b))
    (draw : J.get st'.pub.header "unit_draw" "public file" = .ok d) (sample : Draw.UnitSample.ofJson d = .ok D)
    (closure : D.closure = #[]) (drawn : D.population = n) (units : D.units.size = st'.n)
    (plain : st'.pub.tables = none) (digests : st'.pub.digests.size = st'.n * st'.c.ports.size) :
    read st' = .ok ⟨t.wiring, t.rows, n, D.units.toList, st'.pub.digests.toList⟩ := by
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

set_option maxHeartbeats 4000000 in
/-- What a sampled statement's public file records of the sample: the population it was drawn from, and as many
instances as the sample proves. -/
theorem drawn_fields {c : Circuit} {pub pub' : Public} {d : Lean.Json} (h : HmRow.drawn c pub d = .ok pub') :
    pub'.population = some (pub.n, pub.digests, pub.outputs) ∧
      ∃ D, Draw.UnitSample.ofJson d = .ok D ∧ pub'.n = D.proved.size := by
  unfold HmRow.drawn at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, _, ‹Draw.UnitSample.ofJson d = Except.ok _›, rfl⟩

/-- **The public file of a statement set up at the one-unit subset sample**, with no shared rows: everything
`read_transfer` asks of it, the unit inside the population, and a 128-byte digest per port. -/
theorem subset_public {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st) (plain : st.pub.tables = none) :
    ∃ a b D, st.pub.population = some (n, a, b) ∧
      J.get st.pub.header "unit_draw" "public file" = .ok (norm (Verity.Flock.Plain.subset n #[h])) ∧
      Draw.UnitSample.ofJson (norm (Verity.Flock.Plain.subset n #[h])) = .ok D ∧ D.closure = #[] ∧
      D.population = n ∧ D.units = #[h] ∧ st.n = 1 ∧ h < n ∧ st.pub.digests.size = st.c.ports.size ∧
      ∀ x ∈ st.pub.digests, x.size = 128 := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  have hdr : HmRow.drawn { st.c with outPorts := #[] } pop (norm (Verity.Flock.Plain.subset n #[h])) = .ok st.pub := hd
  obtain ⟨population, D, hof, size⟩ := drawn_fields hdr
  have hn : D.population = n := Except.ok.inj ((ofJson_population hof).symm.trans (subset_population n h))
  obtain ⟨⟨a', ha', hm'⟩, hcl, -⟩ := Composed.ofJson_shape hof
  obtain ⟨a'', ha'', hm''⟩ := subset_units n h
  rw [ha''] at ha'
  cases ha'
  have units : D.units = #[h] := Except.ok.inj (hm'.symm.trans hm'')
  have closure := hcl (subset_closure n h)
  have proved : D.proved = #[h] := by
    rw [Draw.UnitSample.proved, closure, units]
    rfl
  have hpn : pop.n = n := (drawn_population hof hdr).symm.trans hn
  have lt : h < n := by
    rw [← hn]
    exact (Layout.ofJson_lt hof).1 h (by rw [units]; simp)
  have none := drawn_tables hdr plain
  obtain ⟨nl, hnl, hdig⟩ := loadPublic_slices (loadPublic_row hl) none
  have body := loadPublic_size (loadPublic_row hl) none hnl
  have full : 128 * (pop.n * st.c.ports.size) ≤ (pf.extract (nl + 1) pf.size).size := by
    rw [body]
    exact Nat.le_add_right _ _
  have digests := drawn_digests hof none hdr
  rw [proved] at digests
  simp only [List.foldl_toArray', List.foldl_cons, List.foldl_nil, Array.empty_append] at digests
  have room : h * st.c.ports.size + st.c.ports.size ≤ pop.n * st.c.ports.size := by
    rw [hpn, ← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ lt
  have total : pop.digests.size = pop.n * st.c.ports.size := by rw [hdig]; simp
  refine ⟨_, _, D, hpn ▸ population, ?_, hof, closure, hn, units, ?_, lt, ?_, fun x hx => ?_⟩
  · simp only [J.get, FlockComplete.JsonRT.unitSample_of (loadPublic_row hl) hd]
  · rw [(HiddenExec.setupHidden_n hs).1, size, proved]
    rfl
  · rw [digests, Array.size_extract, total]
    show min (h * st.c.ports.size + st.c.ports.size) _ - h * st.c.ports.size = _
    omega
  · rw [digests] at hx
    have mem : x ∈ pop.digests := by
      obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hx
      rw [Array.getElem_extract]
      exact Array.getElem_mem _
    rw [hdig] at mem
    obtain ⟨i, hi, rfl⟩ := Array.mem_map.1 mem
    have hi' : i < pop.n * st.c.ports.size := by simpa using hi
    rw [ByteArray.size_extract]
    omega

/-- **Every row position of a parsed table is inside its instance.** -/
theorem Parsed.small {t : Table} {st : Stmt} (P : Parsed t st) :
    ∀ r ∈ t.rows, ∀ g ∈ r.gates, g < t.wiring.stride := by
  intro r hr g hg
  obtain ⟨q, hq, rfl⟩ := List.getElem_of_mem hr
  rw [P.rows.1] at hq
  by_cases last : q + 1 < st.c.ports.size
  · obtain ⟨r', at_, gates⟩ := P.rows.2 q last
    obtain rfl := Option.some.inj ((List.getElem?_eq_getElem (by rw [P.rows.1]; exact hq)).symm.trans at_)
    rw [gates] at hg
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hg
    have hx := List.mem_range.1 hx
    have words : (Typed.starts st.c)[q]! + st.c.ports[q]!.words ≤
        Array.foldl (fun a p => a + p.words) 0 st.c.ports.pop := by
      rw [pop_words, Layout.starts_get st.c hq]
      have take : ((st.c.ports.toList.take (q + 1)).map (·.words)).sum =
          ((st.c.ports.toList.take q).map (·.words)).sum + st.c.ports[q]!.words := by
        rw [List.take_succ_eq_append_getElem (by simpa using hq), getElem!_pos st.c.ports q hq]
        simp
      rw [← take]
      exact List.Sublist.sum_le_sum ((List.take_sublist_take_left (by omega)).map _) fun _ _ => Nat.zero_le _
    have := P.inputs
    unfold Verity.Flock.Argument.Wiring.stride
    omega
  · obtain ⟨r', at_, len, out⟩ := P.output
    obtain rfl : q = st.c.ports.size - 1 := by omega
    obtain rfl := Option.some.inj ((List.getElem?_eq_getElem (by rw [P.rows.1]; exact hq)).symm.trans at_)
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hg
    obtain ⟨u, i, hu, -, -, -, -, col, get⟩ := out (j / 16) (by omega)
    have at_ := get (j % 16) (Nat.mod_lt _ (by decide))
    rw [Nat.div_add_mod, List.getElem?_eq_getElem hj] at at_
    rw [Option.some.inj at_]
    have units : t.wiring.units = st.c.upv := P.reads.units
    have rows : t.wiring.rows = st.c.unit.constPos := P.reads.rows
    have hmul : (u + 1) * t.wiring.rows ≤ t.wiring.units * t.wiring.rows := Nat.mul_le_mul_right _ (by omega)
    have := Nat.mod_lt j (show 0 < 16 by decide)
    unfold Verity.Flock.Argument.Wiring.stride
    rw [Nat.add_mul] at hmul
    omega

/-- A traversal whose every step accepts accepts. -/
theorem mapM_accepts {α β ε : Type} {f : α → Except ε β} :
    ∀ {l : List α}, (∀ a ∈ l, ∃ b, f a = .ok b) → ∃ l', l.mapM f = .ok l'
  | [], _ => ⟨[], rfl⟩
  | a :: l, h => by
      obtain ⟨b, hb⟩ := h a List.mem_cons_self
      obtain ⟨bs, hbs⟩ := mapM_accepts fun a' ha' => h a' (List.mem_cons_of_mem _ ha')
      exact ⟨b :: bs, by rw [List.mapM_cons, hb]; simp only [hbs]; rfl⟩

/-- A row whose positions are inside the instance is a port of every instance of the population. -/
theorem port_accepts {t : Table} {h p : ℕ} (lt : h < t.population) (hp : p < t.rows.length)
    (small : ∀ r ∈ t.rows, ∀ g ∈ r.gates, g < t.wiring.stride) : ∃ port, t.port h p = .ok port := by
  unfold Verity.Flock.Argument.Table.port
  rw [List.getElem?_eq_getElem hp]
  dsimp only
  obtain ⟨gates, placed⟩ := mapM_accepts (l := t.rows[p].gates)
    (f := fun i => (if lt : t.wiring.place h i < t.circuit.size then pure (⟨_, lt⟩ : t.circuit.Gate)
      else throw "statement: a port outside the circuit" : V t.circuit.Gate)) fun g hg => by
    have inside : t.wiring.place h g < t.circuit.size := by
      have := small _ (List.getElem_mem hp) g hg
      have := Nat.mul_le_mul_right t.wiring.stride (Nat.succ_le_of_lt lt)
      show h * t.wiring.stride + g < t.population * t.wiring.stride
      rw [Nat.succ_mul] at this
      omega
    exact ⟨⟨_, inside⟩, dite_eq_left inside⟩
  rw [placed]
  exact ⟨_, rfl⟩

/-- **`Table.ports` accepts a table of one instance** of its population, with a 128-byte commitment per row and
every row position inside the instance. -/
theorem ports_accepts {t : Table} {h : ℕ} (ids : t.ids = [h]) (lt : h < t.population) (pos : 0 < t.rows.length)
    (len : t.commitments.length = t.rows.length) (size : ∀ c ∈ t.commitments, c.size = 128)
    (small : ∀ r ∈ t.rows, ∀ g ∈ r.gates, g < t.wiring.stride) : ∃ l, t.ports = .ok l := by
  have key : ∀ b : Bool, ∃ ys, List.mapM (fun x : ℕ × ℕ × ℕ => (do
        let port ← t.port x.2.1 x.2.2
        pure (port, Verity.Flock.Argument.rowBits 1024 (t.commitments.getD (x.1 * t.rows.length + x.2.2) ByteArray.empty)) :
          V (Verity.Security.Port t.circuit.Gate × Verity.Bits 1024)))
      (List.flatMap (fun x : ℕ × ℕ =>
          List.filterMap (fun p => if ((p + 1 == t.rows.length) == b) = true then some (x.2, x.1, p) else none)
            (List.range t.rows.length)) t.ids.zipIdx) = Except.ok ys := fun b =>
    mapM_accepts fun x hx => by
      obtain ⟨⟨id, k⟩, hik, hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨p, hp, hx⟩ := List.mem_filterMap.1 hx
      split at hx
      · obtain rfl := Option.some.inj hx
        have mem := List.mem_of_getElem? (List.mk_mem_zipIdx_iff_getElem?.1 hik)
        rw [ids] at mem
        obtain rfl := List.mem_singleton.1 mem
        obtain ⟨port, hport⟩ := port_accepts lt (List.mem_range.1 hp) small
        exact ⟨_, by dsimp only; rw [hport]; rfl⟩
      · cases hx
  obtain ⟨l1, h1⟩ := key false
  obtain ⟨l2, h2⟩ := key true
  refine ⟨l1 ++ l2, ?_⟩
  unfold Verity.Flock.Argument.Table.ports
  dsimp only
  rw [ite_eq_left (by simp [ids, pos, len]; exact size)]
  erw [h1, ok_bind, h2, ok_bind]
  rfl

/-- **A statement set up at the one-unit subset sample has a table and ports**, where the executable read a
table (`Parsed`) of another statement of its circuit and its public file has no shared rows. -/
theorem table_of_circuit {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {partition : Option Lean.Json} {program : Option ByteArray} {st st' : Stmt}
    {t : Table} {n h : ℕ} (hc : st'.c = st.c) (htab : table st = .ok t) (P : Parsed t st)
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st') (plain : st'.pub.tables = none) :
    ∃ (tb : Table) (l : Verity.Security.Ports tb.circuit.Gate 1024), table st' = .ok tb ∧ tb.ports = .ok l := by
  obtain ⟨a, b, D, population, draw, sample, closure, drawn, units, one, lt, digests, size⟩ := subset_public hs plain
  have reads := read_transfer hc (read_of_table htab) population draw sample closure drawn
    (by rw [units, one]; rfl) plain (by rw [digests, one, Nat.one_mul])
  rw [units] at reads
  have rows : t.rows.length = st'.c.ports.size := by rw [hc]; exact table_ports htab
  have pos : 0 < t.rows.length := by
    obtain ⟨r, at_, -⟩ := P.output
    exact Nat.lt_of_le_of_lt (Nat.zero_le _) (List.getElem?_eq_some_iff.1 at_).1
  obtain ⟨l, ports⟩ := ports_accepts (t := ⟨t.wiring, t.rows, n, [h], st'.pub.digests.toList⟩) (h := h) rfl lt pos
    (by simp [digests, rows]) (fun c hc => size c (Array.mem_toList_iff.1 hc)) P.small
  refine ⟨_, l, ?_, ports⟩
  unfold table
  rw [reads, ok_bind]
  exact ite_eq_left (List.nodup_singleton h)

end FlockArgument
