module

public import Proofs.Constructions.Flock.Statement.Parse
public import Proofs.Constructions.Flock.Statement.Sample

/-!
# The table of a one-unit sample, from another statement of the same circuit

`table_of_circuit`: a statement set up at the executable's one-unit subset sample has a table and ports where another
statement of its circuit has a table, unless its public file has shared rows.
-/

@[expose] public section

namespace FlockArgument

open Flock FlockSoundness FlockSoundness.Discharge
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)
open FlockComplete (ok_bind)

/-- Every row position of a parsed table is inside its instance. -/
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
    have words := starts_pop st.c last
    have := P.inputs
    unfold Verity.Flock.Argument.Wiring.stride
    omega
  · obtain ⟨r', at_, len, out⟩ := P.output
    obtain rfl : q = st.c.ports.size - 1 := by omega
    obtain rfl := Option.some.inj ((List.getElem?_eq_getElem (by rw [P.rows.1]; exact hq)).symm.trans at_)
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hg
    obtain ⟨u, i, ⟨hu, -, -, -, -, col⟩, get⟩ := out (j / 16) (by omega)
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

/-- A row whose positions are inside the instance is a port of every instance of the population. -/
theorem port_accepts {t : Table} {h p : ℕ} (lt : h < t.population) (hp : p < t.rows.length)
    (small : ∀ r ∈ t.rows, ∀ g ∈ r.gates, g < t.wiring.stride) : ∃ port, t.port h p = .ok port := by
  unfold Verity.Flock.Argument.Table.port
  rw [List.getElem?_eq_getElem hp]
  dsimp only
  obtain ⟨gates, placed⟩ := FlockDeploy.mapM_ok (l := t.rows[p].gates)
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

/-- `Table.ports` accepts a table of one instance of its population, with a 128-byte commitment per row and every row
position inside the instance. -/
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
    FlockDeploy.mapM_ok fun x hx => by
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

/-- A statement set up at the one-unit subset sample has a table and ports, where the executable read a table of another
statement of its circuit and its public file has no shared rows. -/
theorem table_of_circuit {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {partition : Option Lean.Json} {program : Option ByteArray} {st st' : Stmt}
    {t : Table} {n h : ℕ} (hc : st'.c = st.c) (htab : table st = .ok t) (P : Parsed t st)
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st') (plain : st'.pub.tables = none) :
    ∃ (tb : Table) (l : Verity.Security.Ports tb.circuit.Gate 1024), table st' = .ok tb ∧ tb.ports = .ok l := by
  obtain ⟨D, nl, S, units, one, lt, -, body, slices⟩ := subset_public hs plain
  have reads := read_transfer hc (read_of_table htab) S
  have digests := S.digests
  rw [one, Nat.one_mul] at digests
  have size : ∀ x ∈ st'.pub.digests, x.size = 128 := fun x hx => by
    rw [slices] at hx
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hx
    simp only [Array.getElem_extract, Array.getElem_map, Array.getElem_range, ByteArray.size_extract, body]
    simp at hi
    omega
  rw [units] at reads
  have rows : t.rows.length = st'.c.ports.size := by rw [hc]; exact P.rows.1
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
