import Proofs.Flock.Argument.Statement.Parse
import Proofs.Flock.Recursive.InnerRows

/-!
# A row of the accepted statement opens its public commitment

`rowsOpen`: the rows of an accepted table open where its ports read their rows (`PortsRead`), and `portsRead` says that
the ports `Table.ports` returns do, given the output port's trace (`OutputRead`, proved in `Statement/Output.lean`).
-/

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge
open Verity Verity.Flock.Argument

/-- The executable's bytes of a bit string are the deployed bytes: byte `j`'s bit `t` is bit `8 j + t`. -/
theorem bytesOfBits_data {n N : ℕ} (hn : n = 8 * N) (b : Bits n) :
    (bytesOfBits b).data.toList =
      List.ofFn fun j : Fin N => Binding.byteOf fun t => b ⟨8 * j.val + t.val, by omega⟩ := by
  subst hn
  refine List.ext_getElem (by simp [bytesOfBits]; omega) fun j h1 h2 => ?_
  have hj : j < N := by simpa using h2
  simp only [bytesOfBits, Array.toList_ofFn, List.getElem_ofFn]
  rw [← Layout.byteOf_testBit (UInt8.ofBitVec _)]
  congr 1
  funext t
  rw [UInt8.toNat, BitVec.toNat_cast, BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE]
  have ht := t.isLt
  simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, ht, dite_true, Option.getD_some,
    show j * 8 + t.val < 8 * N by omega]
  exact congrArg b (Fin.ext (by show j * 8 + t.val = 8 * j + t.val; omega))

/-- The bytes at `col` of a block's bits, as the executable's bytes of the bit string that reads them. -/
theorem bytesOf_bits (f : ℕ → Bool) {n N : ℕ} (hn : n = 8 * N) (col : ℕ → ℕ → ℕ) (b : Bits n)
    (hb : ∀ j : Fin n, b j = f (col (j.val / 8) (j.val % 8))) :
    Hm.bytesOf f N col = (bytesOfBits b).data.toList := by
  rw [bytesOfBits_data hn]
  unfold Hm.bytesOf
  congr 1
  funext j
  congr 1
  funext t
  have ht := t.isLt
  rw [hb]
  congr 2 <;> dsimp only <;> omega

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table}
  (a : TableAccepted tags cf pf coins tables draw partition program st t)

namespace TableAccepted


include a in
/-- Word rows are rows the hidden statement's row lemmas cover. -/
theorem rowsFitS : Hidden.Any.RowsFitS st.c := by
  have P := parse_facts a.parse.1
  refine ⟨a.outRowsS, fun p hp => Or.inl ?_⟩
  have hw := P.portWords p hp (a.v1 p hp).1
  exact ⟨P.v1Segs p hp (a.v1 p hp).1, (a.v1 p hp).2, by omega, by omega⟩

/-- In a satisfying witness of the accepted statement, the executable's commitment of the bits at row `q`'s message
columns of instance `k`, under the bits at its salt columns, is the public digest of row `q` of instance `k`. -/
theorem row_commitment {z : Witness st.m} (hz : a.model.Satisfies z) {k q : ℕ} (hk : k < st.pub.n)
    (hq : q < st.c.ports.size) (ho : k / st.c.g < 2 ^ a.model.nbl) (slot : ℕ) {n : ℕ}
    (hn : n = 16 * st.c.ports[q]!.words) (value : Bits n) (salt : Bits 1536)
    (hval : ∀ j, value j = Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
      (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8)))
    (hsalt : ∀ j, salt j = Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
      (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) :
    rowCommitment slot value salt = rowBits 1024 (st.pub.digest k q st.c.ports.size) := by
  subst hn
  have hrf := a.rowsFitS
  have P := parse_facts a.parse.1
  have hp := Array.getElem_mem_toList hq
  rw [← getElem!_pos st.c.ports q hq] at hp
  have uc := InnerRows.unit_commit a.untyped a.setup hrf a.layout hz hk hq
    (f := Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩) (fun _ _ _ => rfl)
  rw [bytesOf_bits _ (by omega) _ value hval, bytesOf_bits _ (N := 192) rfl _ salt hsalt,
    InnerRows.commitString_data] at uc
  refine congrArg (rowBits 1024) ?_
  rw [← InnerRows.eq_of_data uc]
  show Hm96.Default512.commitString
    (Sha512.hash (HmRow.rowPrefix (16 * st.c.ports[q]!.words / 16) ++ bytesOfBits value)) (bytesOfBits salt) = _
  refine congrArg (fun m => Hm96.Default512.commitString (Sha512.hash m) (bytesOfBits salt)) ?_
  refine InnerRows.eq_of_data ?_
  have hpad : Hidden.Any.PadRow st.c.ports[q]! := (hrf.2 _ hp).elim id fun hseg => by
    have := P.v1Segs _ hp (a.v1 _ hp).1
    rw [hseg.1] at this
    cases this
  unfold Hidden.Any.rowMsg Hidden.rowPre
  rw [Nat.mul_div_cancel_left _ (by decide), Refine.data_append, hpad.1, (a.v1 _ hp).1]
  rfl

/-- Every port is one row of one instance, with that row's public digest as its commitment; in every satisfying witness
its gates and salt addresses carry the bits at the row's message and salt columns. -/
def PortsRead (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ a.model.m)) : Prop :=
  ∀ i : Fin l.length, ∃ k q, k < st.pub.n ∧ q < st.c.ports.size ∧
    ∃ ho : k / st.c.g < 2 ^ a.model.nbl,
      (l.get i).2 = rowBits 1024 (st.pub.digest k q st.c.ports.size) ∧
        (l.get i).1.gates.length = 16 * st.c.ports[q]!.words ∧
        ∀ z : Witness a.model.m, a.model.Satisfies z →
          (∀ j, (l.get i).1.read (a.place.trace z) j = Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
            (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) ∧
          ∀ j, FlockSoundness.bit (z (salt i j)) = Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
            (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))

/-- The rows open where the ports read their rows. -/
theorem rowsOpen {l : Security.Ports t.circuit.Gate 1024} {salt : Fin l.length → Fin 1536 → Fin (2 ^ a.model.m)}
    (hread : a.PortsRead l salt) : RowsOpen a.place l salt := by
  intro z hz i
  obtain ⟨k, q, hk, hq, ho, hdig, hlen, hbits⟩ := hread i
  obtain ⟨hval, hsalt⟩ := hbits z hz
  rw [hdig]
  exact a.row_commitment hz hk hq ho _ hlen _ _ hval hsalt

/-- The trace at bit `j` of row `q` (not the last) of the table's `k`-th instance is the block's bit at the row's
message column. -/
theorem input_read (z : Witness a.model.m) {k : ℕ} (hk : k < t.ids.length) (ho : k / st.c.g < 2 ^ a.model.nbl) {q : ℕ}
    (hq : q + 1 < st.c.ports.size) {j : ℕ} (hj : j < 16 * st.c.ports[q]!.words) (gt : t.circuit.Gate)
    (hgt : gt.val = t.wiring.place t.ids[k] (1 + 16 * (Typed.starts st.c)[q]! + j)) :
    a.place.trace z gt =
      Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩ (Typed.msgCol st.c (k % st.c.g) q (j / 8) (j % 8)) := by
  have hq' : q < st.c.ports.size := by omega
  have hwords := starts_pop st.c hq
  have hpos : 1 + 16 * (Typed.starts st.c)[q]! + j ≤ t.wiring.inputs := by rw [a.parsed.inputs]; omega
  rw [show a.place.trace z gt = _ from
    placed_trace a.tmpl_none a.parsed.reads a.inputsCopy a.parsed.nodup z hk (by unfold Wiring.stride; omega) gt hgt]
  unfold column
  rw [ite_eq_right (by omega), ite_eq_left hpos]
  have hlt : Typed.msgCol st.c (k % st.c.g) q (j / 8) (j % 8) < 2 ^ a.model.kLog :=
    Layout.msgCol_lt_of_parse a.parse.1 (Nat.mod_lt k a.g_pos) hq' (j / 8) (j % 8) (Nat.mod_lt _ (by decide))
  have hcol : inputColumn st.c (k % st.c.g) (1 + 16 * (Typed.starts st.c)[q]! + j) =
      Typed.msgCol st.c (k % st.c.g) q (j / 8) (j % 8) := by
    unfold inputColumn
    have e1 : (1 + 16 * (Typed.starts st.c)[q]! + j - 1) / 16 = (Typed.starts st.c)[q]! + j / 16 := by omega
    have e2 : (1 + 16 * (Typed.starts st.c)[q]! + j - 1) % 16 = j % 16 := by omega
    rw [e1, e2, wordPort_eq st.c hq' (Nat.le_add_right _ _) (by omega)]
    congr 1 <;> omega
  unfold Hm.chunkBit
  rw [dite_eq_left hlt]
  congr 2
  · exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt ho)
  · exact Fin.ext (by rw [Fin.val_ofNat, hcol]; exact Nat.mod_eq_of_lt hlt)

end TableAccepted

/-- A port of the statement is a row of an instance, with the commitment at its place. -/
theorem ports_mem {l : Security.Ports t.circuit.Gate 1024} (h : t.ports = .ok l) :
    ∀ e ∈ l, ∃ k p port, ∃ hk : k < t.ids.length, p < t.rows.length ∧ t.port t.ids[k] p = .ok port ∧
      e = (port, rowBits 1024 (t.commitments.getD (k * t.rows.length + p) .empty)) := by
  unfold Table.ports at h
  dsimp only at h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨l1, h1, h⟩ := except_bind_ok h
  obtain ⟨l2, h2, h⟩ := except_bind_ok h
  obtain rfl := Except.ok.inj h
  intro e he
  have key : ∀ (b : Bool) (ys : Security.Ports t.circuit.Gate 1024),
      List.mapM (fun x : ℕ × ℕ × ℕ => do
        let port ← t.port x.2.1 x.2.2
        pure (port, rowBits 1024 (t.commitments.getD (x.1 * t.rows.length + x.2.2) ByteArray.empty)))
      (List.flatMap (fun x : ℕ × ℕ =>
          List.filterMap (fun p => if ((p + 1 == t.rows.length) == b) = true then some (x.2, x.1, p) else none)
            (List.range t.rows.length)) t.ids.zipIdx) = Except.ok ys → e ∈ ys →
      ∃ k p port, ∃ hk : k < t.ids.length, p < t.rows.length ∧ t.port t.ids[k] p = .ok port ∧
        e = (port, rowBits 1024 (t.commitments.getD (k * t.rows.length + p) .empty)) := by
    intro b ys hy hey
    obtain ⟨x, hx, hf⟩ := mapM_mem hy e hey
    obtain ⟨port, hport, hf⟩ := except_bind_ok hf
    obtain rfl := Except.ok.inj hf
    obtain ⟨⟨id, k⟩, hik, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨p, hp, hx⟩ := List.mem_filterMap.1 hx
    split at hx
    · obtain rfl := Option.some.inj hx
      obtain ⟨hk, hid⟩ := List.getElem?_eq_some_iff.1 (List.mem_zipIdx_iff_getElem?.1 hik)
      dsimp only at hid hport ⊢
      exact ⟨k, p, port, hk, List.mem_range.1 hp, by rw [hid]; exact hport, rfl⟩
    · cases hx
  rcases List.mem_append.1 he with he | he
  · exact key _ _ h1 he
  · exact key _ _ h2 he

/-- A port's gates are its row's positions, placed in its instance. -/
theorem port_gates {h p : ℕ} {port : Security.Port t.circuit.Gate} (hport : t.port h p = .ok port) :
    ∃ r, t.rows[p]? = some r ∧ port.gates.map Fin.val = r.gates.map (t.wiring.place h) := by
  unfold Table.port at hport
  rcases hr : t.rows[p]? with _ | r <;> rw [hr] at hport <;> dsimp only at hport
  · cases hport
  obtain ⟨gates, hgates, hport⟩ := except_bind_ok hport
  obtain rfl := Except.ok.inj hport
  refine ⟨r, rfl, mapM_map (fun x y hxy => ?_) hgates⟩
  split at hxy
  · obtain rfl := Except.ok.inj hxy
    rfl
  · cases hxy

namespace TableAccepted

/-- In every satisfying witness, the trace at position `j` of the last row of the table's `k`-th instance is the block's
bit at that row's message column. -/
def OutputRead : Prop :=
  ∀ z : Witness a.model.m, a.model.Satisfies z →
    ∀ k (hk : k < t.ids.length) (ho : k / st.c.g < 2 ^ a.model.nbl) r,
      t.rows[st.c.ports.size - 1]? = some r → ∀ j (hj : j < r.gates.length) (gt : t.circuit.Gate),
        gt.val = t.wiring.place t.ids[k] r.gates[j] →
          a.place.trace z gt = Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
            (Typed.msgCol st.c (k % st.c.g) (st.c.ports.size - 1) (j / 8) (j % 8))

/-- For the table `table` returns on an accepted statement and the ports `Table.ports` returns of it, salt addresses
exist under which every port reads one row of one instance, given the output port's trace. -/
theorem portsRead {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l) (hout : a.OutputRead) :
    ∃ salt, a.PortsRead l salt := by
  have hg := a.g_pos
  have hp := a.parsed
  have U := HiddenExec.flat_unitFacts a.untyped a.setup
  have R := Hm.RowRanges.ofL a.layout U.parse U.check
  have H : ∀ e ∈ l, ∃ k q, k < st.pub.n ∧ q < st.c.ports.size ∧
      ∃ ho : k / st.c.g < 2 ^ a.model.nbl,
        e.2 = rowBits 1024 (st.pub.digest k q st.c.ports.size) ∧
          e.1.gates.length = 16 * st.c.ports[q]!.words ∧
          ∀ z : Witness a.model.m, a.model.Satisfies z →
            ∀ j, e.1.read (a.place.trace z) j =
              Hm.chunkBit a.model z ⟨k / st.c.g, ho⟩
                (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8)) := by
    intro e he
    obtain ⟨k, q, port, hk, hq, hport, rfl⟩ := ports_mem hl e he
    obtain ⟨r, hr, hgates⟩ := port_gates hport
    have hlen : port.gates.length = r.gates.length := by
      simpa using congrArg List.length hgates
    have hgt : ∀ j : Fin port.gates.length,
        (port.gates.get j).val = t.wiring.place t.ids[k] (r.gates[j.val]'(lt_of_lt_of_eq j.isLt hlen)) := fun j => by
      have := congrArg (fun l => l[j.val]?) hgates
      simp only [List.getElem?_map, List.getElem?_eq_getElem j.isLt,
        List.getElem?_eq_getElem (lt_of_lt_of_eq j.isLt hlen), Option.map_some] at this
      exact Option.some.inj this
    have ho : k / st.c.g < 2 ^ a.model.nbl :=
      Nat.div_lt_of_lt_mul (lt_of_lt_of_le hk hp.reads.count)
    rw [hp.rows.1] at hq
    refine ⟨k, q, (HiddenExec.setupHidden_n a.setup).1 ▸ hp.sampled ▸ hk, hq, ho, ?_, ?_, fun z hz j => ?_⟩
    · show rowBits 1024 _ = _
      unfold Public.digest
      rw [hp.commitments.2.1, hp.commitments.1, hp.rows.1]
      simp
    · by_cases hlast : q + 1 < st.c.ports.size
      · obtain ⟨r', hr', hg'⟩ := hp.rows.2 q hlast
        obtain rfl := Option.some.inj (hr.symm.trans hr')
        rw [hlen, hg', List.length_map, List.length_range]
      · obtain ⟨r', hr', hg', -⟩ := hp.output
        have hq1 : q = st.c.ports.size - 1 := by omega
        subst hq1
        obtain rfl := Option.some.inj (hr.symm.trans hr')
        rw [hlen, hg']
    · by_cases hlast : q + 1 < st.c.ports.size
      · obtain ⟨r', hr', hg'⟩ := hp.rows.2 q hlast
        obtain rfl := Option.some.inj (hr.symm.trans hr')
        have hj : j.val < 16 * st.c.ports[q]!.words := by
          have := lt_of_lt_of_eq j.isLt hlen
          rw [hg', List.length_map, List.length_range] at this
          exact this
        refine a.input_read z hk ho hlast hj _ ((hgt j).trans ?_)
        congr 1
        simp [hg']
      · have hq1 : q = st.c.ports.size - 1 := by omega
        subst hq1
        exact hout z hz k hk ho r hr j.val (lt_of_lt_of_eq j.isLt hlen) _ (hgt j)
  choose k q hk hq ho hdig hlen hread using H
  refine ⟨fun i j => a.model.addr
      ⟨k _ (List.get_mem l i) / st.c.g, ho _ (List.get_mem l i)⟩
      ⟨Hm.saltCol st.c (k _ (List.get_mem l i) % st.c.g) (q _ (List.get_mem l i)) (j.val / 8) (j.val % 8),
        Hm.saltCol_lt R (Nat.mod_lt _ hg) (hq _ _) (by omega) (Nat.mod_lt _ (by decide))⟩, fun i => ?_⟩
  refine ⟨k _ (List.get_mem l i), q _ (List.get_mem l i), hk _ _, hq _ _, ho _ _, hdig _ _, hlen _ _,
    fun z hz => ⟨hread _ _ z hz, fun j => ?_⟩⟩
  have hlt : Hm.saltCol st.c (k _ (List.get_mem l i) % st.c.g) (q _ (List.get_mem l i)) (j.val / 8) (j.val % 8) <
      2 ^ a.model.kLog :=
    Hm.saltCol_lt R (Nat.mod_lt _ hg) (hq _ _) (by omega) (Nat.mod_lt _ (by decide))
  unfold Hm.chunkBit
  split
  · rfl
  · contradiction

end TableAccepted

end FlockArgument
