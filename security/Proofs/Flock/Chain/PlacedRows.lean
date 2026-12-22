import Proofs.Flock.Chain.PlacedTable
import Proofs.Flock.Recursive.InnerRows

/-!
# A row of the accepted statement opens its public commitment

The hashing half of `RowsOpen` (`Executable.lean`), for the statement `st` that `Stmt.setupHidden` accepts.
`row_commitment`: in a satisfying witness, the executable's row commitment (`rowCommitment`) of the bits at
row `q`'s message columns of instance `k`, under the bits at the row's salt columns, is the instance's public
digest of that row. It is the deployed `unit_commit`, read in the executable's bytes (`bytesOfBits_data`,
`commitString_data`).

What `RowsOpen` needs beyond this is which bits a port of the executable's table reads: `PortsRead`, that
each port is one row of one instance, its gates carrying the bits at the row's message columns. `rowsOpen` is
`RowsOpen` from it, and `portsRead` is `PortsRead` for the ports `Table.ports` returns (`ports_mem`,
`port_gates`): an input port by `input_read`, the output port by the hypothesis `OutputRead`.
`knowledge_sound_ports` is the knowledge theorem from the three accepts and `OutputRead`.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge
open Verity Verity.Flock.Argument

/-- **The executable's bytes of a bit string are the deployed bytes**: byte `j`'s bit `t` is bit `8 j + t`. -/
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
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **Word rows are rows the hidden statement's row lemmas cover.** -/
theorem rowsFitS (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks) :
    Hidden.Any.RowsFitS st.c := by
  have P := parse_facts (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  refine ⟨outRowsS ht hi h hv1, fun p hp => Or.inl ?_⟩
  have hw := P.portWords p hp (hv1 p hp).1
  exact ⟨P.v1Segs p hp (hv1 p hp).1, (hv1 p hp).2.1, by omega, by omega⟩

/-- **A row opens its public commitment.** In a satisfying witness of the accepted statement, the
executable's commitment of the bits at row `q`'s message columns of instance `k`, under the bits at its salt
columns, is the public digest of row `q` of instance `k`. -/
theorem row_commitment (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (L : FlockSoundness.Layout st) {z : Witness st.m} (hz : (L.model (Refine.regionsOf st)).Satisfies z)
    {k q : ℕ} (hk : k < st.pub.n) (hq : q < st.c.ports.size)
    (ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl) (slot : ℕ) {n : ℕ}
    (hn : n = 16 * st.c.ports[q]!.words) (value : Bits n) (salt : Bits 1536)
    (hval : ∀ j, value j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
      (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8)))
    (hsalt : ∀ j, salt j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
      (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) :
    rowCommitment slot value salt = bitsOf 1024 (st.pub.digest k q st.c.ports.size) := by
  subst hn
  have hrf := rowsFitS ht hi h hv1
  have P := parse_facts (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hp := Array.getElem_mem_toList hq
  rw [← getElem!_pos st.c.ports q hq] at hp
  have uc := InnerRows.unit_commit ht h hrf L hz hk hq
    (f := Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩) (fun _ _ _ => rfl)
  rw [bytesOf_bits _ (by omega) _ value hval, bytesOf_bits _ (N := 192) rfl _ salt hsalt,
    InnerRows.commitString_data] at uc
  refine congrArg (bitsOf 1024) ?_
  rw [← InnerRows.eq_of_data uc]
  show Hm96.Default512.commitString
    (Sha512.hash (HmRow.rowPrefix (16 * st.c.ports[q]!.words / 16) ++ bytesOfBits value)) (bytesOfBits salt) = _
  refine congrArg (fun m => Hm96.Default512.commitString (Sha512.hash m) (bytesOfBits salt)) ?_
  refine InnerRows.eq_of_data ?_
  have hpad : Hidden.Any.PadRow st.c.ports[q]! := (hrf.2 _ hp).elim id fun hseg => by
    have := P.v1Segs _ hp (hv1 _ hp).1
    rw [hseg.1] at this
    cases this
  unfold Hidden.Any.rowMsg Hidden.rowPre
  rw [Nat.mul_div_cancel_left _ (by decide), Refine.data_append, hpad.1, (hv1 _ hp).1]
  rfl

/-- **What the ports of a statement read**, for a table placed in the accepted statement: every port is one
row `q` of one instance `k` of the public file, with that row's public digest as its commitment; in every
satisfying witness its gates carry the bits at the row's message columns, and its salt addresses the bits at
the row's salt columns. -/
def PortsRead (L : FlockSoundness.Layout st) {t : Table} (p : Placed t (L.model (Refine.regionsOf st)))
    (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ (L.model (Refine.regionsOf st)).m)) : Prop :=
  ∀ i : Fin l.length, ∃ k q, k < st.pub.n ∧ q < st.c.ports.size ∧
    ∃ ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl,
      (l.get i).2 = bitsOf 1024 (st.pub.digest k q st.c.ports.size) ∧
        (l.get i).1.gates.length = 16 * st.c.ports[q]!.words ∧
        ∀ z : Witness (L.model (Refine.regionsOf st)).m, (L.model (Refine.regionsOf st)).Satisfies z →
          (∀ j, (l.get i).1.read (p.trace z) j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
            (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) ∧
          ∀ j, FlockSoundness.bit (z (salt i j)) = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
            (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))

/-- **The rows open where the ports read their rows**: `RowsOpen` from `PortsRead`, by `row_commitment`. -/
theorem rowsOpen (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (L : FlockSoundness.Layout st) {t : Table} (p : Placed t (L.model (Refine.regionsOf st)))
    (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ (L.model (Refine.regionsOf st)).m))
    (hread : PortsRead L p l salt) : RowsOpen p l salt := by
  intro z hz i
  obtain ⟨k, q, hk, hq, ho, hdig, hlen, hbits⟩ := hread i
  obtain ⟨hval, hsalt⟩ := hbits z hz
  rw [hdig]
  exact row_commitment ht hi h hv1 L hz hk hq ho _ hlen _ _ hval hsalt

/-- **An input port's gates carry its row's message bits.** For the table placed in the accepted statement,
the trace at bit `j` of row `q` (not the last) of the table's `k`-th instance is the block's bit at the row's
message column. -/
theorem input_read (hparse : HmRow.parse tags cf tables = .ok st.c) (ht : st.c.tmpl = none)
    {L : FlockSoundness.Layout st} {regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))} {t : Table}
    (hp : Parsed t st)
    (hin : InputsCopy L regs (leafSource st.c) fun g p => Fin.ofNat _ (inputColumn st.c g p))
    (z : Witness (L.model regs).m) {k : ℕ} (hk : k < t.ids.length) (hg : 0 < st.c.g)
    (ho : k / st.c.g < 2 ^ (L.model regs).nbl) {q : ℕ} (hq : q + 1 < st.c.ports.size) {j : ℕ}
    (hj : j < 16 * st.c.ports[q]!.words) (gt : t.circuit.Gate)
    (hgt : gt.val = t.wiring.place t.ids[k] (1 + 16 * (Typed.starts st.c)[q]! + j)) :
    (placed ht hp.reads hin).trace z gt =
      Hm.chunkBit (L.model regs) z ⟨k / st.c.g, ho⟩ (Typed.msgCol st.c (k % st.c.g) q (j / 8) (j % 8)) := by
  have hq' : q < st.c.ports.size := by omega
  -- the row's words are among the input positions
  have hwords : (Typed.starts st.c)[q]! + st.c.ports[q]!.words ≤
      Array.foldl (fun a p => a + p.words) 0 st.c.ports.pop := by
    rw [pop_words, Layout.starts_get st.c hq', getElem!_pos st.c.ports q hq']
    have htake : ((st.c.ports.toList.take (q + 1)).map (·.words)).sum =
        ((st.c.ports.toList.take q).map (·.words)).sum + st.c.ports[q].words := by
      rw [List.take_add_one, List.map_append, List.sum_append, List.getElem?_eq_getElem (by simpa using hq')]
      simp
    rw [← htake]
    have hsub : List.Sublist (st.c.ports.toList.take (q + 1)) (st.c.ports.toList.take (st.c.ports.size - 1)) := by
      rw [show st.c.ports.toList.take (q + 1) = (st.c.ports.toList.take (st.c.ports.size - 1)).take (q + 1) by
        rw [List.take_take, Nat.min_eq_left (by omega)]]
      exact List.take_sublist _ _
    exact List.Sublist.sum_le_sum (hsub.map _) fun _ _ => Nat.zero_le _
  have hpos : 1 + 16 * (Typed.starts st.c)[q]! + j ≤ t.wiring.inputs := by rw [hp.inputs]; omega
  rw [placed_trace ht hp.reads hin hp.nodup z hk (by unfold Wiring.stride; omega) gt hgt]
  unfold column
  rw [ite_eq_right (by omega), ite_eq_left hpos]
  have hlt : Typed.msgCol st.c (k % st.c.g) q (j / 8) (j % 8) < 2 ^ (L.model regs).kLog :=
    Layout.msgCol_lt_of_parse hparse (Nat.mod_lt k hg) hq' (j / 8) (j % 8) (Nat.mod_lt _ (by decide))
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

/-! ## The statement's ports -/

/-- Every result of a traversal that finished is its function's at an element of the list. -/
theorem mapM_mem {α β ε : Type} {f : α → Except ε β} :
    ∀ {l : List α} {l' : List β}, l.mapM f = .ok l' → ∀ y ∈ l', ∃ x ∈ l, f x = .ok y
  | [], l', h, y, hy => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h; cases hy
  | a :: l, l', h, y, hy => by
      rw [List.mapM_cons] at h
      obtain ⟨b, hb, h⟩ := except_bind_ok h
      obtain ⟨bs, hbs, h⟩ := except_bind_ok h
      obtain rfl := Except.ok.inj h
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨a, List.mem_cons_self, hb⟩
      · obtain ⟨x, hx, hf⟩ := mapM_mem hbs y hy
        exact ⟨x, List.mem_cons_of_mem _ hx, hf⟩

/-- A traversal that finished, read through a view `g` its function fixes, is a map. -/
theorem mapM_map {α β γ ε : Type} {f : α → Except ε β} {g : β → γ} {f' : α → γ}
    (hf : ∀ x y, f x = .ok y → g y = f' x) :
    ∀ {l : List α} {l' : List β}, l.mapM f = .ok l' → l'.map g = l.map f'
  | [], l', h => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h; rfl
  | a :: l, l', h => by
      rw [List.mapM_cons] at h
      obtain ⟨b, hb, h⟩ := except_bind_ok h
      obtain ⟨bs, hbs, h⟩ := except_bind_ok h
      obtain rfl := Except.ok.inj h
      rw [List.map_cons, List.map_cons, hf a b hb, mapM_map hf hbs]

/-- **A port of the statement is a row of an instance, with the commitment at its place.** -/
theorem ports_mem {t : Table} {l : Security.Ports t.circuit.Gate 1024} (h : t.ports = .ok l) :
    ∀ e ∈ l, ∃ k p port, ∃ hk : k < t.ids.length, p < t.rows.length ∧ t.port t.ids[k] p = .ok port ∧
      e = (port, bitsOf 1024 (t.commitments.getD (k * t.rows.length + p) .empty)) := by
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
        pure (port, bitsOf 1024 (t.commitments.getD (x.1 * t.rows.length + x.2.2) ByteArray.empty)))
      (List.flatMap (fun x : ℕ × ℕ =>
          List.filterMap (fun p => if ((p + 1 == t.rows.length) == b) = true then some (x.2, x.1, p) else none)
            (List.range t.rows.length)) t.ids.zipIdx) = Except.ok ys → e ∈ ys →
      ∃ k p port, ∃ hk : k < t.ids.length, p < t.rows.length ∧ t.port t.ids[k] p = .ok port ∧
        e = (port, bitsOf 1024 (t.commitments.getD (k * t.rows.length + p) .empty)) := by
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

/-- **A port's gates are its row's positions, placed in its instance.** -/
theorem port_gates {t : Table} {h p : ℕ} {port : Security.Port t.circuit.Gate} (hport : t.port h p = .ok port) :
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

/-- **The output port's gates carry the output row's message bits**: in every satisfying witness, the
trace at position `j` of the last row of the table's `k`-th instance is the block's bit at that row's
message column. This is the copies from the unit's output columns to the output row's words, which holds
where every output column the table names is below the unit's constant column; `table` does not refuse
the others, so it stays a hypothesis. -/
def OutputRead (L : FlockSoundness.Layout st) {t : Table} (p : Placed t (L.model (Refine.regionsOf st))) : Prop :=
  ∀ z : Witness (L.model (Refine.regionsOf st)).m, (L.model (Refine.regionsOf st)).Satisfies z →
    ∀ k (hk : k < t.ids.length) (ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl) r,
      t.rows[st.c.ports.size - 1]? = some r → ∀ j (hj : j < r.gates.length) (gt : t.circuit.Gate),
        gt.val = t.wiring.place t.ids[k] r.gates[j] →
          p.trace z gt = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
            (Typed.msgCol st.c (k % st.c.g) (st.c.ports.size - 1) (j / 8) (j % 8))

/-- **The ports of the executable's statement read their rows**: for the table `table` returns on an
accepted statement and the ports `Table.ports` returns of it, salt addresses exist under which every port
reads one row of one instance, given the output port's trace (`OutputRead`). -/
theorem portsRead (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (L : FlockSoundness.Layout st) {t : Table} (htab : table st = .ok t)
    {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l)
    (hout : OutputRead L (placed_of_table ht hi h hv1 L (Refine.regionsOf st) htab)) :
    ∃ salt, PortsRead L (placed_of_table ht hi h hv1 L (Refine.regionsOf st) htab) l salt := by
  obtain ⟨hg, hp⟩ := parsed_of_setupHidden ht h L htab
  have U := HiddenExec.flat_unitFacts ht h
  have R := Hm.RowRanges.ofL L U.parse U.check
  have hparse := (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have H : ∀ e ∈ l, ∃ k q, k < st.pub.n ∧ q < st.c.ports.size ∧
      ∃ ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl,
        e.2 = bitsOf 1024 (st.pub.digest k q st.c.ports.size) ∧
          e.1.gates.length = 16 * st.c.ports[q]!.words ∧
          ∀ z : Witness (L.model (Refine.regionsOf st)).m, (L.model (Refine.regionsOf st)).Satisfies z →
            ∀ j, e.1.read ((placed_of_table ht hi h hv1 L (Refine.regionsOf st) htab).trace z) j =
              Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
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
    have ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl :=
      Nat.div_lt_of_lt_mul (lt_of_lt_of_le hk hp.reads.count)
    rw [hp.rows.1] at hq
    refine ⟨k, q, (HiddenExec.setupHidden_n h).1 ▸ hp.sampled ▸ hk, hq, ho, ?_, ?_, fun z hz j => ?_⟩
    · show bitsOf 1024 _ = _
      unfold Public.digest
      rw [hp.commitments.2.1, hp.commitments.1, hp.rows.1]
      simp
    · by_cases hlast : q + 1 < st.c.ports.size
      · obtain ⟨r', hr', hg'⟩ := hp.rows.2 q hlast
        obtain rfl := Option.some.inj (hr.symm.trans hr')
        rw [hlen, hg', List.length_map, List.length_range]
      · obtain ⟨r', hr', hg'⟩ := hp.output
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
        refine input_read hparse (parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)) hp
          (inputsCopy ht hi h (outRowsS ht hi h hv1) hp.group
            (leavesInRows (fun p hp => (hv1 p hp).2.1) hp.leaves) hp.empty L _) z hk hg ho hlast hj _ ((hgt j).trans ?_)
        congr 1
        simp [hg']
      · have hq1 : q = st.c.ports.size - 1 := by omega
        subst hq1
        exact hout z hz k hk ho r hr j.val (lt_of_lt_of_eq j.isLt hlen) _ (hgt j)
  choose k q hk hq ho hdig hlen hread using H
  refine ⟨fun i j => (L.model (Refine.regionsOf st)).addr
      ⟨k _ (List.get_mem l i) / st.c.g, ho _ (List.get_mem l i)⟩
      ⟨Hm.saltCol st.c (k _ (List.get_mem l i) % st.c.g) (q _ (List.get_mem l i)) (j.val / 8) (j.val % 8),
        Hm.saltCol_lt R (Nat.mod_lt _ hg) (hq _ _) (by omega) (Nat.mod_lt _ (by decide))⟩, fun i => ?_⟩
  refine ⟨k _ (List.get_mem l i), q _ (List.get_mem l i), hk _ _, hq _ _, ho _ _, hdig _ _, hlen _ _,
    fun z hz => ⟨hread _ _ z hz, fun j => ?_⟩⟩
  have hlt : Hm.saltCol st.c (k _ (List.get_mem l i) % st.c.g) (q _ (List.get_mem l i)) (j.val / 8) (j.val % 8) <
      2 ^ (L.model (Refine.regionsOf st)).kLog :=
    Hm.saltCol_lt R (Nat.mod_lt _ hg) (hq _ _) (by omega) (Nat.mod_lt _ (by decide))
  unfold Hm.chunkBit
  split
  · rfl
  · contradiction

end FlockChain

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Model FlockSoundness.Accounting
open FlockSoundness.Discharge

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

/-- **The table's extractor is knowledge sound for the statement the executable states of it**, under any
leaf scheme. `Stmt.setupHidden` returned `st`, `table` returned `t` on it and `Table.ports` returned `l` on
`t`; the game's block R1CS `I.S` is `st`'s (`hS`). At the salt addresses of the rows' salt columns, over a
fresh run and `reruns ≥ 1` reruns of any prover `σ`, the verifier accepts while `answer`, read through the
placement's witness map, is no witness of `t.statement l` with probability at most `ε_know(σ, reruns)`. What
it takes of the circuit: word rows of `16 · words` bits (`hv1`) and the output port's trace (`OutputRead`). -/
theorem rerun_sound_ports {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {tags : Flock.Tags}
    {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Flock.Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (hS : I.S = (layout_of_setupHidden ht hi h hv1).model (Refine.regionsOf st)) {t : Table}
    (htab : table st = .ok t) {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l)
    (hout : OutputRead (layout_of_setupHidden ht hi h hv1)
      (placed_of_table ht hi h hv1 (layout_of_setupHidden ht hi h hv1) (Refine.regionsOf st) htab))
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m),
      RerunSound (I.game H E Lf) (fun out => out.accepted = true) (fun w => (t.statement l).Holds Op.eval w)
        (answer A H E Lf I.S I.sch (listAll A I.sch)
          ((hS.symm ▸ placed_of_table ht hi h hv1 (layout_of_setupHidden ht hi h hv1) (Refine.regionsOf st) htab :
            Placed t I.S).witness l salt)) reruns
        (fun σ => I.knowledgeError H E Lf σ reruns) := by
  obtain ⟨salt, hread⟩ := portsRead ht hi h hv1 _ htab hl hout
  have hopen := rowsOpen ht hi h hv1 _ _ l salt hread
  have key : ∀ (S' : Statement) (hS' : I.S = S') (p : Placed t S')
      (salt' : Fin l.length → Fin 1536 → Fin (2 ^ S'.m)), RowsOpen p l salt' →
      ∃ salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m), RowsOpen (hS'.symm ▸ p : Placed t I.S) l salt := by
    intro S' hS' p salt' ho
    subst hS'
    exact ⟨salt', ho⟩
  obtain ⟨salt', hopen'⟩ := key _ hS _ salt hopen
  exact ⟨salt', rerun_sound_parsed hA H E Lf I ht hi h hv1 _ hS htab l salt' hopen' reruns hK⟩

open Classical in
/-- **Knowledge soundness of one plain Flock table for the statement the executable states of it**: the
`Security.KnowledgeSound` form of `rerun_sound_ports`. -/
theorem knowledge_sound_ports {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {tags : Flock.Tags}
    {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Flock.Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (hS : I.S = (layout_of_setupHidden ht hi h hv1).model (Refine.regionsOf st)) {t : Table}
    (htab : table st = .ok t) {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l)
    (hout : OutputRead (layout_of_setupHidden ht hi h hv1)
      (placed_of_table ht hi h hv1 (layout_of_setupHidden ht hi h hv1) (Refine.regionsOf st) htab))
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.game H E Lf))
      (Seed := Fin reruns → Coins (I.game H E Lf))
      (fun _ w => (t.statement l).Holds Op.eval w) id (fun σ c _ => play (I.game H E Lf) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun σ _ ev => mean (fun r : Tape (I.game H E Lf) σ × (Fin reruns → Tape (I.game H E Lf) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ I.knowledgeError H E Lf σ reruns) := by
  obtain ⟨salt, hsound⟩ := rerun_sound_ports hA H E Lf I ht hi h hv1 hS htab hl hout reruns hK
  exact hsound.knowledgeSound _ fun _ _ _ => reruns_rerunAll _ _ _ _

end FlockChain
