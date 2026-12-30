module

public import Proofs.Constructions.Flock.Statement.Rows
public import Proofs.Flock.Soundness.Discharge.HiddenExec.SiteH

/-!
# The output port of the executable's statement reads its row

`TableAccepted.placed` places the accepted table in the refinement's statement, and `TableAccepted.opens` says that its
rows open there. `outputRead` is the output port's part: the trace at a position of the last row is the block's bit at
that row's message column.
-/

@[expose] public section

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.HiddenExec (AcceptedH out_copyH col_val_compH bit_siteAddrH)
open Verity Verity.Flock.Argument

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table}
  (a : TableAccepted tags cf pf coins tables draw partition program st t)

namespace TableAccepted

/-- The output port's gates carry the output row's message bits. -/
theorem outputRead : a.OutputRead := by
  intro z hz k hk ho r hr j hj gt hgt
  have hg := a.g_pos
  have hp := a.parsed
  have hcomp := hp.computed
  obtain ⟨r', hr', hlen, hwords⟩ := hp.output
  obtain rfl := Option.some.inj (hr.symm.trans hr')
  have hflat := a.tmpl_none
  have hrf := a.rowsFitS
  have hsize : 0 < st.c.ports.size := by
    rcases Nat.eq_zero_or_pos st.c.ports.size with h0 | h0
    · rw [h0] at hr; simp [hp.rows.1.symm ▸ h0] at hr
    · exact h0
  have hw : j / 16 < st.c.ports[st.c.ports.size - 1]!.words := by omega
  obtain ⟨u, jj, ⟨hu, hj1, hj2, h16, hleaf, hcp⟩, hgates⟩ := hwords (j / 16) hw
  have hgj := hgates (j % 16) (Nat.mod_lt _ (by decide))
  rw [show 16 * (j / 16) + j % 16 = j by omega, List.getElem?_eq_getElem hj] at hgj
  have hgj' := Option.some.inj hgj
  have hC := (Hidden.setupHidden_specCC a.setup).committed
  obtain ⟨hty, ⟨ls, hls⟩, -⟩ := Hidden.Committed.check a.untyped hC
  have hun : Hidden.unpin st = st :=
    InnerRows.unpin_self (Hidden.setupHidden_spec' a.setup).da (Hidden.setupHidden_spec' a.setup).db
      (Hidden.setupHidden_unpinned a.untyped a.setup hrf.1.1)
  have hT : (Hidden.unpin_layout a.untyped a.setup).model (Refine.regionsOf st) = a.model :=
    InnerRows.model_congr hun a.layout _ _ _ HEq.rfl
  let b : AcceptedH a.model :=
    ⟨tags, cf, pf, coins, tables, draw, partition, program, st, a.untyped, Hidden.setupHidden_specCC a.setup,
      Hidden.unpin_layout a.untyped a.setup, HiddenExec.unitRowsFlat_unpin a.untyped a.setup hrf.1.toP,
      Refine.regionsOf st, hT⟩
  have hout := hp.returns.1
  obtain ⟨hb16, -, hlo⟩ := Layout.check_out hty hout hls
  have hjb : jj < (st.c.unit.outGroups.getD 0 default).bits.size := by
    rw [← (hlo u hu).1, Hidden.getElem!_eq_getD']
    exact hj2
  have hne : st.c.unit.outGroups.size ≠ 0 := fun h0 => by
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (by omega)] at hjb
    exact Nat.not_lt_zero _ hjb
  obtain ⟨-, hfirst, -⟩ := firstGroup_port hne hjb
  have hcol : (portCols st.c.unit.outGroups)[jj]!.1 = (st.c.unit.outGroups.getD 0 default).col * WORD + 16 * jj := by
    have e : ∀ xs : Array (ℕ × ℕ), (xs.map (·.1)).getD jj 0 = (xs.getD jj default).1 := fun xs => by
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
      cases xs[jj]? <;> rfl
    rw [← hfirst, ← HiddenExec.portCols_16_get hb16 hjb]
    exact e _
  have hrows : t.wiring.rows = st.c.unit.constPos := hp.reads.rows
  have hunits : t.wiring.units = st.c.upv := hp.reads.units
  have hcr : (portCols st.c.unit.outGroups)[jj]!.1 + j % 16 < t.wiring.rows := by
    have := Nat.mod_lt j (show 0 < 16 by decide)
    omega
  have hpos : r.gates[j] < t.wiring.stride := by
    have hmul : (u + 1) * t.wiring.rows ≤ t.wiring.units * t.wiring.rows :=
      Nat.mul_le_mul_right _ (by omega)
    rw [hgj']
    unfold Wiring.stride
    rw [Nat.add_mul] at hmul
    omega
  refine (placed_trace hflat hp.reads a.inputsCopy hp.nodup z hk hpos gt hgt).trans ?_
  rw [hgj', Nat.add_assoc _ _ (j % 16), column_row _ _ u hcr]
  have hgm : k % st.c.g < st.c.g := Nat.mod_lt _ hg
  have hn : (unitRows st a.layout.unit_built).nIn = st.c.unit.inWords * WORD := a.layout.unitRows_nIn
  have hnc : (unitRows st a.layout.unit_built).nIn + (unitRows st a.layout.unit_built).nComp = st.c.unit.constPos := by
    have := a.layout.unitRows_nIn_nComp
    rwa [lunit_flat hflat] at this
  have hc0 : Layout.outCol st.c jj (j % 16) = (portCols st.c.unit.outGroups)[jj]!.1 + j % 16 := by
    unfold Layout.outCol
    rw [hcol]
    omega
  have h1 : (unitRows st a.layout.unit_built).nIn ≤ Layout.outCol st.c jj (j % 16) := by
    have := Nat.mul_le_mul_right WORD hcomp
    rw [hc0, hcol, hn]
    omega
  have h2 : Layout.outCol st.c jj (j % 16) <
      (unitRows st a.layout.unit_built).nIn + (unitRows st a.layout.unit_built).nComp := by
    rw [hc0, hnc]
    omega
  have hw0 : Layout.outCol st.c jj (j % 16) < (unitRows st a.layout.unit_built).w := by
    have : (unitRows st a.layout.unit_built).w =
        (unitRows st a.layout.unit_built).nIn + (unitRows st a.layout.unit_built).nComp + 1 := rfl
    omega
  let x : Fin b.rows.w := (unitRows st a.layout.unit_built).stackCol st.c.upv hu ⟨_, hw0⟩
  have hx : x.val = st.c.upv * (unitRows st a.layout.unit_built).nIn +
      (u * ((unitRows st a.layout.unit_built).nComp + 1) +
        (1 + (Layout.outCol st.c jj (j % 16) - (unitRows st a.layout.unit_built).nIn))) := by
    show ((unitRows st a.layout.unit_built).stackCol st.c.upv hu ⟨_, hw0⟩).val = _
    unfold Rows.stackCol
    rw [dite_eq_right (by simpa using h1), dite_eq_left (by simpa using h2)]
  have hjo : 0 < st.c.outPorts.size := by rw [hp.returns.2]; simp
  have hjr : 0 < st.c.outRowPorts.size := by rw [hrf.1.size]; exact hjo
  have hk' : j / 16 < (st.c.outPorts.getD 0 default).2 := by rw [hp.returns.2]; exact hw
  have hw' : Hidden.outAt st.c 0 + j / 16 = (st.c.leavesOut.getD u #[])[jj] := by
    rw [← getElem!_pos _ jj hj2, hleaf]
    simp [Hidden.outAt]
  have hcopy := out_copyH b (unrolled_flat hflat) hout hrf.toP hz ⟨k / st.c.g, ho⟩ hgm x hu hj2
    (Nat.mod_lt j (show 0 < 16 by decide)) h1 h2 hx hjo hjr hk' hw'
  have hval := col_val_compH b hgm x hu h1 h2 hx
  rw [upos_flat hflat, hc0] at hval
  have hnin : HmOut.nIn st.c + 0 = st.c.ports.size - 1 := by
    have := hrf.1.size
    rw [hp.returns.2] at this
    unfold HmOut.nIn
    rw [this]
    rfl
  have hlt : Typed.msgCol st.c (k % st.c.g) (st.c.ports.size - 1) (j / 8) (j % 8) < 2 ^ st.c.kLog :=
    Layout.msgCol_lt_of_parse a.parse.1 hgm (by omega) (j / 8) (j % 8) (Nat.mod_lt _ (by decide))
  have hb := bit_siteAddrH b z ⟨k / st.c.g, ho⟩ hlt
  rw [hnin, show (16 * (j / 16) + j % 16) = j by omega] at hcopy
  rw [← hb, ← hcopy]
  congr 2
  · exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt ho)
  · refine Fin.ext ?_
    rw [hval, Fin.val_ofNat]
    exact Nat.mod_eq_of_lt (hval ▸ (b.col hgm x).isLt)

include a in
/-- The accepted statement's block R1CS is the refinement's, at the statement's own regions. -/
theorem model_stmtOf : a.model = Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st) :=
  Hidden.SpecC.model_eq a.untyped (Hidden.setupHidden_specCC a.setup) _ (HiddenExec.setupHidden_wf a.setup).1 _

/-- The accepted table, placed in the refinement's statement of the statement it was set up from. -/
noncomputable def placed :
    Placed t (Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st)) :=
  a.model_stmtOf ▸ a.place

end TableAccepted

/-- Rows that open still open at an equal statement. -/
theorem RowsOpen.cast {t : Table} {S S' : Model.Statement} (e : S = S') {p : Placed t S}
    {l : Security.Ports t.circuit.Gate 1024} {salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)}
    (hopen : RowsOpen p l salt) :
    ∃ salt' : Fin l.length → Fin 1536 → Fin (2 ^ S'.m), RowsOpen (e ▸ p : Placed t S') l salt' := by
  subst e
  exact ⟨salt, hopen⟩

/-- The rows of the accepted table open, for the ports `Table.ports` returns. -/
theorem TableAccepted.opens {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l) :
    ∃ salt, RowsOpen a.placed l salt := by
  obtain ⟨salt, opens⟩ := a.rowsOpen hl a.outputRead
  exact opens.cast a.model_stmtOf

end FlockArgument
