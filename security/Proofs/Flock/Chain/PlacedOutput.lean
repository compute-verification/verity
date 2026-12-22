import Proofs.Flock.Chain.PlacedRows
import Proofs.Flock.Soundness.Discharge.HiddenExec.SiteH

/-!
# The output port of the executable's statement reads its row

`OutputRead` (`PlacedRows.lean`) for the table the executable parses of an accepted statement: the trace at
a position of the last row is the block's bit at that row's message column. A word of the row is a returned
word of some unit (`Parsed.output`), a row the unit computes below its constant, and the deployed
`out_copyH` copies that row to the output row's message bit.

It takes one condition of the circuit the executable does not refuse: the unit's output group starts at or
past its input rows (`OutputsComputed`), so a returned word is no input of the unit.

`rerun_sound_ports` is the knowledge theorem from the three accepts, `Stmt.setupHidden`'s, `table`'s and
`Table.ports`', and `knowledge_sound_ports` its `Security.KnowledgeSound` form.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.HiddenExec (AcceptedH out_copyH col_val_compH bit_siteAddrH)
open Verity Verity.Flock.Argument

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **The unit's returned words are rows it computes**: its output group starts at or past its input rows. -/
def OutputsComputed (c : Flock.Circuit) : Prop := c.unit.inWords ≤ (c.unit.outGroups.getD 0 default).col

/-- **The output port's gates carry the output row's message bits.** -/
theorem outputRead (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words)
    (L : FlockSoundness.Layout st) {t : Table} (htab : table st = .ok t) (hcomp : OutputsComputed st.c) :
    OutputRead L (placed_of_table ht hi h hv1 L (Refine.regionsOf st) htab) := by
  intro z hz k hk ho r hr j hj gt hgt
  obtain ⟨hg, hp⟩ := parsed_of_setupHidden ht h htab
  obtain ⟨r', hr', hlen, hwords⟩ := hp.output
  obtain rfl := Option.some.inj (hr.symm.trans hr')
  have hflat : st.c.tmpl = none := parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)
  have hparse := (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hrf := rowsFitS ht hi h hv1
  have hsize : 0 < st.c.ports.size := by
    rcases Nat.eq_zero_or_pos st.c.ports.size with h0 | h0
    · rw [h0] at hr; simp [hp.rows.1.symm ▸ h0] at hr
    · exact h0
  -- the word and the bit of the position, and the unit that returns the word
  have hw : j / 16 < st.c.ports[st.c.ports.size - 1]!.words := by omega
  obtain ⟨u, jj, hu, hj1, hj2, h16, hleaf, hcp, hgates⟩ := hwords (j / 16) hw
  have hgj := hgates (j % 16) (Nat.mod_lt _ (by decide))
  rw [show 16 * (j / 16) + j % 16 = j by omega, List.getElem?_eq_getElem hj] at hgj
  have hgj' := Option.some.inj hgj
  -- the accepted statement, as the deployed output copy reads it
  have s := Hidden.setupHidden_spec' h
  have hC := (Hidden.setupHidden_specCC h).committed
  obtain ⟨hty, ⟨ls, hls⟩, -⟩ := Hidden.Committed.check ht hC
  have hun : Hidden.unpin st = st :=
    InnerRows.unpin_self s.da s.db (Hidden.setupHidden_unpinned ht h hrf.1.1)
  have hT : (Hidden.unpin_layout ht h).model (Refine.regionsOf st) = L.model (Refine.regionsOf st) :=
    InnerRows.model_congr hun L _ _ _ HEq.rfl
  let a : AcceptedH (L.model (Refine.regionsOf st)) :=
    ⟨tags, cf, pf, coins, tables, draw, partition, program, st, ht, Hidden.setupHidden_specCC h,
      Hidden.unpin_layout ht h, HiddenExec.unitRowsFlat_unpin ht h hrf.1.toP, Refine.regionsOf st, hT⟩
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
  -- the position's trace is its unit row's bit
  have hin := inputsCopy ht hi h (outRowsS ht hi h hv1) hp.group
    (leavesInRows (fun p hp => (hv1 p hp).2) hp.leaves) hp.empty L (Refine.regionsOf st)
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
  refine (placed_trace hflat hp.reads hin hp.nodup z hk hpos gt hgt).trans ?_
  rw [hgj', Nat.add_assoc _ _ (j % 16), column_row _ _ u hcr]
  -- the deployed output copy at that row
  have hgm : k % st.c.g < st.c.g := Nat.mod_lt _ hg
  have hn : (unitRows st L.unit_built).nIn = st.c.unit.inWords * WORD := L.unitRows_nIn
  have hnc : (unitRows st L.unit_built).nIn + (unitRows st L.unit_built).nComp = st.c.unit.constPos := by
    have := L.unitRows_nIn_nComp
    rwa [lunit_flat hflat] at this
  have hc0 : Layout.outCol st.c jj (j % 16) = (portCols st.c.unit.outGroups)[jj]!.1 + j % 16 := by
    unfold Layout.outCol
    rw [hcol]
    omega
  have h1 : (unitRows st L.unit_built).nIn ≤ Layout.outCol st.c jj (j % 16) := by
    have := Nat.mul_le_mul_right WORD hcomp
    rw [hc0, hcol, hn]
    omega
  have h2 : Layout.outCol st.c jj (j % 16) <
      (unitRows st L.unit_built).nIn + (unitRows st L.unit_built).nComp := by
    rw [hc0, hnc]
    omega
  have hw0 : Layout.outCol st.c jj (j % 16) < (unitRows st L.unit_built).w := by
    have : (unitRows st L.unit_built).w = (unitRows st L.unit_built).nIn + (unitRows st L.unit_built).nComp + 1 := rfl
    omega
  let x : Fin a.rows.w := (unitRows st L.unit_built).stackCol st.c.upv hu ⟨_, hw0⟩
  have hx : x.val = st.c.upv * (unitRows st L.unit_built).nIn +
      (u * ((unitRows st L.unit_built).nComp + 1) +
        (1 + (Layout.outCol st.c jj (j % 16) - (unitRows st L.unit_built).nIn))) := by
    show ((unitRows st L.unit_built).stackCol st.c.upv hu ⟨_, hw0⟩).val = _
    unfold Rows.stackCol
    rw [dite_eq_right (by simpa using h1), dite_eq_left (by simpa using h2)]
  have hjo : 0 < st.c.outPorts.size := by rw [hp.returns.2]; simp
  have hjr : 0 < st.c.outRowPorts.size := by rw [hrf.1.size]; exact hjo
  have hk' : j / 16 < (st.c.outPorts.getD 0 default).2 := by rw [hp.returns.2]; exact hw
  have hw' : Hidden.outAt st.c 0 + j / 16 = (st.c.leavesOut.getD u #[])[jj] := by
    rw [← getElem!_pos _ jj hj2, hleaf]
    simp [Hidden.outAt]
  have hcopy := out_copyH a (unrolled_flat hflat) hout hrf.toP hz ⟨k / st.c.g, ho⟩ hgm x hu hj2
    (Nat.mod_lt j (show 0 < 16 by decide)) h1 h2 hx hjo hjr hk' hw'
  have hval := col_val_compH a hgm x hu h1 h2 hx
  rw [upos_flat hflat, hc0] at hval
  have hnin : HmOut.nIn st.c + 0 = st.c.ports.size - 1 := by
    have := hrf.1.size
    rw [hp.returns.2] at this
    unfold HmOut.nIn
    rw [this]
    rfl
  have hlt : Typed.msgCol st.c (k % st.c.g) (st.c.ports.size - 1) (j / 8) (j % 8) < 2 ^ st.c.kLog :=
    Layout.msgCol_lt_of_parse hparse hgm (by omega) (j / 8) (j % 8) (Nat.mod_lt _ (by decide))
  have hb := bit_siteAddrH a z ⟨k / st.c.g, ho⟩ hlt
  rw [hnin, show (16 * (j / 16) + j % 16) = j by omega] at hcopy
  rw [← hb, ← hcopy]
  congr 2
  · exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt ho)
  · refine Fin.ext ?_
    rw [hval, Fin.val_ofNat]
    exact Nat.mod_eq_of_lt (hval ▸ (a.col hgm x).isLt)

/-- **The accepted statement's block R1CS is the refinement's**: the layout's model is `stmtOf` of the
statement, at the statement's own regions. -/
theorem model_stmtOf (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words) (hwf : Refine.StmtWF st) :
    (layout_of_setupHidden ht hi h hv1).model (Refine.regionsOf st) = Refine.stmtOf st hwf (Refine.regionsOf st) :=
  Hidden.SpecC.model_eq ht (Hidden.setupHidden_specCC h) _ hwf _

/-- **The accepted table, placed in the refinement's statement** of the statement it was set up from. -/
noncomputable def TableAccepted.placed {t : Table}
    (a : TableAccepted tags cf pf coins tables draw partition program st t) :
    Placed t (Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st)) :=
  model_stmtOf a.untyped a.flat a.setup a.v1 _ ▸
    placed_of_table a.untyped a.flat a.setup a.v1 (layout_of_setupHidden a.untyped a.flat a.setup a.v1)
      (Refine.regionsOf st) a.table

/-- Rows that open, at an equal statement. -/
theorem RowsOpen.cast {t : Table} {S S' : Model.Statement} (e : S = S') {p : Placed t S}
    {l : Security.Ports t.circuit.Gate 1024} {salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)}
    (hopen : RowsOpen p l salt) :
    ∃ salt' : Fin l.length → Fin 1536 → Fin (2 ^ S'.m), RowsOpen (e ▸ p : Placed t S') l salt' := by
  subst e
  exact ⟨salt, hopen⟩

/-- **The rows of the accepted table open**, at salt addresses of the rows' salt columns, for the ports
`Table.ports` returns and a unit that computes the words it returns. -/
theorem TableAccepted.opens {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t)
    {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l) (hcomp : OutputsComputed st.c) :
    ∃ salt, RowsOpen a.placed l salt := by
  obtain ⟨salt, hread⟩ := portsRead a.untyped a.flat a.setup a.v1 _ a.table hl
    (outputRead a.untyped a.flat a.setup a.v1 _ a.table hcomp)
  exact (rowsOpen a.untyped a.flat a.setup a.v1 _ _ l salt hread).cast
    (model_stmtOf a.untyped a.flat a.setup a.v1 (HiddenExec.setupHidden_wf a.setup).1)

end FlockChain

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Model FlockSoundness.Accounting
open FlockSoundness.Discharge

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

/-- **The table's extractor is knowledge sound for the statement the executable states of it**, under any
leaf scheme. The executable accepted the table (`TableAccepted`) and `Table.ports` returned `l` on it; the
game's block R1CS `I.S` is `stmtOf` of the accepted statement (`hS`). At the salt addresses of the rows' salt
columns, over a fresh run and `reruns ≥ 1` reruns of any prover `σ`, the verifier accepts while `answer`,
read through the placement's witness map, is no witness of `t.statement l` with probability at most
`ε_know(σ, reruns)`. What it takes of the circuit: returned words the unit computes (`OutputsComputed`). -/
theorem rerun_sound_ports {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {tags : Flock.Tags}
    {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t)
    (hS : I.S = Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st))
    {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l) (hcomp : OutputsComputed st.c)
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m),
      RerunSound (I.game H E Lf) (fun out => out.accepted = true) (fun w => (t.statement l).Holds Op.eval w)
        (answer A H E Lf I.S I.sch (listAll A I.sch) ((hS.symm ▸ a.placed : Placed t I.S).witness l salt)) reruns
        (fun σ => I.knowledgeError H E Lf σ reruns) := by
  obtain ⟨salt₁, hopen₁⟩ := a.opens hl hcomp
  obtain ⟨salt₂, hopen₂⟩ := hopen₁.cast hS.symm
  exact ⟨salt₂, rerun_sound_table hA H E Lf I _ l salt₂ hopen₂ reruns hK⟩

open Classical in
/-- **Knowledge soundness of one plain Flock table for the statement the executable states of it**: the
`Security.KnowledgeSound` form of `rerun_sound_ports`. -/
theorem knowledge_sound_ports {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {tags : Flock.Tags}
    {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t)
    (hS : I.S = Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st))
    {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l) (hcomp : OutputsComputed st.c)
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.game H E Lf))
      (Seed := Fin reruns → Coins (I.game H E Lf))
      (fun _ w => (t.statement l).Holds Op.eval w) id (fun σ c _ => play (I.game H E Lf) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun σ _ ev => prRuns (I.game H E Lf) σ reruns ev ≤ I.knowledgeError H E Lf σ reruns) := by
  obtain ⟨salt, hsound⟩ := rerun_sound_ports hA H E Lf I a hS hl hcomp reruns hK
  exact hsound.knowledgeSound _ fun _ _ _ => Security.Extractor.reruns_rerunAll _ _ _ _

end FlockChain
