import Proofs.Flock.Chain.Placed
import Proofs.Flock.Soundness.Discharge.Hidden.Theorems
import Proofs.Flock.Soundness.Discharge.HiddenExec.CopiesP
import Proofs.Flock.Soundness.Discharge.HiddenExec.Setup
import Proofs.Flock.Soundness.Discharge.Layout.KeyProg

/-!
# The executable's table is placed in the statement `Stmt.setupHidden` accepts

`Placed.lean`'s hypotheses on a layout, for the statement `st` that `Stmt.setupHidden` returns at untyped,
flat tags and no public inputs, the form the executable sets its table up in.

* `leafSource c u r`: the input position unit `u`'s input row `r` copies, bit `t` of a leaf on row word `x`
  being position `1 + 16 x + t`; `inputColumn c g p`: the block column of input position `p` of template
  instance `g`, its row word's message bit in the rows' SHA-512 slots.
* `inputsCopy`: `InputsCopy` at these, from Δ's copies into the leaf ports (`copyAt_blockH`) and the
  forced-zero rows (`zeroPos_blockH`).
* `placed_of_setupHidden`: `Placed t (L.model regs)` for the accepted statement.

Three conditions on the circuit remain hypotheses, each one the executable's map does not yet refuse or
carry: the unit has one input group, so no input is cut from a wire (`inGroups.size = 1`); every leaf's word
lies inside its row (`LeavesInRows`); and a unit's input rows outside its ports carry zero (`PaddingZero`),
which holds when those rows of the unit net are empty.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Model FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open FlockSoundness.Discharge.HiddenExec (leafPort copyAt_blockH zeroPos_blockH)
open Verity.Flock.Argument (Table)

/-- The row port holding row word `x`: the last that starts at or before it. -/
def wordPort (c : Circuit) (x : ℕ) : ℕ :=
  ((List.range (Typed.starts c).size).reverse.find? fun q => (Typed.starts c)[q]! ≤ x).getD 0

/-- **The input position a unit's input row copies**: bit `t` of a leaf on row word `x` is position
`1 + 16 x + t`; a zero leaf's bits and the rows outside the ports have none. -/
def leafSource (c : Circuit) (u r : ℕ) : Option ℕ :=
  if r ∈ portBits c.unit.inGroups then
    if 0 ≤ (c.leavesIn.getD u #[])[portOf (portCols c.unit.inGroups) r]! then
      some (1 + 16 * ((c.leavesIn.getD u #[])[portOf (portCols c.unit.inGroups) r]!).toNat +
        (r - (portCols c.unit.inGroups)[portOf (portCols c.unit.inGroups) r]!.1))
    else none
  else none

/-- **The block column of an input position** of template instance `g`: its row word's message bit. -/
def inputColumn (c : Circuit) (g p : ℕ) : ℕ :=
  Typed.msgCol c g (wordPort c ((p - 1) / 16))
    (2 * ((p - 1) / 16 - (Typed.starts c)[wordPort c ((p - 1) / 16)]!) + (p - 1) % 16 / 8) ((p - 1) % 16 % 8)

/-- **Every leaf's word lies inside its row**: the row holding it is a row of the circuit, and holds each
of the word's sixteen bits. -/
def LeavesInRows (c : Circuit) : Prop :=
  ∀ u < c.upv, ∀ j < (c.unit.inGroups.getD 0 default).bits.size, 0 ≤ (c.leavesIn.getD u #[])[j]! → ∀ t < 16,
    wordPort c ((c.leavesIn.getD u #[])[j]!).toNat < c.ports.size ∧
      16 * (((c.leavesIn.getD u #[])[j]!).toNat -
        (Typed.starts c)[wordPort c ((c.leavesIn.getD u #[])[j]!).toNat]!) + t <
          c.ports[wordPort c ((c.leavesIn.getD u #[])[j]!).toNat]!.bits

/-- **A leaf bit's key is its source's message bit**, or the zero where it has no source, for a unit with
only leaf inputs. -/
theorem srcKey_source {c : Circuit} (C : CheckFacts c) (h1 : c.unit.inGroups.size = 1)
    (hnd : (portBits c.unit.inGroups).Nodup) (hrows : LeavesInRows c) {u r : ℕ} (hu : u < c.upv)
    (hr : r < c.unit.inWords * WORD) (hm : r ∈ portBits c.unit.inGroups) :
    (leafSource c u r = none ∧ srcKey c (u * (c.unit.inWords * WORD) + r) = .zero) ∨
      ∃ p q byte bit, leafSource c u r = some p ∧ srcKey c (u * (c.unit.inWords * WORD) + r) = .msg q byte bit ∧
        q < c.ports.size ∧ bit < 8 ∧ ∀ g, Typed.msgCol c g q byte bit = inputColumn c g p := by
  have hW : 0 < c.unit.inWords * WORD := by omega
  have hmod : (u * (c.unit.inWords * WORD) + r) % (c.unit.inWords * WORD) = r := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
  have hdiv : (u * (c.unit.inWords * WORD) + r) / (c.unit.inWords * WORD) = u := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hW, Nat.div_eq_of_lt hr, Nat.zero_add]
  obtain ⟨j, t, hj, ht, hjt⟩ := mem_portBits hm
  have hport : portOf (portCols c.unit.inGroups) r = j := by rw [hjt]; exact portOf_eq hnd hj ht
  have hj0 : j < (c.unit.inGroups.getD 0 default).bits.size := by
    obtain ⟨g, hg⟩ := List.length_eq_one_iff.1 (show c.unit.inGroups.toList.length = 1 by simpa using h1)
    have hgs : c.unit.inGroups = #[g] := Array.toList_inj.1 (by simpa using hg)
    have hsz : (portCols #[g]).size = g.bits.size := by
      simpa using congrArg List.length (portCols_single g)
    rw [hgs] at hj ⊢
    simpa [hsz] using hj
  have ht16 : t < 16 := (leafPort C hj0).2.2 ▸ ht
  have htr : r - (portCols c.unit.inGroups)[j]!.1 = t := by omega
  have hkey : srcKey c (u * (c.unit.inWords * WORD) + r) = srcAt c u j t := by
    unfold srcKey
    rw [hmod, hdiv, ite_eq_left hm, hport, htr]
  unfold leafSource
  rw [ite_eq_left hm, hport, htr, hkey]
  unfold srcAt
  rw [ite_eq_left hj0]
  by_cases hl : (c.leavesIn.getD u #[])[j]! < 0
  · exact Or.inl ⟨by rw [ite_eq_right (by omega)], by rw [ite_eq_left hl]⟩
  · obtain ⟨hq, hb⟩ := hrows u hu j hj0 (by omega) t ht16
    refine Or.inr ⟨_, wordPort c ((c.leavesIn.getD u #[])[j]!).toNat,
      2 * (((c.leavesIn.getD u #[])[j]!).toNat -
        (Typed.starts c)[wordPort c ((c.leavesIn.getD u #[])[j]!).toNat]!) + t / 8, t % 8,
      by rw [ite_eq_left (by omega)], ?_, hq, Nat.mod_lt _ (by decide), fun g => ?_⟩
    · rw [ite_eq_right hl]
      exact ite_eq_left hb
    · unfold inputColumn
      have e : 1 + 16 * ((c.leavesIn.getD u #[])[j]!).toNat + t - 1 = 16 * ((c.leavesIn.getD u #[])[j]!).toNat + t := by
        omega
      rw [e, Nat.mul_add_div (by decide), Nat.div_eq_of_lt ht16, Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt ht16]

/-- **Leaves on word rows lie inside their rows**: every row holds all sixteen bits of each of its words, and
every leaf's word is one of the rows' words. -/
theorem leavesInRows {c : Circuit} (hw : ∀ p ∈ c.ports.toList, p.bits = 16 * p.words)
    (hl : ∀ u < c.upv, ∀ j < (c.unit.inGroups.getD 0 default).bits.size,
      ((c.leavesIn.getD u #[])[j]!).toNat < c.inWords) : LeavesInRows c := by
  intro u hu j hj _ t ht
  obtain ⟨hq, hle, hlt⟩ := Layout.starts_find c (q := wordPort c ((c.leavesIn.getD u #[])[j]!).toNat)
    (hl u hu j hj) rfl
  refine ⟨hq, ?_⟩
  rw [getElem!_pos c.ports _ hq, hw _ (Array.getElem_mem_toList hq)]
  omega

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **A unit's input rows outside its ports carry zero**, in every block of a satisfying witness. Δ writes
only port bits, so the row is the unit net's: this holds when the net's rows there are empty. -/
def PaddingZero (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) : Prop :=
  ∀ z : Witness (L.model regs).m, (L.model regs).Satisfies z → ∀ (o : Fin (2 ^ (L.model regs).nbl)) (s₀ r : ℕ),
    s₀ < st.c.unitRange.count → r < st.c.unit.inWords * WORD → r ∉ portBits st.c.unit.inGroups →
    ∀ x : Fin (2 ^ (L.model regs).kLog), x.val = st.c.unitRange.slot s₀ + r → (L.model regs).block z o x = 0

/-- **The unit inputs of the accepted statement carry their sources**: a leaf bit its row word's message
bit, a zero leaf's bit and a row outside the ports zero. -/
theorem inputsCopy (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) (hpad : PaddingZero L regs) :
    InputsCopy L regs (leafSource st.c) fun g p => Fin.ofNat _ (inputColumn st.c g p) := by
  intro z hz o g u r hg hu hr x hx
  have Lf := HiddenExec.flat_layout ht h
  have F := HiddenExec.flat_unitFacts ht h
  have hR := HiddenExec.unitRowsFlat ht h hout
  have hparse := (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hs₀ := L.slot_lt hg hu
  by_cases hm : r ∈ portBits st.c.unit.inGroups
  · have hxs : u * (st.c.unit.inWords * WORD) + r < st.c.upv * (st.c.unit.inWords * WORD) :=
      Rows.mul_add_lt hu hr
    have hmod : (u * (st.c.unit.inWords * WORD) + r) % (st.c.unit.inWords * WORD) = r := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
    have hdiv : (u * (st.c.unit.inWords * WORD) + r) / (st.c.unit.inWords * WORD) = u := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hr, Nat.zero_add]
    -- the copy position of the stacked input is the slot's input's
    have hpos : ∀ (s off : ℕ) (hs : s < st.c.unitRange.count), s = g * st.c.upv + u → off = r →
        copyAt Lf regs F hs off = copyAt Lf regs F hs₀ r := by
      rintro _ _ _ rfl rfl; rfl
    have hcopy : (L.model regs).block z o x =
        (L.model regs).block z o (copyPos Lf regs F hg (u * (st.c.unit.inWords * WORD) + r)) := by
      rw [copyAt_blockH L Lf regs F hR hs₀ hr x hx hz o]
      unfold copyPos
      rw [dite_eq_left hxs, hpos _ _ _ (by rw [hdiv]) hmod]
    rw [hcopy]
    rcases srcKey_source F.check h1 (unit_nodup Lf) hrows hu hr hm with ⟨hsrc, hkey⟩ |
      ⟨p, q, byte, b, hsrc, hkey, hq, hb, hcol⟩
    · obtain ⟨s₁, hs₁, he⟩ := copyPos_zero Lf regs F hg hxs hkey
      rw [hsrc, he, zeroPos_blockH L Lf regs F hs₁ hz o]
      rfl
    · have hlt := Layout.msgCol_lt_of_parse hparse hg hq byte b hb
      rcases copyPos_key Lf regs F hg hxs (by rw [hkey]; exact Src.noConfusion)
          (fun k off => by rw [hkey]; exact Src.noConfusion) with he | ⟨hge, -⟩
      · rw [hkey] at he
        rw [hsrc]
        show _ = bit ((L.model regs).block z o (Fin.ofNat _ (inputColumn st.c g p)))
        congr 2
        refine Fin.ext ?_
        rw [he, Fin.val_ofNat, ← hcol g]
        exact (Nat.mod_eq_of_lt hlt).symm
      · rw [hkey] at hge
        exact absurd hlt hge
  · rw [show leafSource st.c u r = none by unfold leafSource; rw [ite_eq_right hm],
      hpad z hz o _ r hs₀ hr hm x hx]
    rfl

/-- **The executable's table is placed in the statement `Stmt.setupHidden` accepts**, at untyped, flat tags
and no public inputs, for a unit with only leaf inputs whose leaves lie inside their rows. -/
noncomputable def placed_of_setupHidden (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) (hpad : PaddingZero L regs)
    {t : Table} (hr : Reads t st (leafSource st.c)) : Placed t (L.model regs) :=
  placed (parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)) hr (inputsCopy ht hi h hout h1 hrows L regs hpad)

end FlockChain

namespace FlockChain

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Model FlockSoundness.Accounting
open FlockSoundness.Discharge

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

open Classical in
/-- **Knowledge soundness of one plain Flock table for the statement the executable reads of it**: the table's
block R1CS `I.S` is the accepted statement's (`hS`), and the verifier accepts while the extractor returns no
witness of `t.statement l` with probability at most `ε_know(σ, reruns)`. -/
theorem knowledge_sound_setupHidden {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (I : PlainTable A) {tags : Flock.Tags} {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Flock.Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) (hS : I.S = L.model regs)
    (hpad : PaddingZero L regs) {t : Table} (hr : Reads t st (leafSource st.c))
    (l : Security.Ports t.circuit.Gate 1024) (salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m))
    (hopen : RowsOpen (hS.symm ▸ placed_of_setupHidden ht hi h hout h1 hrows L regs hpad hr : Placed t I.S) l salt)
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.game H E))
      (Seed := Fin reruns → Coins (I.game H E))
      (fun _ w => (t.statement l).Holds Op.eval w) id (fun σ c _ => play (I.game H E) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun σ _ ev => mean (fun r : Tape (I.game H E) σ × (Fin reruns → Tape (I.game H E) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ I.knowledgeError H E σ reruns) :=
  knowledge_sound_table hA H E I _ l salt hopen reruns hK

end FlockChain
