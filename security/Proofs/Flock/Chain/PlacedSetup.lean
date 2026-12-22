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
* `inputsCopy`: `InputsCopy` at these, from Δ's copies into the leaf ports (`copyAt_blockH`).
* `placed_of_setupHidden`: `Placed t (L.model regs)` for the accepted statement.

Two conditions on the circuit are hypotheses here, both facts of a table the executable parses
(`PlacedTable.lean`): the unit has one input group, so no input is cut from a wire, and every leaf's word
lies inside its row (`LeavesInRows`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open FlockSoundness.Discharge.HiddenExec (leafPort copyAt_blockH)
open Verity.Flock.Argument (Table)

/-- The row port holding row word `x`: the last that starts at or before it. -/
def wordPort (c : Circuit) (x : ℕ) : ℕ :=
  ((List.range (Typed.starts c).size).reverse.find? fun q => (Typed.starts c)[q]! ≤ x).getD 0

/-- Rows hold consecutive words: an earlier row ends where or before a later one starts. -/
theorem starts_mono (c : Circuit) {a b : ℕ} (hab : a < b) (hb : b < c.ports.size) :
    (Typed.starts c)[a]! + c.ports[a]!.words ≤ (Typed.starts c)[b]! := by
  have ha : a < c.ports.size := by omega
  rw [Layout.starts_get c ha, Layout.starts_get c hb, getElem!_pos c.ports a ha]
  have htake : ((c.ports.toList.take (a + 1)).map (·.words)).sum =
      ((c.ports.toList.take a).map (·.words)).sum + c.ports[a].words := by
    rw [List.take_add_one, List.map_append, List.sum_append, List.getElem?_eq_getElem (by simpa using ha)]
    simp
  rw [← htake]
  have hsub : List.Sublist (c.ports.toList.take (a + 1)) (c.ports.toList.take b) := by
    rw [show c.ports.toList.take (a + 1) = (c.ports.toList.take b).take (a + 1) by
      rw [List.take_take, Nat.min_eq_left (by omega)]]
    exact List.take_sublist _ _
  exact List.Sublist.sum_le_sum (hsub.map _) fun _ _ => Nat.zero_le _

/-- **The row holding a word is the one whose words span it.** -/
theorem wordPort_eq (c : Circuit) {q x : ℕ} (hq : q < c.ports.size) (hlo : (Typed.starts c)[q]! ≤ x)
    (hhi : x < (Typed.starts c)[q]! + c.ports[q]!.words) : wordPort c x = q := by
  have hx : x < c.inWords := by
    refine lt_of_lt_of_le hhi ?_
    rw [Layout.starts_get c hq, getElem!_pos c.ports q hq, Layout.inWords_eq]
    have htake : ((c.ports.toList.take (q + 1)).map (·.words)).sum =
        ((c.ports.toList.take q).map (·.words)).sum + c.ports[q].words := by
      rw [List.take_add_one, List.map_append, List.sum_append, List.getElem?_eq_getElem (by simpa using hq)]
      simp
    rw [← htake]
    exact List.Sublist.sum_le_sum ((List.take_sublist _ _).map _) fun _ _ => Nat.zero_le _
  obtain ⟨hq', hle, hlt⟩ := Layout.starts_find c (q := wordPort c x) hx rfl
  rw [← getElem!_pos c.ports _ hq'] at hlt
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with h | h
  · have := starts_mono c h hq
    omega
  · have := starts_mono c h hq'
    omega

/-- **The input position a unit's input row copies**: bit `t` of a leaf on row word `x` is position
`1 + 16 x + t`; the rows outside the ports have none. -/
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

/-- A unit with one input group has only leaf ports. -/
theorem leafPorts {c : Circuit} (h1 : c.unit.inGroups.size = 1) :
    (portCols c.unit.inGroups).size = (c.unit.inGroups.getD 0 default).bits.size := by
  obtain ⟨g, hg⟩ := List.length_eq_one_iff.1 (show c.unit.inGroups.toList.length = 1 by simpa using h1)
  have hgs : c.unit.inGroups = #[g] := Array.toList_inj.1 (by simpa using hg)
  rw [hgs]
  simpa using congrArg List.length (portCols_single g)

/-- **A leaf bit's key is its source's message bit**, for a unit with only leaf inputs. -/
theorem srcKey_source {c : Circuit} (C : CheckFacts c) (h1 : c.unit.inGroups.size = 1)
    (hnd : (portBits c.unit.inGroups).Nodup) (hrows : LeavesInRows c) {u r p : ℕ} (hu : u < c.upv)
    (hr : r < c.unit.inWords * WORD) (hs : leafSource c u r = some p) :
    ∃ q byte bit, srcKey c (u * (c.unit.inWords * WORD) + r) = .msg q byte bit ∧
      q < c.ports.size ∧ bit < 8 ∧ ∀ g, Typed.msgCol c g q byte bit = inputColumn c g p := by
  have hW : 0 < c.unit.inWords * WORD := by omega
  have hmod : (u * (c.unit.inWords * WORD) + r) % (c.unit.inWords * WORD) = r := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
  have hdiv : (u * (c.unit.inWords * WORD) + r) / (c.unit.inWords * WORD) = u := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hW, Nat.div_eq_of_lt hr, Nat.zero_add]
  unfold leafSource at hs
  by_cases hm : r ∈ portBits c.unit.inGroups
  swap
  · rw [ite_eq_right hm] at hs
    cases hs
  rw [ite_eq_left hm] at hs
  obtain ⟨j, t, hj, ht, hjt⟩ := mem_portBits hm
  have hport : portOf (portCols c.unit.inGroups) r = j := by rw [hjt]; exact portOf_eq hnd hj ht
  have hj0 : j < (c.unit.inGroups.getD 0 default).bits.size := leafPorts h1 ▸ hj
  have ht16 : t < 16 := (leafPort C hj0).2.2 ▸ ht
  have htr : r - (portCols c.unit.inGroups)[j]!.1 = t := by omega
  rw [hport, htr] at hs
  by_cases hl : 0 ≤ (c.leavesIn.getD u #[])[j]!
  swap
  · rw [ite_eq_right hl] at hs
    cases hs
  rw [ite_eq_left hl] at hs
  obtain rfl := Option.some.inj hs
  obtain ⟨hq, hb⟩ := hrows u hu j hj0 hl t ht16
  refine ⟨wordPort c ((c.leavesIn.getD u #[])[j]!).toNat,
    2 * (((c.leavesIn.getD u #[])[j]!).toNat -
      (Typed.starts c)[wordPort c ((c.leavesIn.getD u #[])[j]!).toNat]!) + t / 8, t % 8, ?_, hq,
    Nat.mod_lt _ (by decide), fun g => ?_⟩
  · unfold srcKey
    rw [hmod, hdiv, ite_eq_left hm, hport, htr]
    unfold srcAt
    rw [ite_eq_left hj0, ite_eq_right (by omega)]
    exact ite_eq_left hb
  · unfold inputColumn
    have e : 1 + 16 * ((c.leavesIn.getD u #[])[j]!).toNat + t - 1 = 16 * ((c.leavesIn.getD u #[])[j]!).toNat + t := by
      omega
    rw [e, Nat.mul_add_div (by decide), Nat.div_eq_of_lt ht16, Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt ht16]

/-- **Leaves on word rows lie inside their rows**: every row holds all sixteen bits of each of its words, and
every leaf's word is one of the rows' words. -/
theorem leavesInRows {c : Circuit} (hw : ∀ p ∈ c.ports.toList, p.bits = 16 * p.words)
    (hl : ∀ u < c.upv, ∀ j < (c.unit.inGroups.getD 0 default).bits.size, 0 ≤ (c.leavesIn.getD u #[])[j]! →
      ((c.leavesIn.getD u #[])[j]!).toNat < c.inWords) : LeavesInRows c := by
  intro u hu j hj h0 t ht
  obtain ⟨hq, hle, hlt⟩ := Layout.starts_find c (q := wordPort c ((c.leavesIn.getD u #[])[j]!).toNat)
    (hl u hu j hj h0) rfl
  refine ⟨hq, ?_⟩
  rw [getElem!_pos c.ports _ hq, hw _ (Array.getElem_mem_toList hq)]
  omega

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **The unit inputs of the accepted statement carry their sources**: a leaf bit carries its row word's
message bit. -/
theorem inputsCopy (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) :
    InputsCopy L regs (leafSource st.c) fun g p => Fin.ofNat _ (inputColumn st.c g p) := by
  intro z hz o g u r p hg hu hr hsrc x hx
  have Lf := HiddenExec.flat_layout ht h
  have F := HiddenExec.flat_unitFacts ht h
  have hR := HiddenExec.unitRowsFlat ht h hout
  have hparse := (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hs₀ := L.slot_lt hg hu
  have hxs : u * (st.c.unit.inWords * WORD) + r < st.c.upv * (st.c.unit.inWords * WORD) :=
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
  obtain ⟨q, byte, b, hkey, hq, hb, hcol⟩ := srcKey_source F.check h1 (unit_nodup Lf) hrows hu hr hsrc
  have hlt := Layout.msgCol_lt_of_parse hparse hg hq byte b hb
  rcases copyPos_key Lf regs F hg hxs (by rw [hkey]; exact Src.noConfusion)
      (fun k off => by rw [hkey]; exact Src.noConfusion) with he | ⟨hge, -⟩
  · rw [hkey] at he
    rw [hcopy]
    show _ = bit ((L.model regs).block z o (Fin.ofNat _ (inputColumn st.c g p)))
    congr 2
    refine Fin.ext ?_
    rw [he, Fin.val_ofNat, ← hcol g]
    exact (Nat.mod_eq_of_lt hlt).symm
  · rw [hkey] at hge
    exact absurd hlt hge

/-- **The executable's table is placed in the statement `Stmt.setupHidden` accepts**, at untyped, flat tags
and no public inputs, for a unit with only leaf inputs whose leaves lie inside their rows. -/
noncomputable def placed_of_setupHidden (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) {t : Table}
    (hr : Reads t st (leafSource st.c)) : Placed t (L.model regs) :=
  placed (parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)) hr (inputsCopy ht hi h hout h1 hrows L regs)

end FlockChain
