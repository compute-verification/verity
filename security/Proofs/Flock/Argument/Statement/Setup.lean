import Proofs.Flock.Argument.Statement.Placement
import Proofs.Flock.Soundness.Discharge.Hidden.Theorems
import Proofs.Flock.Soundness.Discharge.HiddenExec.CopiesP
import Proofs.Flock.Soundness.Discharge.HiddenExec.Setup
import Proofs.Flock.Soundness.Discharge.Layout.KeyProg

/-!
# The executable's table is placed in the statement `Stmt.setupHidden` accepts

`Statement/Placement.lean`'s hypotheses on a layout, for the statement `st` that `Stmt.setupHidden` returns at untyped,
flat tags and no public inputs, the form the executable sets its table up in.

* `leafSource c u r`: the input position unit `u`'s input row `r` copies, bit `t` of a leaf on row word `x`
  being position `1 + 16 x + t`; `inputColumn c g p`: the block column of input position `p` of template
  instance `g`, its row word's message bit in the rows' SHA-512 slots.
* `inputsCopy`: `InputsCopy` at these, from Δ's copies into the leaf ports (`copyAt_blockH`) and the
  forced-zero rows (`zeroPos_blockH`).
* `placed_of_setupHidden`: `Placed t (L.model regs)` for the accepted statement.

Three conditions on the circuit are hypotheses here, all facts of a table the executable parses
(`Statement/Parse.lean`): the unit has one input group, so no input is cut from a wire (`inGroups.size = 1`);
every leaf's word lies inside its row (`LeavesInRows`); and the unit net's input rows outside its ports are
empty (`PaddingEmpty`), so that no input bit is free (`placed_padding`).
-/

set_option autoImplicit false

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open FlockSoundness.Discharge.HiddenExec (leafPort copyAt_blockH zeroPos_blockH)
open Verity.Flock.Argument (Table)

/-- The row port holding row word `x`: the last that starts at or before it. -/
def wordPort (c : Circuit) (x : ℕ) : ℕ :=
  ((List.range (Typed.starts c).size).reverse.find? fun q => (Typed.starts c)[q]! ≤ x).getD 0

/-- Rows hold consecutive words: an earlier row ends where or before a later one starts. -/
theorem starts_apart (c : Circuit) {a b : ℕ} (hab : a < b) (hb : b < c.ports.size) :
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
  · have := starts_apart c h hq
    omega
  · have := starts_apart c h hq'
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
  have hj0 : j < (c.unit.inGroups.getD 0 default).bits.size := leafPorts h1 ▸ hj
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

/-- **The unit net's input rows outside its ports are empty**: no free input bit. -/
def PaddingEmpty (c : Circuit) : Prop :=
  0 < c.upv → ∀ r < c.unit.inWords * WORD, r < c.unit.constPos → r ∉ portBits c.unit.inGroups →
    c.unit.a.row r = #[] ∧ c.unit.b.row r = #[]

/-- An empty row has no entries. -/
theorem sparseEntry_empty {m : Sparse} {r : ℕ} (h : m.row r = #[]) (j : ℕ) : sparseEntry m r j = 0 := by
  have hlen : m.len[r]! = 0 := by
    have := congrArg Array.size h
    simp only [Sparse.row, Array.size_map, Array.size_range, Array.size_empty, Array.getD_eq_getD_getElem?] at this
    rw [getElem!_def]
    cases hlr : m.len[r]? <;> simp_all
  unfold sparseEntry
  rw [hlen]
  simp

/-- **Δ adds nothing at a unit slot's input row outside the ports**, for a unit with only leaf inputs: its
pairs are at slot constants, the rows' bits, leaf bits and wired port bits. -/
theorem delta_padding {st : Stmt} (L : FlockSoundness.Layout st) (F : UnitFacts tags st)
    (h1 : st.c.unit.inGroups.size = 1) {s₀ r : ℕ} (hs₀ : s₀ < st.c.unitRange.count)
    (hr : r < st.c.unit.inWords * WORD) (hm : r ∉ portBits st.c.unit.inGroups) (j : ℕ) :
    st.da.toList.count (st.c.unitRange.slot s₀ + r, j) = 0 := by
  obtain ⟨rows, hd, hrows⟩ := F.delta
  have C := F.check
  have hok : ∀ n, NetOK (st.c.nets.getD n default).2 := fun n => (F.nets n).1
  have hb : r < 2 ^ st.c.unit.unitLog := lt_of_lt_of_le hr (L.fit st.c.unitNet).2
  have hbs : r < 2 ^ st.c.unitRange.slotLog := by rw [L.unit_slotLog]; exact hb
  have hports := leafPorts h1
  rw [hd]
  refine List.count_eq_zero.2 fun hmem => ?_
  simp only [List.mem_append] at hmem
  rcases hmem with (((hc | hw) | hl) | hcut) | hwire
  · exact L.constPairs_not_below L.unit_mem L.unit_kind hs₀ (lt_of_lt_of_le hr L.unit_in) j hc
  · have hws := rowSlots_spec st.c.ports
    have hall := rowSlots_all st.c.ports
    rcases hrows _ hw with ⟨g, hg, pp, hpp, k, hk, i, hi, tt, htt, he⟩ | ⟨g, hg, pp, hpp, i, hi, tt, htt, he⟩
    · obtain ⟨hs1, hs2⟩ := hall _ (getElem_mem_toList' hpp) _ (getElem_mem_toList' hk)
      have hidx : 2 * ((HmRow.rowSlots st.c.ports).2[pp]!)[k]!.2 + i < 6 := by omega
      refine L.ne_unit_atT hok C F.parse.shaNet (Ne.symm F.sha) hg (by rw [C.perVu_sha]; exact hs1)
        (getElem_mem_toList' (by rw [C.sha_in.1]; exact hidx)) ?_ hs₀ hb he.symm
      rw [C.sha_in.2 _ hidx, sha_width _ _ hi]
      exact htt
    · obtain ⟨hil, hwd⟩ := hm_width C.hm_in hi
      refine L.ne_unit_atT hok C F.parse.hmNet (Ne.symm F.hm) hg ?_ (getElem_mem_toList' hil)
        (by rw [hwd]; exact htt) hs₀ hb he.symm
      rw [C.perVu_hm, ← hws]
      exact lt_of_lt_of_le hpp (le_nextPow2 _)
  · unfold Flat.leafPairs at hl
    obtain ⟨k, hk, hl⟩ := List.mem_flatMap.1 hl
    obtain ⟨jj, hjj, hl⟩ := List.mem_flatMap.1 hl
    obtain ⟨tt, htt, hl⟩ := List.mem_flatMap.1 hl
    have hfst : Flat.leafCol st.c k jj tt = st.c.unitRange.slot s₀ + r := by
      simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hl
      rcases hl with ⟨h, -⟩ | ⟨h, -⟩ <;> exact h.symm
    have hupv : 0 < st.c.upv := Nat.pos_of_ne_zero fun h0 => by
      rw [L.unit_count, h0, Nat.mul_zero] at hs₀; omega
    have hlt : k % st.c.upv < st.c.leavesIn.size := by rw [C.leaves.1]; exact Nat.mod_lt _ hupv
    have hli : (st.c.leavesIn.getD (k % st.c.upv) #[]).size = (st.c.unit.inGroups.getD 0 default).bits.size := by
      rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hlt, Option.getD_some,
        ← getElem!_pos st.c.leavesIn _ hlt]
      exact C.leaves.2 _ (Nat.mod_lt _ hupv)
    have hjl : jj < (st.c.unit.inGroups.getD 0 default).bits.size := hli ▸ List.mem_range.1 hjj
    obtain ⟨hjs, hcol, hwd⟩ := firstGroup_port C.unit_groups.1 hjl
    have htw : tt < (portCols st.c.unit.inGroups)[jj]!.2 := by
      rw [hwd, C.unit_groups.2 _ (getElem_mem_toList' (xs := (st.c.unit.inGroups.getD 0 default).bits) hjl)]
      exact List.mem_range.1 htt
    unfold Flat.leafCol at hfst
    rw [hcol, Nat.add_assoc] at hfst
    exact hm ((slot_add_inj (L.port_lt_slot hjs htw) hbs hfst).2 ▸ HiddenExec.port_mem hjs htw)
  · unfold Flat.cutPairs at hcut
    obtain ⟨g, _, hcut⟩ := List.mem_flatMap.1 hcut
    obtain ⟨e, he, _⟩ := List.mem_flatMap.1 hcut
    have := (C.cuts e he).2
    have := C.cut_leaf e he
    omega
  · unfold Flat.wirePairs at hwire
    obtain ⟨g, hg, hwire⟩ := List.mem_flatMap.1 hwire
    obtain ⟨w, hw, hwire⟩ := List.mem_flatMap.1 hwire
    obtain ⟨tt, htt, hwire⟩ := List.mem_flatMap.1 hwire
    have hfst : Flat.wireDst st.c g w + tt = st.c.unitRange.slot s₀ + r := by
      simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hwire
      rcases hwire with ⟨h, -⟩ | ⟨h, -⟩ <;> exact h.symm
    obtain ⟨hn, hi, hp⟩ := C.wires w hw
    by_cases hne : w.dst.1 = st.c.unitNet
    · have hleaf := C.wire_leaf w hw hne
      rw [hne] at hp
      have hp' : w.dst.2.2 < (portCols st.c.unit.inGroups).size := hp
      omega
    · refine L.ne_unit_atT hok C hn hne (List.mem_range.1 hg) hi
        (q := (portCols (st.c.nets.getD w.dst.1 default).2.inGroups).getD w.dst.2.2 default)
        (by rw [Layout.getD_portCols hp]; exact getElem_mem_toList' hp) (List.mem_range.1 htt) hs₀ hb hfst

/-- **The block rows at a unit slot's input row outside the ports are zero**, in `A` and in `B`, where the
unit net's rows there are empty. -/
theorem placed_padding {st : Stmt} (L : FlockSoundness.Layout st) (F : UnitFacts tags st)
    (h1 : st.c.unit.inGroups.size = 1) (hflat : st.c.tmpl = none) (hempty : PaddingEmpty st.c) {s₀ r : ℕ}
    (hs₀ : s₀ < st.c.unitRange.count) (hr : r < st.c.unit.inWords * WORD)
    (hm : r ∉ portBits st.c.unit.inGroups) (x j : Fin (2 ^ st.c.kLog))
    (hx : x.val = st.c.unitRange.slot s₀ + r) : placedA st x j = 0 ∧ placedB st x j = 0 := by
  have hb : r < 2 ^ st.c.unit.unitLog := lt_of_lt_of_le hr (L.fit st.c.unitNet).2
  have hupv : 0 < st.c.upv := Nat.pos_of_ne_zero fun h0 => by
    rw [L.unit_count, h0, Nat.mul_zero] at hs₀; omega
  have hrc : r < st.c.unit.constPos := by
    have := L.unit_at.in_le
    rw [lunit_flat hflat] at this
    omega
  obtain ⟨hea, heb⟩ := hempty hupv r hr hrc hm
  have hd0 : deltaEntry st.da x.val j.val = 0 := by
    rw [hx, deltaEntry_eq_count, delta_padding L F h1 hs₀ hr hm]
    rfl
  constructor
  · show rangesEntry st (slotEntryA st) x.val j.val + deltaEntry st.da x.val j.val = 0
    rw [hd0, add_zero, hx, L.rangesEntry_unit hs₀ hb]
    split
    · exact sparseEntry_empty hea _
    · rfl
  · show rangesEntry st (slotEntryB st) x.val j.val + deltaEntry st.db x.val j.val = 0
    rw [L.delta_b, hd0, add_zero, hx, L.rangesEntry_unit hs₀ hb]
    split
    · show sparseEntry st.c.unit.b r _ + lookupEntry st.c.unit.lookup r _ = 0
      rw [L.unit_lookup, sparseEntry_empty heb]
      rfl
    · rfl

/-- **The unit inputs of the accepted statement carry their sources**: a leaf bit its row word's message
bit, a zero leaf's bit and a row outside the ports zero. -/
theorem inputsCopy (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (hempty : PaddingEmpty st.c) (L : FlockSoundness.Layout st)
    (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) :
    InputsCopy L regs (leafSource st.c) fun g p => Fin.ofNat _ (inputColumn st.c g p) := by
  intro z hz o g u r hg hu hr x hx
  have Lf := HiddenExec.flat_layout ht h
  have F := HiddenExec.flat_unitFacts ht h
  have hR := HiddenExec.unitRowsFlat ht h hout
  have hparse := (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hflat : st.c.tmpl = none := parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)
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
  · have hb : r < 2 ^ st.c.unit.unitLog := lt_of_lt_of_le hr (L.fit st.c.unitNet).2
    have hZ : ZeroRow (L.model regs) x :=
      ⟨fun j => ((hR _ hs₀ r hb x j hx).1).trans (placed_padding Lf F h1 hflat hempty hs₀ hr hm x j hx).1,
        fun j => ((hR _ hs₀ r hb x j hx).2).trans (placed_padding Lf F h1 hflat hempty hs₀ hr hm x j hx).2⟩
    rw [show leafSource st.c u r = none by unfold leafSource; rw [ite_eq_right hm], hZ.block_eq hz o]
    rfl

/-- **The executable's table is placed in the statement `Stmt.setupHidden` accepts**, at untyped, flat tags
and no public inputs, for a unit with only leaf inputs whose leaves lie inside their rows. -/
noncomputable def placed_of_setupHidden (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hout : Hidden.Any.OutRowsS st.c) (h1 : st.c.unit.inGroups.size = 1) (hrows : LeavesInRows st.c)
    (hempty : PaddingEmpty st.c) (L : FlockSoundness.Layout st)
    (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) {t : Table} (hr : Reads t st (leafSource st.c)) :
    Placed t (L.model regs) :=
  placed (parse_tmpl_none ht (HiddenExec.setupHidden_parseC hi h)) hr (inputsCopy ht hi h hout h1 hrows hempty L regs)

end FlockArgument
