module

public import Proofs.Constructions.Flock.Statement.Setup
public import Proofs.Constructions.Flock.Statement.Loops
public import Proofs.Flock.Soundness.Discharge.Integrate.Accepted

/-!
# What the executable's table reads, from its parse

`parsed_of_table`: what a table the executable parses holds of its statement (`Parsed`). `TableAccepted` bundles the two
accepts, and `TableAccepted.place` places the table in the statement.
-/

@[expose] public section

namespace FlockArgument

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open FlockSoundness.Discharge.HiddenExec (leafPort port_mem)
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

/-- One leaf's step of the executable's source loop: a leaf on row word `x` writes position `1 + 16 x + t` at bit `t` of
its port, and a zero leaf nothing. -/
def sourceStep (s : Array (Option ℕ)) (x : (ℕ × ℕ) × ℤ) : Array (Option ℕ) :=
  if 0 ≤ x.2 then (List.range 16).foldl (fun s t => s.set! (x.1.1 + t) (some (1 + 16 * x.2.toNat + t))) s else s

theorem sourceStep_spec (s : Array (Option ℕ)) (x : (ℕ × ℕ) × ℤ) :
    (sourceStep s x).size = s.size ∧ ∀ r, (sourceStep s x)[r]? =
      if 0 ≤ x.2 ∧ x.1.1 ≤ r ∧ r < x.1.1 + 16 ∧ r < s.size then some (some (1 + 16 * x.2.toNat + (r - x.1.1)))
      else s[r]? := by
  unfold sourceStep
  by_cases hl : 0 ≤ x.2
  · rw [ite_eq_left hl]
    have h := fold_set (fun t => some (1 + 16 * x.2.toNat + t)) x.1.1 16 s
    refine ⟨h.1, fun r => (h.2 r).trans ?_⟩
    by_cases hc : x.1.1 ≤ r ∧ r < x.1.1 + 16 ∧ r < s.size
    · rw [ite_eq_left hc, ite_eq_left ⟨hl, hc⟩]
    · rw [ite_eq_right hc, ite_eq_right (fun h' => hc h'.2)]
  · rw [ite_eq_right hl]
    exact ⟨rfl, fun r => by rw [ite_eq_right (fun h' => hl h'.1)]⟩

/-- The source loop's invariant: after the first `k` ports, bit `t` of port `p` holds its leaf's position where `p < k`
and the leaf is on a row word, and every other cell nothing. -/
theorem fold_sources (leaves : Array (ℕ × ℕ)) (li : Array ℤ) (N : ℕ) (hsz : li.size = leaves.size)
    (hinj : ∀ p p' t t', p < leaves.size → p' < leaves.size → t < 16 → t' < 16 →
      leaves[p]!.1 + t = leaves[p']!.1 + t' → p = p' ∧ t = t') (k : ℕ) (hk : k ≤ leaves.size) :
    (((leaves.zip li).toList.take k).foldl sourceStep (Array.replicate N none)).size = N ∧
    ∀ r < N,
      (∀ p t, p < leaves.size → t < 16 → r = leaves[p]!.1 + t →
        (((leaves.zip li).toList.take k).foldl sourceStep (Array.replicate N none))[r]? =
          some (if p < k ∧ 0 ≤ li[p]! then some (1 + 16 * (li[p]!).toNat + t) else none)) ∧
      ((∀ p t, p < leaves.size → t < 16 → r ≠ leaves[p]!.1 + t) →
        (((leaves.zip li).toList.take k).foldl sourceStep (Array.replicate N none))[r]? = some none) := by
  induction k with
  | zero =>
    refine ⟨by simp, fun r hr => ⟨fun p t _ _ _ => ?_, fun _ => ?_⟩⟩
    · simp [hr]
    · simp [hr]
  | succ k ih =>
    obtain ⟨hs, hv⟩ := ih (by omega)
    have hlen : k < (leaves.zip li).toList.length := by simp [hsz]; omega
    have hget : (leaves.zip li).toList[k] = (leaves[k]!, li[k]!) := by
      simp [getElem!_pos leaves k (by omega), getElem!_pos li k (by omega)]
    rw [List.take_succ_eq_append_getElem hlen, List.foldl_append, List.foldl_cons, List.foldl_nil, hget]
    obtain ⟨f1, f2⟩ := sourceStep_spec (((leaves.zip li).toList.take k).foldl sourceStep (Array.replicate N none))
      (leaves[k]!, li[k]!)
    rw [hs] at f2
    dsimp only at f2
    refine ⟨f1.trans hs, fun r hr => ⟨fun p t hp ht he => ?_, fun hno => ?_⟩⟩
    · rw [f2, (hv r hr).1 p t hp ht he]
      by_cases hpk : p = k
      · subst hpk
        by_cases hl : 0 ≤ li[p]!
        · rw [ite_eq_left ⟨hl, by omega, by omega, hr⟩, ite_eq_left ⟨by omega, hl⟩]
          congr 3
          omega
        · rw [ite_eq_right (fun h' => hl h'.1), ite_eq_right (by omega), ite_eq_right (fun h' => hl h'.2)]
      · rw [ite_eq_right (fun hc => hpk (hinj p k t (r - leaves[k]!.1) hp (by omega) ht (by omega) (by omega)).1)]
        congr 1
        by_cases h' : p < k ∧ 0 ≤ li[p]!
        · rw [ite_eq_left h', ite_eq_left ⟨by omega, h'.2⟩]
        · rw [ite_eq_right h', ite_eq_right (by omega)]
    · rw [f2, ite_eq_right (fun hc => hno k (r - leaves[k]!.1) (by omega) (by omega) (by omega)), (hv r hr).2 hno]

variable {c : Circuit}

/-- A unit's leaves are one per leaf port. -/
theorem leaves_size (C : CheckFacts c) (h1 : c.unit.inGroups.size = 1) {u : ℕ} (hu : u < c.upv) :
    (c.leavesIn.getD u #[]).size = (portCols c.unit.inGroups).size := by
  have hlt : u < c.leavesIn.size := by rw [C.leaves.1]; exact hu
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hlt, Option.getD_some, ← getElem!_pos c.leavesIn _ hlt,
    C.leaves.2 _ hu, leafPorts h1]

/-- The finished source loop holds `leafSource`: the unit's input row `r` reads its leaf's position. -/
theorem source_get (C : CheckFacts c) (h1 : c.unit.inGroups.size = 1) (hnd : (portBits c.unit.inGroups).Nodup)
    {u r : ℕ} (hu : u < c.upv) (hr : r < c.unit.inWords * 128) :
    (((portCols c.unit.inGroups).zip (c.leavesIn.getD u #[])).toList.foldl sourceStep
      (Array.replicate (c.unit.inWords * 128) none)).getD r none = leafSource c u r := by
  have hsz := leaves_size C h1 hu
  have hw : ∀ p < (portCols c.unit.inGroups).size, (portCols c.unit.inGroups)[p]!.2 = 16 := fun p hp =>
    (leafPort C (leafPorts h1 ▸ hp)).2.2
  have key := fold_sources (portCols c.unit.inGroups) (c.leavesIn.getD u #[]) (c.unit.inWords * 128) hsz
    (fun p p' t t' hp hp' ht ht' he =>
      portBits_inj hnd hp hp' (by rw [hw p hp]; exact ht) (by rw [hw p' hp']; exact ht') he)
    (portCols c.unit.inGroups).size le_rfl
  rw [List.take_of_length_le (by simp)] at key
  obtain ⟨hin, hout⟩ := key.2 r hr
  rw [Array.getD_eq_getD_getElem?]
  unfold leafSource
  by_cases hm : r ∈ portBits c.unit.inGroups
  · obtain ⟨p, t, hp, ht, hpt⟩ := mem_portBits hm
    have ht16 : t < 16 := hw p hp ▸ ht
    rw [hin p t hp ht16 hpt, ite_eq_left hm, hpt, portOf_eq hnd hp ht, Nat.add_sub_cancel_left, Option.getD_some]
    by_cases hl : 0 ≤ (c.leavesIn.getD u #[])[p]!
    · rw [ite_eq_left ⟨hp, hl⟩, ite_eq_left hl]
    · rw [ite_eq_right (fun h => hl h.2), ite_eq_right hl]
  · rw [hout (fun p t hp ht he => hm (he ▸ port_mem hp (by rw [hw p hp]; exact ht))), ite_eq_right hm]
    rfl

/-- The words of the rows before the last. -/
theorem pop_words (ports : Array Port) :
    Array.foldl (fun a p => a + p.words) 0 ports.pop = ((ports.toList.take (ports.size - 1)).map (·.words)).sum := by
  have hsum : ∀ (l : List Port) (a : ℕ), l.foldl (fun a p => a + p.words) a = a + (l.map (·.words)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons p l ih => intro a; rw [List.foldl_cons, ih]; simp [Nat.add_assoc]
  rw [← Array.foldl_toList, Array.toList_pop, hsum, Nat.zero_add, List.dropLast_eq_take, Array.length_toList]

/-- A row before the last ends within the words of the rows before the last. -/
theorem starts_pop (c : Circuit) {q : ℕ} (hq : q + 1 < c.ports.size) :
    (Typed.starts c)[q]! + c.ports[q]!.words ≤ Array.foldl (fun a p => a + p.words) 0 c.ports.pop :=
  (starts_end c (by omega) (show q < c.ports.size - 1 by omega)).trans_eq (pop_words _).symm

/-- The rows the executable lists for the ports before the last: row `i` starts at the words before it. -/
theorem fold_rows (l : List Port) (acc : List Verity.Flock.Argument.Row) (s : ℕ) :
    (l.foldl (fun (a : List Verity.Flock.Argument.Row × ℕ) p =>
        (a.1 ++ [⟨p.name, (List.range (16 * p.words)).map (1 + 16 * a.2 + ·)⟩], a.2 + p.words)) (acc, s)).1 =
      acc ++ (List.range l.length).map fun i =>
        ⟨(l.getD i default).name, (List.range (16 * (l.getD i default).words)).map
          (1 + 16 * (s + ((l.take i).map (·.words)).sum) + ·)⟩ := by
  induction l generalizing acc s with
  | nil => simp
  | cons p l ih =>
    rw [List.foldl_cons, ih, List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map]
    simp [Function.comp_def, List.take_succ_cons, Nat.add_assoc]

/-- The unit's output group starts at or past its input rows, so a returned word is no input of the unit. -/
def OutputsComputed (c : Circuit) : Prop := c.unit.inWords ≤ (c.unit.outGroups.getD 0 default).col

/-- Word `w` of the output is returned by the `j`-th output port of unit `u`, sixteen computed rows. -/
def ReturnedBy (c : Circuit) (w u j : ℕ) : Prop :=
  u < c.upv ∧ j < (portCols c.unit.outGroups).size ∧ j < (c.leavesOut.getD u #[]).size ∧
    (portCols c.unit.outGroups)[j]!.2 = 16 ∧ (c.leavesOut.getD u #[])[j]! = w ∧
    (portCols c.unit.outGroups)[j]!.1 + 16 ≤ c.unit.constPos

/-- What a table the executable parses holds of its statement: what it reads of the circuit, a unit with one input
group, distinct instances, one per instance of the statement, and the fields below. -/
structure Parsed (t : Table) (st : Stmt) : Prop where
  reads : Reads t st (leafSource st.c)
  group : st.c.unit.inGroups.size = 1
  nodup : t.ids.Nodup
  sampled : t.ids.length = st.n
  leaves : ∀ u < st.c.upv, ∀ j < (st.c.unit.inGroups.getD 0 default).bits.size,
    0 ≤ (st.c.leavesIn.getD u #[])[j]! → ((st.c.leavesIn.getD u #[])[j]!).toNat < st.c.inWords
  inputs : t.wiring.inputs = 16 * Array.foldl (fun a p => a + p.words) 0 st.c.ports.pop
  /-- a row per port, in order; a row before the last is its words' input positions -/
  rows : t.rows.length = st.c.ports.size ∧ ∀ q, q + 1 < st.c.ports.size → ∃ r, t.rows[q]? = some r ∧
    r.gates = (List.range (16 * st.c.ports[q]!.words)).map (1 + 16 * (Typed.starts st.c)[q]! + ·)
  /-- the last row is the output port's, sixteen positions a word -/
  output : ∃ r, t.rows[st.c.ports.size - 1]? = some r ∧
    r.gates.length = 16 * st.c.ports[st.c.ports.size - 1]!.words ∧
    ∀ w < st.c.ports[st.c.ports.size - 1]!.words, ∃ u j, ReturnedBy st.c w u j ∧
      ∀ b < 16, r.gates[16 * w + b]? =
        some (1 + t.wiring.inputs + u * t.wiring.rows + (portCols st.c.unit.outGroups)[j]!.1 + b)
  /-- the unit returns the outputs, one output port -/
  returns : st.c.outNet = st.c.unitNet ∧
    st.c.outPorts = #[(st.c.ports[st.c.ports.size - 1]!.name, st.c.ports[st.c.ports.size - 1]!.words)]
  /-- no input bit of a unit is free -/
  empty : PaddingEmpty st.c
  /-- a returned word is no input of the unit -/
  computed : OutputsComputed st.c
  /-- every row is a plain word row -/
  v1 : ∀ p ∈ st.c.ports.toList, p.v2 = false
  /-- the commitments are the public file's digests, a row's own, one per port of each instance -/
  commitments : t.commitments = st.pub.digests.toList ∧ st.pub.tables = none ∧
    st.pub.digests.size = st.n * st.c.ports.size

/-- What the executable's `table` accepts is `Parsed`. -/
theorem parsed_of_table {st : Stmt} (C : CheckFacts st.c) (hnd : (portBits st.c.unit.inGroups).Nodup)
    (hn : st.n ≤ st.c.g * 2 ^ (st.m - st.c.kLog)) {t : Table} (h : table st = .ok t) : Parsed t st := by
  have hnodup := Verity.Flock.Argument.table_nodup h
  replace h := read_of_table h
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, hdraw, h⟩ := except_bind_ok h
  obtain ⟨sample, hsample, h⟩ := except_bind_ok h
  obtain ⟨hc1, h⟩ := ite_else_throw h
  obtain ⟨hc0, h⟩ := ite_else_throw h
  obtain ⟨hc2, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨hc3, h⟩ := ite_else_throw h
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h <;> dsimp only at h
  · cases h
  obtain ⟨hc4, h⟩ := ite_else_throw h
  obtain ⟨src, hsrc, h⟩ := except_bind_ok h
  obtain ⟨_, hzero, h⟩ := except_bind_ok h
  obtain ⟨hcomp, h⟩ := ite_else_throw h
  obtain ⟨found, hfound, h⟩ := except_bind_ok h
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at hfound
  obtain ⟨hchk, hfold⟩ := forIn_list_fold
      (g := fun u s => ((portCols st.c.unit.outGroups).zip (st.c.leavesOut.getD u #[])).toList.foldl
        (fun (s : Array (Option ℕ)) x => s.set! x.2 (some (1 + 16 *
          Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop + u * st.c.unit.constPos + x.1.1))) s)
      (P := fun u => ∀ x ∈ ((portCols st.c.unit.outGroups).zip (st.c.leavesOut.getD u #[])).toList,
        (x.1.2 == 16 && decide (x.2 < out.words) && decide (st.c.unit.inWords * 128 ≤ x.1.1) &&
          decide (x.1.1 + 16 ≤ st.c.unit.constPos)) = true)
      (fun u _ s t hu => by
        obtain ⟨s1, hs1, hu⟩ := except_bind_ok hu
        rw [← Array.forIn_toList] at hs1
        obtain ⟨hx, rfl⟩ := forIn_list_fold
          (g := fun (x : (ℕ × ℕ) × ℕ) (s : Array (Option ℕ)) => s.set! x.2 (some (1 + 16 * Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop +
            u * st.c.unit.constPos + x.1.1)))
          (P := fun x => (x.1.2 == 16 && decide (x.2 < out.words) && decide (st.c.unit.inWords * 128 ≤ x.1.1) &&
            decide (x.1.1 + 16 ≤ st.c.unit.constPos)) = true)
          (fun x _ s' t' hx => ⟨(Except.ok.inj (ite_else_throw hx).2).symm, (ite_else_throw hx).1⟩) hs1
        exact ⟨(Except.ok.inj hu).symm, hx⟩)
      hfound
  have hfsz : found.size = out.words := by
    rw [hfold]
    exact (foldl_size (fun u s => foldl_size (fun x s => by simp) _ _) _ _).trans Array.size_replicate
  let Q : Array (Option ℕ) → Prop := fun s => ∀ w v, s[w]? = some (some v) → ∃ u j, ReturnedBy st.c w u j ∧
      v = 1 + 16 * Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop + u * st.c.unit.constPos +
        (portCols st.c.unit.outGroups)[j]!.1
  have hfrom : Q found := by
    rw [hfold]
    refine List.foldlRecOn (motive := Q) _ _ ?_ fun s hs u hu =>
      List.foldlRecOn (motive := Q) _ _ hs fun s' hs' x hx => ?_
    all_goals intro w v hw
    · have hw' : (Array.replicate out.words (none : Option ℕ))[w]? = some (some v) := hw
      rw [Array.getElem?_replicate] at hw'
      split at hw' <;> cases hw'
    · have hcx := hchk u hu x hx
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcx
      rw [Array.set!_eq_setIfInBounds, Array.getElem?_setIfInBounds] at hw
      by_cases hwx : x.2 = w
      · rw [ite_eq_left hwx] at hw
        split at hw
        · obtain rfl := Option.some.inj (Option.some.inj hw)
          obtain ⟨j, hj, hjx⟩ := List.mem_iff_getElem.1 hx
          have hj' : j < (portCols st.c.unit.outGroups).size ∧ j < (st.c.leavesOut.getD u #[]).size := by
            simpa using hj
          have hx1 : x.1 = (portCols st.c.unit.outGroups)[j]! := by
            rw [← hjx, getElem!_pos _ j hj'.1]; simp
          have hx2 : x.2 = (st.c.leavesOut.getD u #[])[j]! := by
            rw [← hjx, getElem!_pos _ j hj'.2]; simp
          have hul : u < st.c.upv := by
            have := List.mem_range'.1 hu
            simp [Std.Legacy.Range.size] at this
            omega
          exact ⟨u, j, ⟨hul, hj'.1, hj'.2, hx1 ▸ hcx.1.1.1, hx2.symm.trans hwx, hx1 ▸ hcx.2⟩, by rw [hx1]⟩
        · cases hw
      · rw [ite_eq_right hwx] at hw
        exact hs' w v hw
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h <;> dsimp only at h
  · cases h
  obtain ⟨ps, hps, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain rfl := Except.ok.inj h
  simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hc0 hc1 hc2 hc3 hc4
  rw [← Array.forIn_toList, List.forIn_pure_yield_eq_foldl] at hps
  obtain rfl := Except.ok.inj hps
  have hsize : 0 < st.c.ports.size := by
    refine Nat.pos_of_ne_zero fun h0 => ?_
    rw [Array.eq_empty_of_size_eq_zero h0] at hback
    cases hback
  have hout : st.c.ports[st.c.ports.size - 1]! = out := by
    rw [Array.back?_eq_getElem?] at hback
    rw [getElem!_pos st.c.ports _ (by omega)]
    exact Option.some.inj ((Array.getElem?_eq_getElem (by omega)).symm.trans hback)
  have row : ∀ (m : Sparse) {r}, r < st.c.unit.constPos →
      (Array.map m.row (Array.range st.c.unit.constPos)).getD r #[] = m.row r := fun m r hr => by
    simp [Array.getD_eq_getD_getElem?, hr]
  have h1 : st.c.unit.inGroups.size = 1 := hc2.2
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at hsrc
  obtain ⟨hleaf, hsrc⟩ := forIn_list_push
    (g := fun u => ((portCols st.c.unit.inGroups).zip (st.c.leavesIn.getD u #[])).toList.foldl sourceStep
      (Array.replicate (st.c.unit.inWords * 128) none))
    (P := fun u => ∀ x ∈ ((portCols st.c.unit.inGroups).zip (st.c.leavesIn.getD u #[])).toList, 0 ≤ x.2 ∧
      x.2.toNat < Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop)
    (fun u _ s t hu => by
      obtain ⟨-, hu⟩ := ite_else_throw hu
      obtain ⟨s1, hs1, hu⟩ := except_bind_ok hu
      rw [← Array.forIn_toList] at hs1
      obtain ⟨hP, rfl⟩ := forIn_list_fold (g := fun x s => sourceStep s x)
        (P := fun x => 0 ≤ x.2 ∧ x.2.toNat < Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop)
        (fun x _ s' t' hx => by
          obtain ⟨hc, hx⟩ := ite_else_throw hx
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
          rw [forIn_set (fun t => some (1 + 16 * x.2.toNat + t))] at hx
          refine ⟨?_, hc.1.1, hc.2⟩
          unfold sourceStep
          rw [ite_eq_left hc.1.1]
          exact (Except.ok.inj hx).symm)
        hs1
      exact ⟨(Except.ok.inj hu).symm, hP⟩)
    hsrc
  have hget : ∀ u < st.c.upv, src.getD u #[] =
      ((portCols st.c.unit.inGroups).zip (st.c.leavesIn.getD u #[])).toList.foldl sourceStep
        (Array.replicate (st.c.unit.inWords * 128) none) := fun u hu => by
    rw [Array.getD_eq_getD_getElem?, ← Array.getElem?_toList, hsrc]
    simp [Std.Legacy.Range.size, hu]
  have hword : (128 : ℕ) = WORD := rfl
  have hlen : sample.units.toList.length = st.n := by rw [Array.length_toList, hc1.2]
  refine { reads := { units := rfl, rows := rfl, count := hlen ▸ hn,
                      input := fun u hu r hr => ?_, port := fun u hu r hr p hs => ?_,
                      computed := fun u hu r hlo hhi => ?_ },
           group := h1, nodup := hnodup, sampled := hlen, leaves := fun u hu j hj hl => ?_, inputs := rfl,
           rows := ⟨?_, fun q hq => ?_⟩, output := ?_, returns := ?_, empty := ?_, computed := hcomp,
           v1 := fun p hp => ?_, commitments := ⟨rfl, hc3.2, hc4.2⟩ }
  · rw [← hword] at hr
    show (if r < st.c.unit.inWords * 128 then _ else _) = _
    rw [ite_eq_left hr, hget u hu, source_get C h1 hnd hu hr]
  · rw [← hword] at hr
    unfold leafSource at hs
    by_cases hm : r ∈ portBits st.c.unit.inGroups
    · rw [ite_eq_left hm] at hs
      obtain ⟨j, t, hj, ht, hjt⟩ := mem_portBits hm
      have ht16 : t < 16 := (leafPort C (leafPorts h1 ▸ hj)).2.2 ▸ ht
      rw [hjt, portOf_eq hnd hj ht, Nat.add_sub_cancel_left] at hs
      by_cases hl : 0 ≤ (st.c.leavesIn.getD u #[])[j]!
      · rw [ite_eq_left hl] at hs
        obtain rfl := Option.some.inj hs
        have hsz := leaves_size C h1 hu
        have hmem := mem_zip (portCols st.c.unit.inGroups) (st.c.leavesIn.getD u #[]) hj (by omega)
        have hx := (hleaf u (by simp [Std.Legacy.Range.size, hu]) _ hmem).2
        dsimp only at hx
        show _ ∧ _ ≤ 16 * _
        omega
      · rw [ite_eq_right hl] at hs
        cases hs
    · rw [ite_eq_right hm] at hs
      cases hs
  · rw [← hword] at hlo
    show (if r < st.c.unit.inWords * 128 then _ else _) = _
    rw [ite_eq_right (by omega)]
    rw [row _ hhi, row _ hhi]
    congr 1 <;>
    · refine List.map_congr_left fun col _ => ?_
      unfold unitPosition
      by_cases hcc : col = st.c.unit.constPos
      · rw [ite_eq_left (by simpa using hcc), ite_eq_left hcc]
      · rw [ite_eq_right (by simpa using hcc), ite_eq_right hcc]
  · have hjs : j < (portCols st.c.unit.inGroups).size := (leafPorts h1).symm ▸ hj
    have hx := (hleaf u (by simp [Std.Legacy.Range.size, hu]) _
      (mem_zip (portCols st.c.unit.inGroups) (st.c.leavesIn.getD u #[]) hjs
        (by rw [leaves_size C h1 hu]; exact hjs))).2
    refine lt_of_lt_of_le hx ?_
    rw [pop_words, Layout.inWords_eq]
    exact List.Sublist.sum_le_sum ((List.take_sublist _ _).map _) fun _ _ => Nat.zero_le _
  · show (_ ++ [_]).length = _
    rw [List.length_append, fold_rows]
    simp
    omega
  · have hq' : q < st.c.ports.size := by omega
    have hl : st.c.ports.pop.toList = st.c.ports.toList.take (st.c.ports.size - 1) := by
      rw [Array.toList_pop, List.dropLast_eq_take, Array.length_toList]
    have hget : st.c.ports.pop.toList.getD q default = st.c.ports[q]! := by
      rw [hl, getElem!_pos st.c.ports q hq']
      simp [List.getD, show q < st.c.ports.size - 1 by omega]
    have hsum : ((st.c.ports.pop.toList.take q).map (·.words)).sum = (Typed.starts st.c)[q]! := by
      rw [hl, List.take_take, Nat.min_eq_left (by omega), Layout.starts_get st.c hq']
    refine ⟨⟨st.c.ports[q]!.name,
      (List.range (16 * st.c.ports[q]!.words)).map (1 + 16 * (Typed.starts st.c)[q]! + ·)⟩, ?_, rfl⟩
    show (_ ++ [_])[q]? = _
    have hlt : q < st.c.ports.pop.toList.length := by simp; omega
    rw [fold_rows, List.nil_append, List.getElem?_append_left (by rw [List.length_map, List.length_range]; exact hlt),
      List.getElem?_map, List.getElem?_range hlt, Option.map_some, hget, hsum, Nat.zero_add]
  · have hrl : result.length = out.words := by
      rw [← hfsz, ← Array.length_toList, mapM_id_map hres, List.length_map]
    refine ⟨⟨out.name, result.flatMap fun col => (List.range 16).map (col + ·)⟩, ?_, ?_, fun w hw => ?_⟩
    · show (_ ++ [_])[_]? = _
      rw [List.getElem?_append_right (by rw [fold_rows]; simp), fold_rows]
      simp
    · show (List.flatMap _ _).length = _
      rw [hout, ← hrl]
      simp [Nat.mul_comm]
    · rw [hout] at hw
      have hwr : w < result.length := hrl ▸ hw
      have hget : found[w]? = some (some result[w]) := by
        rw [← Array.getElem?_toList, mapM_id_map hres]
        simp [hwr]
      obtain ⟨u, j, returned, hv⟩ := hfrom w _ hget
      refine ⟨u, j, returned, fun b hb => ?_⟩
      show (List.flatMap _ _)[16 * w + b]? = _
      rw [flatMap_get16 result w b hwr hb, hv]
  · exact ⟨hc0.1.1.1, by rw [hout]; exact hc4.1⟩
  · intro hupv r hr hrc hm
    rw [← hword] at hr
    rw [Std.Legacy.Range.forIn_eq_forIn_range'] at hzero
    obtain ⟨hall, -⟩ := forIn_list_fold (g := fun _ (s : PUnit) => s)
      (P := fun r => ((src.all fun source => (source.getD r none).isSome) ||
        ((Array.map st.c.unit.a.row (Array.range st.c.unit.constPos)).getD r #[]).isEmpty &&
          ((Array.map st.c.unit.b.row (Array.range st.c.unit.constPos)).getD r #[]).isEmpty) = true)
      (fun r _ s t hrt => by
        obtain ⟨hc, hrt⟩ := ite_else_throw hrt
        exact ⟨(Except.ok.inj hrt).symm, hc⟩)
      hzero
    have hthis := hall r (by simp [Std.Legacy.Range.size]; omega)
    have hsz : src.size = st.c.upv := by
      rw [← Array.length_toList, hsrc]
      simp [Std.Legacy.Range.size]
    have hfalse : (src.all fun source => (source.getD r none).isSome) = false := by
      rw [Bool.eq_false_iff]
      intro hall'
      have h0 := Array.all_eq_true_iff_forall_mem.1 hall' (src.getD 0 #[]) (by
        rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by omega), Option.getD_some]
        exact Array.getElem_mem _)
      rw [hget 0 hupv, source_get C h1 hnd hupv hr] at h0
      unfold leafSource at h0
      rw [ite_eq_right hm] at h0
      cases h0
    rw [hfalse, Bool.false_or, Bool.and_eq_true, row _ hrc, row _ hrc, Array.isEmpty_iff, Array.isEmpty_iff] at hthis
    exact hthis
  · have := Array.all_eq_true_iff_forall_mem.1 hc3.1 p (Array.mem_toList_iff.1 hp)
    exact (by simpa using this : p.v2 = false ∧ p.segs = none).1

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- What the executable accepted of one table: `Stmt.setupHidden` returned `st` at untyped, flat tags and `table`
returned `t` on it. -/
structure TableAccepted (tags : Tags) (cf pf : ByteArray) (coins : Flock.Coins)
    (tables : List (String × ByteArray)) (draw partition : Option Lean.Json) (program : Option ByteArray)
    (st : Stmt) (t : Table) : Prop where
  untyped : tags.typed = false
  flat : tags.isTmpl = false
  setup : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st
  table : table st = .ok t

namespace TableAccepted

variable {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t)
include a

theorem parse : HmRow.parse tags cf tables = .ok st.c ∧ HmOut.checkRows st.c = .ok () :=
  HiddenExec.parse_untyped a.untyped (HiddenExec.setupHidden_parseC a.flat a.setup)

theorem tmpl_none : st.c.tmpl = none :=
  parse_tmpl_none a.untyped (HiddenExec.setupHidden_parseC a.flat a.setup)

theorem g_pos : 0 < st.c.g := by
  have := (HiddenExec.flat_unitFacts a.untyped a.setup).check.g_pow2
  unfold isPow2 at this
  simp only [Bool.and_eq_true, decide_eq_true_eq] at this
  exact this.1

theorem parsed : Parsed t st :=
  have once := unit_nodup (HiddenExec.flat_layout a.untyped a.setup)
  parsed_of_table (st := st) (HiddenExec.flat_unitFacts a.untyped a.setup).check once (by
    rw [(Hidden.setupHidden_spec a.setup).m, Nat.add_sub_cancel_left, (HiddenExec.setupHidden_n a.setup).2]
    exact Integrate.fits_blocks a.g_pos) a.table

/-- The rows are word rows of the first version, sixteen bits a word. -/
theorem v1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words := fun p hp => by
  have hv := a.parsed.v1 p hp
  obtain ⟨⟨mj, typed, hrp⟩, -⟩ := Hidden.parse_rowPorts a.parse.1
  exact ⟨hv, (rowPorts_v1_bits hrp p hp hv).2⟩

/-- One unsegmented output row per output port, of whole SHA-512 blocks. -/
theorem outRowsS : Hidden.Any.OutRowsS st.c := by
  obtain ⟨hu, hr, hj⟩ := Hidden.out_rows_v1 a.parse.1 a.parse.2 fun p hp => (a.v1 p hp).1
  refine ⟨hr, fun j hj' => ⟨(hj j hj').1, Or.inl ?_⟩⟩
  have hw := (hj j hj').2
  rw [Hidden.getElem!_eq_getD']
  have hmem := getD_mem_toList (d := default) (hj j hj').1
  exact ⟨hu _ hmem, (a.v1 _ hmem).2, by omega, by omega⟩

/-- The statement has the layout the placement reads. -/
theorem layout : FlockSoundness.Layout st :=
  Hidden.hidden_layout a.untyped a.setup (Hidden.unpinned_of_v1 a.parse.2 fun p hp => (a.v1 p hp).1)

/-- The block R1CS of the statement, at its own regions. -/
noncomputable abbrev model : Model.Statement := a.layout.model (Refine.regionsOf st)

theorem inputsCopy : InputsCopy a.layout (Refine.regionsOf st) (leafSource st.c) fun g p =>
    Fin.ofNat _ (inputColumn st.c g p) :=
  FlockArgument.inputsCopy a.untyped a.flat a.setup a.outRowsS a.parsed.group
    (leavesInRows (fun p hp => (a.v1 p hp).2) a.parsed.leaves) a.parsed.empty a.layout _

/-- The executable's table, placed in the statement it was set up from. -/
noncomputable def place : Placed t a.model := FlockArgument.placed a.tmpl_none a.parsed.reads a.inputsCopy

end TableAccepted

end FlockArgument
