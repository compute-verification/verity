import Proofs.Flock.Chain.PlacedSetup
import Proofs.Flock.Soundness.Discharge.Integrate.Accepted

/-!
# What the executable's table reads, from its parse

`Reads t st (leafSource st.c)` (`Placed.lean`) for every table `t` the executable's `table` returns on a
statement `st`.

`Table.read` fills each unit's input rows by a loop over the unit's input ports and its leaves: a leaf on
row word `x` writes position `1 + 16 x + t` at bit `t` of its port (`sourceStep`), and every leaf is on one.
`fold_sources` is the loop's invariant, and `source_get` reads the finished array as `leafSource`. The unit
has one input group, so the loop's ports are all of them, and an input row outside them is empty in the
unit net (`Parsed.empty`), which `Table.read` refuses otherwise.

`placed_of_table` is `Placed` from the two accepts, `Stmt.setupHidden`'s and `table`'s, which
`TableAccepted` bundles; its rows are plain word rows of `16 · words` bits (`TableAccepted.v1`, with
`rowPorts_bits`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open FlockSoundness.Discharge.HiddenExec (leafPort port_mem)
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

/-! ## Loops in the executable's monad -/

/-- A loop that finished, each step `g`: every element has `P`, and the state is the fold of `g`. -/
theorem forIn_list_fold {α β ε : Type} {l : List α} {b v : β} {f : α → β → Except ε (ForInStep β)}
    {g : α → β → β} {P : α → Prop} (hf : ∀ a ∈ l, ∀ s t, f a s = .ok t → t = .yield (g a s) ∧ P a)
    (h : forIn l b f = .ok v) : (∀ a ∈ l, P a) ∧ v = l.foldl (fun s a => g a s) b := by
  induction l generalizing b with
  | nil =>
    rw [List.forIn_nil] at h
    cases h
    exact ⟨fun a ha => (by cases ha), rfl⟩
  | cons x l ih =>
    rw [List.forIn_cons] at h
    obtain ⟨t, ht, h⟩ := except_bind_ok h
    obtain ⟨rfl, hx⟩ := hf x List.mem_cons_self b t ht
    obtain ⟨hl, hv⟩ := ih (fun a ha => hf a (List.mem_cons_of_mem _ ha)) h
    exact ⟨fun a ha => by rcases List.mem_cons.1 ha with rfl | ha; exacts [hx, hl a ha], hv⟩

/-- A fold of steps that keep an array's size keeps it. -/
theorem foldl_size {α γ : Type} {g : α → Array γ → Array γ} (hg : ∀ a s, (g a s).size = s.size) (l : List α)
    (b : Array γ) : (l.foldl (fun s a => g a s) b).size = b.size := by
  induction l generalizing b with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih, hg]

/-- The options a list of options holds, when it holds no `none`, are as many as the list. -/
theorem mapM_id_length {α : Type} : ∀ {l : List (Option α)} {r : List α}, l.mapM id = some r → r.length = l.length
  | [], r, h => by cases h; rfl
  | none :: l, r, h => by simp [List.mapM_cons] at h
  | some a :: l, r, h => by
      rw [List.mapM_cons] at h
      rcases hl : l.mapM id with _ | r' <;> rw [hl] at h
      · cases h
      · cases h
        exact congrArg (· + 1) (mapM_id_length hl)

/-- An invariant of every step of a fold holds of the fold. -/
theorem foldl_inv {α β : Type} {g : α → β → β} (Q : β → Prop) :
    ∀ (l : List α) (b : β), Q b → (∀ a ∈ l, ∀ s, Q s → Q (g a s)) → Q (l.foldl (fun s a => g a s) b)
  | [], _, hb, _ => hb
  | a :: l, b, hb, h =>
    foldl_inv Q l (g a b) (h a List.mem_cons_self b hb) fun a' ha' => h a' (List.mem_cons_of_mem _ ha')

/-- The options a list of options holds, when it holds no `none`, are its entries. -/
theorem mapM_id_get {α : Type} : ∀ {l : List (Option α)} {r : List α}, l.mapM id = some r →
    ∀ i (h : i < r.length), l[i]? = some (some r[i])
  | [], r, h, i, hi => by cases h; cases hi
  | none :: l, r, h, i, hi => by simp [List.mapM_cons] at h
  | some a :: l, r, h, i, hi => by
      rw [List.mapM_cons] at h
      rcases hl : l.mapM id with _ | r' <;> rw [hl] at h
      · cases h
      · cases h
        cases i with
        | zero => rfl
        | succ i => exact mapM_id_get hl i (Nat.lt_of_succ_lt_succ hi)

/-- Bit `b` of word `w` of sixteen positions a column. -/
theorem flatMap_get16 : ∀ (cols : List ℕ) (w b : ℕ) (hw : w < cols.length), b < 16 →
    (cols.flatMap fun col => (List.range 16).map (col + ·))[16 * w + b]? = some (cols[w] + b)
  | [], w, b, hw, _ => by cases hw
  | c :: cols, 0, b, _, hb => by
      rw [List.flatMap_cons, List.getElem?_append_left (by simpa using hb), List.getElem?_map,
        List.getElem?_range (by omega)]
      simp
  | c :: cols, w + 1, b, hw, hb => by
      rw [List.flatMap_cons, List.getElem?_append_right (by simp; omega)]
      have e : 16 * (w + 1) + b - ((List.range 16).map (c + ·)).length = 16 * w + b := by simp; omega
      rw [e, flatMap_get16 cols w b (Nat.lt_of_succ_lt_succ hw) hb]
      rfl

/-- A check that throws where it fails passed. -/
theorem ite_else_throw {γ β : Type} {c : Prop} [Decidable c] {e : String} {f : γ → Except String β}
    {x : Except String β} {v : β} (h : (if c then x else ((throw e : Except String γ) >>= f)) = .ok v) :
    c ∧ x = .ok v := by
  by_cases hc : c
  · rw [ite_eq_left hc] at h; exact ⟨hc, h⟩
  · rw [ite_eq_right hc] at h; cases h

/-- A refusal that throws where it holds did not hold. -/
theorem ite_then_throw {γ β : Type} {c : Prop} [Decidable c] {e : String} {f : γ → Except String β}
    {x : Except String β} {v : β} (h : (if c then ((throw e : Except String γ) >>= f) else x) = .ok v) :
    ¬c ∧ x = .ok v := by
  by_cases hc : c
  · rw [ite_eq_left hc] at h; cases h
  · rw [ite_eq_right hc] at h; exact ⟨hc, h⟩

/-- Writing a run of `n` cells from `c`: the cells in the array hold the run, the others what they held. -/
theorem fold_set {α : Type} (v : ℕ → α) (c n : ℕ) (s : Array α) :
    ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s).size = s.size ∧
    ∀ r, ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s)[r]? =
      if c ≤ r ∧ r < c + n ∧ r < s.size then some (v (r - c)) else s[r]? := by
  induction n with
  | zero => exact ⟨rfl, fun r => by rw [ite_eq_right (by omega)]; rfl⟩
  | succ n ih =>
    obtain ⟨h1, h2⟩ := ih
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Array.set!_eq_setIfInBounds]
    refine ⟨by rw [Array.size_setIfInBounds, h1], fun r => ?_⟩
    by_cases hr : c + n = r
    · subst hr
      rw [Array.getElem?_setIfInBounds_self, h1]
      by_cases hs : c + n < s.size
      · rw [ite_eq_left hs, ite_eq_left ⟨by omega, by omega, hs⟩, Nat.add_sub_cancel_left]
      · rw [ite_eq_right hs, ite_eq_right (by omega), Array.getElem?_eq_none (by omega)]
    · rw [Array.getElem?_setIfInBounds_ne hr, h2]
      by_cases hc : c ≤ r ∧ r < c + n ∧ r < s.size
      · rw [ite_eq_left hc, ite_eq_left ⟨hc.1, by omega, hc.2.2⟩]
      · rw [ite_eq_right hc, ite_eq_right (by omega)]

/-- The loop that writes a run of cells is the fold that writes them. -/
theorem forIn_set {α : Type} (v : ℕ → α) (c n : ℕ) (s : Array α) :
    forIn (m := Except String) [:n] s (fun t s => pure (ForInStep.yield (s.set! (c + t) (v t)))) =
      .ok ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl]
  simp [Std.Legacy.Range.size, List.range_eq_range']
  rfl

/-- The pair of two arrays' entries at an index of both is in their zip. -/
theorem mem_zip {α β : Type} [Inhabited α] [Inhabited β] (xs : Array α) (ys : Array β) {j : ℕ} (hx : j < xs.size)
    (hy : j < ys.size) : (xs[j]!, ys[j]!) ∈ (xs.zip ys).toList := by
  have hlen : j < (xs.zip ys).toList.length := by simp; omega
  have := List.getElem_mem hlen
  simpa [getElem!_pos xs j hx, getElem!_pos ys j hy] using this

/-! ## The source loop -/

/-- **One leaf's step of the executable's source loop**: a leaf on row word `x` writes position
`1 + 16 x + t` at bit `t` of its port, and a zero leaf nothing. -/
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

/-- **The source loop's invariant.** After the first `k` ports, bit `t` of port `p` holds its leaf's
position where `p < k` and the leaf is on a row word, and every other cell nothing. -/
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

/-- **The finished source loop holds `leafSource`**: the unit's input row `r` reads its leaf's position. -/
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

/-- **What a table the executable parses holds of its statement**: what it reads of the circuit (`Reads`),
a unit with one input group, distinct instances, one per instance of the statement, leaves that are row
words, as many input positions as the bits of the rows before the last, and no free input bit. -/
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
    ∀ w < st.c.ports[st.c.ports.size - 1]!.words, ∃ u j, u < st.c.upv ∧
      j < (portCols st.c.unit.outGroups).size ∧ j < (st.c.leavesOut.getD u #[]).size ∧
      (portCols st.c.unit.outGroups)[j]!.2 = 16 ∧ (st.c.leavesOut.getD u #[])[j]! = w ∧
      (portCols st.c.unit.outGroups)[j]!.1 + 16 ≤ st.c.unit.constPos ∧
      ∀ b < 16, r.gates[16 * w + b]? =
        some (1 + t.wiring.inputs + u * t.wiring.rows + (portCols st.c.unit.outGroups)[j]!.1 + b)
  /-- the unit returns the outputs, one output port -/
  returns : st.c.outNet = st.c.unitNet ∧
    st.c.outPorts = #[(st.c.ports[st.c.ports.size - 1]!.name, st.c.ports[st.c.ports.size - 1]!.words)]
  /-- no input bit of a unit is free -/
  empty : PaddingEmpty st.c
  /-- every row is a plain word row -/
  v1 : ∀ p ∈ st.c.ports.toList, p.v2 = false
  /-- the commitments are the public file's digests, a row's own, one per port of each instance -/
  commitments : t.commitments = st.pub.digests.toList ∧ st.pub.tables = none ∧
    st.pub.digests.size = st.n * st.c.ports.size

/-- **The executable's `table`, read back.** -/
theorem parsed_of_table {st : Stmt} (C : CheckFacts st.c) (hnd : (portBits st.c.unit.inGroups).Nodup)
    (hn : st.n ≤ st.c.g * 2 ^ (st.m - st.c.kLog)) {t : Table} (h : table st = .ok t) : Parsed t st := by
  have hnodup := Verity.Flock.Argument.table_nodup h
  replace h : Table.read st = .ok t := by
    unfold table at h
    obtain ⟨r, hr, h⟩ := except_bind_ok h
    split at h
    · cases h; exact hr
    · cases h
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, -, h⟩ := except_bind_ok h
  obtain ⟨sample, -, h⟩ := except_bind_ok h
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
  -- every word the loop found is a returned word of a unit, below the unit's constant
  let Q : Array (Option ℕ) → Prop := fun s => ∀ w v, s[w]? = some (some v) → ∃ u j, u < st.c.upv ∧
      j < (portCols st.c.unit.outGroups).size ∧ j < (st.c.leavesOut.getD u #[]).size ∧
      (portCols st.c.unit.outGroups)[j]!.2 = 16 ∧ (st.c.leavesOut.getD u #[])[j]! = w ∧
      (portCols st.c.unit.outGroups)[j]!.1 + 16 ≤ st.c.unit.constPos ∧
      v = 1 + 16 * Array.foldl (fun x1 x2 => x1 + x2.words) 0 st.c.ports.pop + u * st.c.unit.constPos +
        (portCols st.c.unit.outGroups)[j]!.1
  have hfrom : Q found := by
    rw [hfold]
    refine foldl_inv Q _ _ ?_ fun u hu s hs => foldl_inv Q _ _ hs fun x hx s' hs' => ?_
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
          exact ⟨u, j, hul, hj'.1, hj'.2, hx1 ▸ hcx.1.1.1, hx2.symm.trans hwx, hx1 ▸ hcx.2, by rw [hx1]⟩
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
  have h1 : st.c.unit.inGroups.size = 1 := hc2.2
  -- the source loop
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
           rows := ⟨?_, fun q hq => ?_⟩, output := ?_, returns := ?_, empty := ?_, v1 := fun p hp => ?_, commitments := ⟨rfl, hc3.2, hc4.2⟩ }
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
    have ha : (Array.map st.c.unit.a.row (Array.range st.c.unit.constPos)).getD r #[] = st.c.unit.a.row r := by
      simp [Array.getD_eq_getD_getElem?, hhi]
    have hb : (Array.map st.c.unit.b.row (Array.range st.c.unit.constPos)).getD r #[] = st.c.unit.b.row r := by
      simp [Array.getD_eq_getD_getElem?, hhi]
    rw [ha, hb]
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
  · have hout : st.c.ports[st.c.ports.size - 1]! = out := by
      rw [Array.back?_eq_getElem?] at hback
      rw [getElem!_pos st.c.ports _ (by omega)]
      exact Option.some.inj ((Array.getElem?_eq_getElem (by omega)).symm.trans hback)
    have hrl : result.length = out.words := by rw [mapM_id_length hres, Array.length_toList, hfsz]
    refine ⟨⟨out.name, result.flatMap fun col => (List.range 16).map (col + ·)⟩, ?_, ?_, fun w hw => ?_⟩
    · show (_ ++ [_])[_]? = _
      rw [List.getElem?_append_right (by rw [fold_rows]; simp), fold_rows]
      simp
    · show (List.flatMap _ _).length = _
      rw [hout, ← hrl]
      simp [Nat.mul_comm]
    · rw [hout] at hw
      have hwr : w < result.length := hrl ▸ hw
      have hget := mapM_id_get hres w hwr
      rw [Array.getElem?_toList] at hget
      obtain ⟨u, j, hu, hj1, hj2, h16, hleaf, hcp, hv⟩ := hfrom w _ hget
      refine ⟨u, j, hu, hj1, hj2, h16, hleaf, hcp, fun b hb => ?_⟩
      show (List.flatMap _ _)[16 * w + b]? = _
      rw [flatMap_get16 result w b hwr hb, hv]
  · have hout : st.c.ports[st.c.ports.size - 1]! = out := by
      rw [Array.back?_eq_getElem?] at hback
      rw [getElem!_pos st.c.ports _ (by omega)]
      exact Option.some.inj ((Array.getElem?_eq_getElem (by omega)).symm.trans hback)
    exact ⟨hc0.1.1.1, by rw [hout]; exact hc4.1⟩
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
    have ha : (Array.map st.c.unit.a.row (Array.range st.c.unit.constPos)).getD r #[] = st.c.unit.a.row r := by
      simp [Array.getD_eq_getD_getElem?, hrc]
    have hb : (Array.map st.c.unit.b.row (Array.range st.c.unit.constPos)).getD r #[] = st.c.unit.b.row r := by
      simp [Array.getD_eq_getD_getElem?, hrc]
    rw [hfalse, Bool.false_or, Bool.and_eq_true, ha, hb, Array.isEmpty_iff, Array.isEmpty_iff] at hthis
    exact hthis
  · have := Array.all_eq_true_iff_forall_mem.1 hc3.1 p (Array.mem_toList_iff.1 hp)
    exact (by simpa using this : p.v2 = false ∧ p.segs = none).1

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **Word rows' output rows are the rows the hidden statement's lemmas cover**: one unsegmented row per
output port, of whole SHA-512 blocks. -/
theorem outRowsS (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words) :
    Hidden.Any.OutRowsS st.c := by
  obtain ⟨hparse, hcheck⟩ := HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)
  obtain ⟨hu, hr, hj⟩ := Hidden.out_rows_v1 hparse hcheck fun p hp => (hv1 p hp).1
  refine ⟨hr, fun j hj' => ⟨(hj j hj').1, Or.inl ?_⟩⟩
  have hw := (hj j hj').2
  rw [Hidden.getElem!_eq_getD']
  have hmem := getD_mem_toList (d := default) (hj j hj').1
  exact ⟨hu _ hmem, (hv1 _ hmem).2, by omega, by omega⟩

/-- **The table the executable parses of an accepted statement**, with the statement's nonempty block. -/
theorem parsed_of_setupHidden (ht : tags.typed = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    {t : Table} (htab : table st = .ok t) : 0 < st.c.g ∧ Parsed t st := by
  have C : CheckFacts st.c := (HiddenExec.flat_unitFacts ht h).check
  have hg : 0 < st.c.g := by
    have := C.g_pow2
    unfold isPow2 at this
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    exact this.1
  have hn : st.n ≤ st.c.g * 2 ^ (st.m - st.c.kLog) := by
    rw [(Hidden.setupHidden_spec h).m, Nat.add_sub_cancel_left, (HiddenExec.setupHidden_n h).2]
    exact Integrate.fits_blocks hg
  have Lf := HiddenExec.flat_layout ht h
  have hnd := unit_nodup Lf
  exact ⟨hg, parsed_of_table C hnd hn htab⟩

/-- **The executable's table is placed in the statement it was set up from**: `table` returned `t` on the
statement `st` that `Stmt.setupHidden` returned at untyped, flat tags, for word rows (`hv1`). -/
noncomputable def placed_of_table (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words)
    (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog))) {t : Table}
    (htab : table st = .ok t) : Placed t (L.model regs) :=
  have hp := (parsed_of_setupHidden ht h htab).2
  placed_of_setupHidden ht hi h (outRowsS ht hi h hv1) hp.group
    (leavesInRows (fun p hp => (hv1 p hp).2) hp.leaves) hp.empty L regs hp.reads

/-- **The accepted statement has the layout the placement reads**, for word rows. -/
theorem layout_of_setupHidden (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words) :
    FlockSoundness.Layout st :=
  Hidden.hidden_layout ht h (Hidden.unpinned_of_v1
    (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).2 fun p hp => (hv1 p hp).1)

/-- **A plain row holds sixteen bits a word**: `HmRow.rowPorts` builds a `sha512/row/v1` port with no
length of its own. -/
theorem rowPorts_bits {mj : Lean.Json} {typed : Bool} {ports : Array Port}
    (h : HmRow.rowPorts mj typed = .ok ports) : ∀ p ∈ ports.toList, p.v2 = false → p.bits = 16 * p.words := by
  unfold HmRow.rowPorts at h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) v2 one at h
  obtain ⟨s, -, h⟩ := except_bind_ok h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) jp0 at h
  replace h := ite_throw_ok h
  simp (config := { zeta := false }) only [jp0] at h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) jp1 at h
  replace h := ite_throw_ok h
  simp (config := { zeta := false }) only [jp1] at h
  obtain ⟨listedPorts, -, h⟩ := except_bind_ok h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) jp2 at h
  obtain ⟨lengths, h⟩ : ∃ l, jp2 l = .ok ports := by
    split at h
    · obtain ⟨s, -, h⟩ := except_bind_ok h
      extract_lets (config := { underBinder := false, onlyGivenNames := true }) jpv at h
      replace h := ite_throw_ok h
      simp (config := { zeta := false }) only [jpv] at h
      obtain ⟨l, -, h⟩ := except_bind_ok h
      exact ⟨l, h⟩
    · exact ⟨_, h⟩
  simp (config := { zeta := false }) only [jp2] at h
  obtain ⟨ports', hmap, h⟩ := except_bind_ok h
  obtain ⟨listed, -, h⟩ := except_bind_ok h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) bad jp3 at h
  replace h := ite_throw_ok h
  simp (config := { zeta := false }) only [jp3] at h
  obtain ⟨u, -, h⟩ := except_bind_ok h
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) jp4 at h
  replace h := ite_throw_ok h
  simp (config := { zeta := false }) only [jp4] at h
  cases h
  intro p hp hv
  obtain ⟨i, -, hf⟩ := array_mapM_ok hmap p hp
  obtain ⟨a, -, hf⟩ := except_bind_ok hf
  extract_lets (config := { underBinder := false, onlyGivenNames := true }) jpa at hf
  replace hf := ite_throw_ok hf
  simp (config := { zeta := false }) only [jpa] at hf
  obtain ⟨name, -, hf⟩ := except_bind_ok hf
  obtain ⟨words, -, hf⟩ := except_bind_ok hf
  obtain ⟨comps, -, hf⟩ := except_bind_ok hf
  split at hf
  · extract_lets (config := { underBinder := false, onlyGivenNames := true }) jpn at hf
    obtain ⟨-, hf⟩ := ite_then_throw hf
    simp (config := { zeta := false }) only [jpn] at hf
    cases hf
    rfl
  · extract_lets (config := { underBinder := false, onlyGivenNames := true }) want jpw at hf
    replace hf := ite_throw_ok hf
    simp (config := { zeta := false }) only [jpw] at hf
    cases hf
    cases hv

/-- **What the executable accepted of one table**: `Stmt.setupHidden` returned `st` at untyped, flat tags
and `table` returned `t` on it. -/
structure TableAccepted (tags : Tags) (cf pf : ByteArray) (coins : Flock.Coins)
    (tables : List (String × ByteArray)) (draw partition : Option Lean.Json) (program : Option ByteArray)
    (st : Stmt) (t : Table) : Prop where
  untyped : tags.typed = false
  flat : tags.isTmpl = false
  setup : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st
  table : table st = .ok t

/-- **The rows of an accepted table are plain word rows**, sixteen bits a word. -/
theorem TableAccepted.v1 {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t) :
    ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words := fun p hp => by
  have hv := (parsed_of_setupHidden a.untyped a.setup a.table).2.v1 p hp
  obtain ⟨⟨mj, typed, hrp⟩, -⟩ := Hidden.parse_rowPorts
    (HiddenExec.parse_untyped a.untyped (HiddenExec.setupHidden_parseC a.flat a.setup)).1
  exact ⟨hv, rowPorts_bits hrp p hp hv⟩

end FlockChain
