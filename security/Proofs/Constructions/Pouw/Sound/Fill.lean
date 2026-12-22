module

public import Proofs.Constructions.Pouw.Relation
public import Proofs.Constructions.Pouw.Sound.Epsilon
public import Proofs.Core.QSort
public import Proofs.Properties.Poub.Remote.Sort
public import Proofs.Properties.Pous.MemoryAttester.Sort

/-!
# PoUW, the published credit takes off the worst case

`creditAtAssumption` subtracts the most multiply-accumulates that ε of the ticket weight can hold, filled greedily from the
records with the most work a ticket. So whatever tiles hold at most ε of the tickets, the published number is at most
the work of the others (`credited_le`).
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus _root_.Pouw.PearlPlus.Sample

/-! ## The greedy fill -/

/-- One step of the fill: take what the budget allows of an entry of ratio `e.1` and weight `e.2`. -/
def fillStep (s : ℚ × ℚ) (e : ℚ × ℚ) : ℚ × ℚ := (s.1 - min s.1 e.2, s.2 + min s.1 e.2 * e.1)

/-- The fill, from a budget and a total, beats any other choice `y` within the weights, up to `y`'s excess over the
budget at the best ratio left. -/
theorem fill_ge {ι : Type} (e : ι → ℚ × ℚ) (y : ι → ℚ) :
    ∀ (l : List ι) (b a top : ℚ), l.Pairwise (fun i j => (e j).1 ≤ (e i).1) → (∀ i ∈ l, 0 ≤ (e i).1 ∧ (e i).1 ≤ top) →
      (∀ i ∈ l, 0 ≤ y i ∧ y i ≤ (e i).2) → 0 ≤ b →
      a + (l.map fun i => y i * (e i).1).sum ≤
        ((l.map e).foldl fillStep (b, a)).2 + top * max ((l.map y).sum - b) 0
  | [], b, a, top, _, _, _, hb => by simp [hb]
  | i :: l, b, a, top, hs, hr, hy, hb => by
    rw [List.pairwise_cons] at hs
    obtain ⟨h0, htop⟩ := hr i List.mem_cons_self
    obtain ⟨hy0, hyw⟩ := hy i List.mem_cons_self
    have ih := fill_ge e y l (b - min b (e i).2) (a + min b (e i).2 * (e i).1) (e i).1 hs.2
      (fun j hj => ⟨(hr j (List.mem_cons_of_mem _ hj)).1, hs.1 j hj⟩) (fun j hj => hy j (List.mem_cons_of_mem _ hj))
      (sub_nonneg.2 (min_le_left _ _))
    simp only [List.map_cons, List.sum_cons, List.foldl_cons]
    have hsum : 0 ≤ (l.map y).sum := List.sum_nonneg (by
      simp only [List.mem_map]; rintro _ ⟨j, hj, rfl⟩; exact (hy j (List.mem_cons_of_mem _ hj)).1)
    set Y := (l.map y).sum
    set Z := (l.map fun i => y i * (e i).1).sum
    change _ ≤ ((l.map e).foldl fillStep (b - min b (e i).2, a + min b (e i).2 * (e i).1)).2 + _
    generalize ((l.map e).foldl fillStep (b - min b (e i).2, a + min b (e i).2 * (e i).1)).2 = G at ih ⊢
    have hX : (e i).1 * (y i + Y - b) ≤ top * max (y i + Y - b) 0 :=
      (mul_le_mul_of_nonneg_left (le_max_left _ 0) h0).trans (mul_le_mul_of_nonneg_right htop (le_max_right _ _))
    have hX0 : 0 ≤ top * max (y i + Y - b) 0 := mul_nonneg (h0.trans htop) (le_max_right _ _)
    rcases le_total b (e i).2 with h | h
    · rw [min_eq_left h, sub_self, sub_zero, max_eq_left hsum] at ih
      linarith
    · rw [min_eq_right h] at ih
      have h1 := mul_le_mul_of_nonneg_right hyw h0
      rcases le_total (Y - (b - (e i).2)) 0 with h2 | h2
      · rw [max_eq_right h2, mul_zero] at ih
        linarith
      · rw [max_eq_left h2] at ih
        linarith

/-- Sorting entries by falling ratio, in terms of their positions. -/
theorem sorted_positions (units : Array (ℚ × ℚ)) : ∃ l : List (Fin units.size), l.Perm (List.finRange units.size) ∧
    (units.qsort fun a b => b.1 < a.1).toList = l.map (fun i => units[i]) ∧
      l.Pairwise fun i j => (units[j]).1 ≤ (units[i]).1 := by
  classical
  let rank : Fin units.size → ℕ := fun i => (Finset.univ.filter fun j : Fin units.size => (units[i]).1 < (units[j]).1).card
  have hrank : ∀ i j, rank i < rank j ↔ (units[j]).1 < (units[i]).1 := fun i j => by
    constructor
    · intro h
      by_contra hn
      exact absurd h (not_lt.2 (Finset.card_le_card fun k hk => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
        exact lt_of_le_of_lt (not_lt.1 hn) hk))
    · intro h
      refine Finset.card_lt_card ⟨fun k hk => ?_, fun hs => ?_⟩
      · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
        exact h.trans hk
      · have := hs (Finset.mem_filter.2 ⟨Finset.mem_univ i, h⟩)
        simp at this
  have hu : units = (List.finRange units.size).toArray.map fun i => units[i] := by
    apply Array.toList_inj.1
    simp [← List.ofFn_eq_map]
  have hq := MemoryAttester.Properties.SecurityProofs.Sort.qsort_map (fun i : Fin units.size => units[i])
    (fun a b => decide (b.1 < a.1)) (List.finRange units.size).toArray
  rw [← hu] at hq
  have hlt : (fun x y : Fin units.size => decide ((units[y]).1 < (units[x]).1)) = fun x y => decide (rank x < rank y) := by
    funext x y
    exact decide_eq_decide.2 (hrank x y).symm
  refine ⟨((List.finRange units.size).toArray.qsort fun x y => decide (rank x < rank y)).toList, ?_, ?_, ?_⟩
  · exact Properties.Poub.qsort_toList_perm _ _
  · rw [hq, Array.toList_map, hlt]
  · exact (Verity.QSort.ByKey.qsort_sorted rank _).imp fun h => not_lt.1 fun h' => absurd ((hrank _ _).2 h') (not_lt.2 h)

/-! ## The credit's loops -/

/-- An invariant over the elements a loop went through, its every step yielding on. -/
theorem list_inv {α σ : Type} (I : List α → σ → Prop) (f : α → σ → Id (ForInStep σ))
    (hf : ∀ L a s, I L s → ∃ s', f a s = .yield s' ∧ I (L ++ [a]) s') :
    ∀ (l L : List α) (s : σ), I L s → I (L ++ l) (forIn (m := Id) l s f)
  | [], L, s, h => by rw [List.append_nil]; exact h
  | a :: l, L, s, h => by
    obtain ⟨s', hs, h'⟩ := hf L a s h
    rw [List.forIn_cons, hs, List.append_cons]
    exact list_inv I f hf l (L ++ [a]) s' h'

theorem list_inv_eq {α σ : Type} {f : α → σ → Id (ForInStep σ)} {l : List α} {s st : σ}
    (h : forIn (m := Id) l s f = st) (I : List α → σ → Prop) (h0 : I [] s)
    (hf : ∀ L a s, I L s → ∃ s', f a s = .yield s' ∧ I (L ++ [a]) s') : I l st :=
  h ▸ list_inv I f hf l [] s h0

/-- A tile's credited cells, and its record's tickets a cell. -/
def area (c : Cell) : ℕ := (c.r.credited c.rows c.cols).1.length * (c.r.credited c.rows c.cols).2.length

def tick (r : UnitRecord) : ℚ := (wref 1 r.kKept r.matmul.n : ℚ) / r.matmul.n

/-- The run's tiles, one record's at a time. -/
def blocks (passes : List Pass) : List (UnitRecord × List Cell) :=
  passes.zipIdx.flatMap fun (p, i) => p.records.zipIdx.map fun (r, pos) =>
    (r, (p.scheme.tiles r.matmul.m r.matmul.n).zipIdx.map fun ((rows, cols), x) => ⟨i, p, pos, r, x, rows, cols⟩)

/-- A record's credited cells. -/
def total (b : UnitRecord × List Cell) : ℕ := (b.2.map area).sum

/-- The records whose tiles credit a cell, each an entry of the fill. -/
def units (passes : List Pass) : List (UnitRecord × List Cell) := (blocks passes).filter fun b => total b != 0

def entry (b : UnitRecord × List Cell) : ℚ × ℚ := (b.1.kKept / tick b.1, total b * tick b.1)

theorem cells_eq (passes : List Pass) : cells passes = (blocks passes).flatMap (·.2) := by
  simp only [cells, blocks, List.flatMap_assoc, List.flatMap_map]

/-- Each record with its credited cells, as `creditAtAssumption` counts them. -/
def counts (passes : List Pass) : List (UnitRecord × ℕ) := passes.flatMap fun p => p.records.map fun r =>
  (r, ((p.scheme.tiles r.matmul.m r.matmul.n).map fun (rows, cols) =>
    (r.credited rows cols).1.length * (r.credited rows cols).2.length).sum)

theorem blocks_counts (passes : List Pass) : (blocks passes).map (fun b => (b.1, total b)) = counts passes := by
  have h : ∀ {α β : Type} (l : List α) (F : α → β), (l.zipIdx.map fun q => F q.1) = l.map F := fun l F => by
    apply List.ext_getElem <;> simp
  have h' : ∀ {α β : Type} (l : List α) (F : α → List β), (l.zipIdx.flatMap fun q => F q.1) = l.flatMap F := fun l F => by
    rw [List.flatMap_def, h, ← List.flatMap_def]
  simp only [blocks, counts, List.map_flatMap, List.map_map]
  rw [← h' passes]
  refine List.flatMap_congr fun q _ => ?_
  rw [← h q.1.records]
  refine List.map_congr_left fun q' _ => ?_
  simp only [Function.comp, total, List.map_map]
  rw [← h (q.1.scheme.tiles q'.1.matmul.m q'.1.matmul.n)]
  rfl

/-- `creditAtAssumption` in one formula: its macs, and its fill of the entries from ε of their weight. -/
theorem credited_eq (passes : List Pass) (t x : ℕ) (δ : ℚ) : ∃ l : List (UnitRecord × List Cell),
    l.Perm (units passes) ∧ l.Pairwise (fun a b => (entry b).1 ≤ (entry a).1) ∧
    (creditAtAssumption passes t x δ).credited = ((1 - 1 / 400) * max (((units passes).map fun b => (total b * b.1.kKept : ℚ)).sum -
      ((l.map entry).foldl fillStep (epsilon t x δ * ((units passes).map fun b => (entry b).2).sum, 0)).2) 0).floor.toNat := by
  unfold creditAtAssumption
  dsimp only
  simp only [Id.run, bind, pure]
  generalize hst : forIn (m := Id) passes _ _ = st
  have hu : ∀ {β : Type} (F : UnitRecord × ℕ → β), (units passes).map (fun b => F (b.1, total b)) =
      ((counts passes).filter fun e => e.2 != 0).map F := fun F => by
    rw [← blocks_counts, List.filter_map, List.map_map]
    rfl
  have hinv : st.1 = (((counts passes).filter fun e => e.2 != 0).map fun e => e.2 * e.1.kKept).sum ∧
      st.2.2.toList = ((counts passes).filter fun e => e.2 != 0).map
        fun e => ((e.1.kKept : ℚ) / tick e.1, (e.2 : ℚ) * tick e.1) := by
    refine list_inv_eq (σ := ℕ × ℕ × Array (ℚ × ℚ)) hst
      (fun L s => s.1 = (((counts L).filter fun e => e.2 != 0).map fun e => e.2 * e.1.kKept).sum ∧
        s.2.2.toList = ((counts L).filter fun e => e.2 != 0).map
          fun e => ((e.1.kKept : ℚ) / tick e.1, (e.2 : ℚ) * tick e.1)) (by simp [counts]) ?_
    intro L p s hs
    refine ⟨_, rfl, ?_⟩
    have hc : counts (L ++ [p]) = counts L ++ counts [p] := by simp [counts]
    rw [hc]
    generalize hsr : forIn (m := Id) p.records _ _ = sr
    refine list_inv_eq (σ := ℕ × ℕ × Array (ℚ × ℚ)) hsr
      (fun R s => s.1 = (((counts L ++ counts [{ p with records := R }]).filter fun e => e.2 != 0).map
          fun e => e.2 * e.1.kKept).sum ∧
        s.2.2.toList = ((counts L ++ counts [{ p with records := R }]).filter fun e => e.2 != 0).map
          fun e => ((e.1.kKept : ℚ) / tick e.1, (e.2 : ℚ) * tick e.1)) (by simpa [counts] using hs) ?_
    clear hst hsr
    · rintro R r s ⟨h1, h2⟩
      have hc : counts [{ p with records := R ++ [r] }] = counts [{ p with records := R }] ++
          [(r, ((p.scheme.tiles r.matmul.m r.matmul.n).map fun (rows, cols) =>
            (r.credited rows cols).1.length * (r.credited rows cols).2.length).sum)] := by simp [counts]
      rw [hc, ← List.append_assoc]
      split
      · rename_i hne
        refine ⟨_, rfl, ?_⟩
        rw [← List.sum_eq_foldl] at hne ⊢
        rw [List.filter_append, List.filter_singleton, hne]
        dsimp only
        rw [Array.toList_push, h1, h2]
        simp [Rat.mkRat_eq_div, tick, Nat.add_assoc]
      · rename_i hne
        refine ⟨_, rfl, ?_⟩
        rw [← List.sum_eq_foldl] at hne
        rw [List.filter_append, List.filter_singleton, Bool.eq_false_iff.2 hne, Bool.cond_false, List.append_nil]
        exact ⟨h1, h2⟩
  clear hst
  obtain ⟨h1, h2⟩ := hinv
  rw [← hu fun e => e.2 * e.1.kKept] at h1
  rw [← hu fun e => ((e.1.kKept : ℚ) / tick e.1, (e.2 : ℚ) * tick e.1)] at h2
  change st.2.2.toList = (units passes).map entry at h2
  obtain ⟨l, hl, hsort, hpair⟩ := sorted_positions st.2.2
  have hlen : st.2.2.size = (units passes).length := by rw [← Array.length_toList, h2, List.length_map]
  have he : ∀ i : Fin st.2.2.size, st.2.2[i] = entry ((units passes)[i.1]'(hlen ▸ i.2)) := fun i => by
    rw [Fin.getElem_fin, ← Array.getElem_toList]
    simp only [h2, List.getElem_map]
  refine ⟨l.map fun i => (units passes)[i.1]'(hlen ▸ i.2), ?_, ?_, ?_⟩
  · refine (hl.map _).trans (List.Perm.of_eq ?_)
    apply List.ext_getElem <;> simp [hlen]
  · rw [List.pairwise_map]
    exact hpair.imp fun h => by rwa [he, he] at h
  · simp only [Array.forIn_toList.symm]
    rw [hsort]
    generalize hf : forIn (m := Id) (l.map _) _ _ = sf
    have hsf := list_inv_eq (σ := ℚ × ℚ) hf
      (fun L s => s = L.foldl fillStep (epsilon t x δ * ((units passes).map fun b => (entry b).2).sum, 0))
      (by rw [← Array.foldl_toList, h2, List.foldl_map, ← List.foldl_map (f := fun b => (entry b).2) (g := (· + ·)),
        ← List.sum_eq_foldl]; rfl)
      (fun L a s hs => ⟨_, rfl, by rw [List.foldl_append, ← hs]; rfl⟩)
    rw [hsf, h1, List.map_map, show (l.map fun i => st.2.2[i]) = l.map (entry ∘ fun i => (units passes)[i.1]'(hlen ▸ i.2))
      from List.map_congr_left fun i _ => he i]
    rw [show mkRat (Rule.INERT_BOUND_NUM : ℤ) Rule.INERT_BOUND_DEN = 1 / 400 by
      rw [Rat.mkRat_eq_div]; norm_num [Rule.INERT_BOUND_NUM, Rule.INERT_BOUND_DEN]]
    congr 6
    push_cast [List.map_map, Function.comp_def]
    rfl

/-- **The published number is at most the other tiles' work**: whatever tiles hold at most ε of the tickets' weight. -/
theorem credited_le (passes : List Pass) (t x : ℕ) (δ : ℚ) (bad : Cell → Prop) [DecidablePred bad]
    (hn : ∀ c ∈ cells passes, 0 < c.r.matmul.n)
    (hbad : (((cells passes).filter fun c => bad c).map fun c => tileWeight c.r c.rows c.cols).sum ≤
      epsilon t x δ * ((cells passes).map fun c => tileWeight c.r c.rows c.cols).sum) :
    ((creditAtAssumption passes t x δ).credited : ℚ) ≤
      (1 - share) * (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum := by
  rw [share_eq]
  have hmem : ∀ b ∈ units passes, 0 ≤ tick b.1 ∧ (0 < b.1.kKept → 0 < tick b.1) ∧ ∀ c ∈ b.2, c.r = b.1 := by
    intro b hb
    obtain ⟨hb, h0⟩ := List.mem_filter.1 hb
    have hn' : 0 < b.1.matmul.n := by
      cases hc : b.2 with
      | nil => simp [total, hc] at h0
      | cons c l =>
        have hcb : c ∈ b.2 := by rw [hc]; exact List.mem_cons_self
        have h := hn c (by rw [cells_eq]; exact List.mem_flatMap.2 ⟨b, hb, hcb⟩)
        obtain ⟨⟨p, i⟩, -, hb⟩ := List.mem_flatMap.1 hb
        obtain ⟨⟨r, pos⟩, -, rfl⟩ := List.mem_map.1 hb
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hcb
        exact h
    obtain ⟨⟨p, i⟩, -, hb⟩ := List.mem_flatMap.1 hb
    obtain ⟨⟨r, pos⟩, -, rfl⟩ := List.mem_map.1 hb
    refine ⟨div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _), fun hk => div_pos ?_ (by exact_mod_cast hn'), ?_⟩
    · have : 0 < wref 1 r.kKept r.matmul.n := by
        unfold wref
        have h1 : 0 < 1 * r.kKept * R := by unfold R; have : 0 < r.kKept := hk; omega
        omega
      exact_mod_cast this
    · intro c hc
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hc
      rfl
  have hsum : ∀ F : Cell → ℚ, (∀ c, area c = 0 → F c = 0) →
      ((cells passes).map F).sum = ((units passes).map fun b => (b.2.map F).sum).sum := by
    intro F hF
    rw [cells_eq]
    unfold units
    induction blocks passes with
    | nil => rfl
    | cons b B ih =>
      rw [List.filter_cons, List.flatMap_cons, List.map_append, List.sum_append, ih]
      split_ifs with h
      · rw [List.map_cons, List.sum_cons]
      · have h0 : total b = 0 := by simpa using h
        rw [List.sum_eq_zero fun v hv => ?_, zero_add]
        obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hv
        exact hF c (List.sum_eq_zero_iff.1 h0 _ (List.mem_map_of_mem hc))
  have hite : ∀ (q : Cell → Prop) [DecidablePred q] (F : Cell → ℚ),
      (((cells passes).filter fun c => q c).map F).sum = ((cells passes).map fun c => if q c then F c else 0).sum :=
    fun q _ F => by
      induction cells passes with
      | nil => rfl
      | cons c C ih => rw [List.filter_cons]; by_cases h : q c <;> simp [h, ih]
  let y : UnitRecord × List Cell → ℚ := fun b => (b.2.map fun c => if bad c then (area c : ℚ) else 0).sum * tick b.1
  have htw : ∀ c : Cell, tileWeight c.r c.rows c.cols = area c * tick c.r := fun c => by
    unfold tileWeight area tick; push_cast; ring
  have hratio : ∀ b ∈ units passes, tick b.1 * (entry b).1 = b.1.kKept := fun b hb => by
    rcases Nat.eq_zero_or_pos b.1.kKept with h | h
    · simp [entry, h]
    · exact mul_div_cancel₀ _ ((hmem b hb).2.1 h).ne'
  have htot : ∀ b, (total b : ℚ) = (b.2.map fun c => (area c : ℚ)).sum := fun b => by
    unfold total; rw [Nat.cast_list_sum, List.map_map]; rfl
  have hall : ((cells passes).map fun c => tileWeight c.r c.rows c.cols).sum = ((units passes).map fun b => (entry b).2).sum := by
    rw [hsum _ fun c hc => by rw [htw, hc]; simp]
    refine congrArg _ (List.map_congr_left fun b hb => ?_)
    rw [entry, htot, ← List.sum_map_mul_right]
    exact congrArg _ (List.map_congr_left fun c hc => by rw [htw, (hmem b hb).2.2 c hc])
  have hy : (((cells passes).filter fun c => bad c).map fun c => tileWeight c.r c.rows c.cols).sum =
      ((units passes).map y).sum := by
    rw [hite, hsum _ fun c hc => by rw [htw, hc]; simp]
    refine congrArg _ (List.map_congr_left fun b hb => ?_)
    simp only [y]
    rw [← List.sum_map_mul_right]
    exact congrArg _ (List.map_congr_left fun c hc => by rw [htw, (hmem b hb).2.2 c hc]; split_ifs <;> simp)
  have hgood : (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum =
      ((units passes).map fun b => (total b * b.1.kKept : ℚ)).sum - ((units passes).map fun b => y b * (entry b).1).sum := by
    rw [hite, hsum _ fun c hc => by
      rw [show cellMacs c = area c * c.r.kKept from rfl, hc]; simp, eq_sub_iff_add_eq, ← List.sum_map_add]
    refine congrArg _ (List.map_congr_left fun b hb => ?_)
    simp only [y]
    rw [mul_assoc, hratio b hb, htot, ← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
    refine congrArg _ (List.map_congr_left fun c hc => ?_)
    rw [show cellMacs c = area c * c.r.kKept from rfl, (hmem b hb).2.2 c hc]
    by_cases h : bad c <;> simp [h]
  obtain ⟨l, hl, hpair, hcred⟩ := credited_eq passes t x δ
  have hε : 0 ≤ epsilon t x δ := by
    obtain ⟨k, -, hk, -⟩ := epsilon_spec t x δ
    rw [hk]; positivity
  have harea : ∀ b : UnitRecord × List Cell, 0 ≤ (b.2.map fun c => if bad c then (area c : ℚ) else 0).sum ∧
      (b.2.map fun c => if bad c then (area c : ℚ) else 0).sum ≤ total b := fun b => by
    rw [htot]
    refine ⟨List.sum_nonneg ?_, List.sum_le_sum fun c _ => by split_ifs <;> simp⟩
    simp only [List.mem_map]
    rintro _ ⟨c, -, rfl⟩
    split_ifs <;> simp
  have hr0 : ∀ b ∈ l, 0 ≤ (entry b).1 := fun b hb =>
    div_nonneg (Nat.cast_nonneg _) (hmem b (hl.mem_iff.1 hb)).1
  have hfill := fill_ge entry y l (epsilon t x δ * ((units passes).map fun b => (entry b).2).sum) 0
    ((l.map fun b => (entry b).1).sum) hpair
    (fun b hb => ⟨hr0 b hb, List.single_le_sum (by
      simp only [List.mem_map]; rintro _ ⟨c, hc, rfl⟩; exact hr0 c hc) _ (List.mem_map_of_mem hb)⟩)
    (fun b hb => ⟨mul_nonneg (harea b).1 (hmem b (hl.mem_iff.1 hb)).1,
      mul_le_mul_of_nonneg_right (harea b).2 (hmem b (hl.mem_iff.1 hb)).1⟩)
    (mul_nonneg hε (List.sum_nonneg (by
      simp only [List.mem_map]
      rintro _ ⟨b, hb, rfl⟩
      exact mul_nonneg (Nat.cast_nonneg _) (hmem b hb).1)))
  rw [hall, hy] at hbad
  rw [zero_add, (hl.map y).sum_eq, max_eq_right (sub_nonpos.2 hbad), mul_zero, add_zero, (hl.map _).sum_eq] at hfill
  have hpos : 0 ≤ (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum :=
    List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨c, -, rfl⟩; exact Nat.cast_nonneg _)
  rw [hcred]
  have hv : ∀ v : ℚ, 0 ≤ v → ((v.floor.toNat : ℕ) : ℚ) ≤ v := fun v h => by
    have h0 : ((v.floor.toNat : ℕ) : ℤ) = ⌊v⌋ := Int.toNat_of_nonneg (Int.floor_nonneg.2 h)
    rw [← Int.cast_natCast (R := ℚ), h0]
    exact Int.floor_le v
  refine (hv _ (mul_nonneg (by norm_num) (le_max_right _ _))).trans
    (mul_le_mul_of_nonneg_left (max_le ?_ hpos) (by norm_num))
  rw [hgood]
  linarith

end Verity.Constructions.Pouw
