module

public import Proofs.Constructions.PearlPlus.Relation
public import Proofs.Constructions.PearlPlus.Sound.Epsilon
public import Proofs.Core.QSort
public import Proofs.Properties.Poub.Remote.Sort
public import Proofs.Properties.Pous.MemoryAttester.Sort
public import Proofs.Properties.Pouw.PearlPlus.Tie

/-!
# PoUW, the published credit takes off the worst case

`creditAtAssumption` subtracts the most multiply-accumulates that ε of the ticket weight can hold, filled greedily from the
records with the most work a ticket. So whatever tiles hold at most ε of the tickets, the published number is at most
the work of the others (`credited_le`). That the greedy fill is the most is the deployed `sum_le_fill`; here are the
verifier's loops as that fill (`credited_eq`).
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open PouwVerifier.PearlPlus
open Properties.Pouw.PearlPlus hiding Cell
open _root_.Pouw.PearlPlus.Sample (Cell cells mem_cells tileWeight)

/-! ## The credit's loops -/

/-- `qsort` by falling ratio sorts by it. The ranks among the entries are the `Nat` key `qsort_sorted` asks for. -/
theorem qsort_falling (units : Array (ℚ × ℚ)) :
    (units.qsort fun a b => b.1 < a.1).toList.Pairwise fun a b => b.1 ≤ a.1 := by
  classical
  let f : Fin units.size → ℚ := fun i => units[i].1
  let r : ℚ → ℕ := fun q => (Finset.univ.filter fun j => q < f j).card
  have hr : Antitone r := fun a b h => Finset.card_le_card (Finset.monotone_filter_right _ fun _ _ h' => h.trans_lt h')
  have hrank : ∀ i j, f j < f i ↔ r (f i) < r (f j) := fun i j => ⟨fun h => Finset.card_lt_card
    ⟨fun k hk => by simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢; exact h.trans hk,
      fun hs => by simpa using hs (Finset.mem_filter.2 ⟨Finset.mem_univ i, h⟩)⟩, hr.reflect_lt⟩
  have hu : units = (List.finRange units.size).toArray.map fun i => units[i] := by
    apply Array.toList_inj.1; simp [← List.ofFn_eq_map]
  have hq := MemoryAttester.Properties.SecurityProofs.Sort.qsort_map (fun i : Fin units.size => units[i])
    (fun a b => decide (b.1 < a.1)) (List.finRange units.size).toArray
  rw [← hu, show (fun x y : Fin units.size => decide ((units[y]).1 < (units[x]).1)) =
    fun x y => decide (r (f x) < r (f y)) from funext fun x => funext fun y => decide_eq_decide.2 (hrank x y)] at hq
  rw [hq, Array.toList_map, List.pairwise_map]
  exact (Verity.QSort.ByKey.qsort_sorted (fun i => r (f i)) _).imp fun h => not_lt.1 fun h' =>
    absurd ((hrank _ _).1 h') (not_lt.2 h)

/-- The run's records that credit a cell, each with its pass. -/
def units (passes : List Pass) : List (Pass × UnitRecord) :=
  (passes.flatMap fun p => p.records.map (p, ·)).filter fun q => recordCells q.1 q.2 ≠ 0

/-- A record's entry in the fill: its multiply-accumulates a unit of ticket weight, and its ticket weight. -/
def entry (p : Pass) (r : UnitRecord) : ℚ × ℚ := (r.kKept / cellTicket r, recordCells p r * cellTicket r)

/-- What `creditAtAssumption` does with a record: its state is the macs, the credited tiles and the entries. -/
def creditStep (s : ℕ × ℕ × Array (ℚ × ℚ)) (q : Pass × UnitRecord) : ℕ × ℕ × Array (ℚ × ℚ) :=
  if recordCells q.1 q.2 ≠ 0 then (s.1 + recordCells q.1 q.2 * q.2.kKept,
    s.2.1 + (((q.1.scheme.tiles q.2.matmul.m q.2.matmul.n).map fun (rows, cols) =>
      (q.2.credited rows cols).1.length * (q.2.credited rows cols).2.length).filter (· != 0)).length,
    s.2.2.push (entry q.1 q.2)) else s

theorem creditStep_fold : ∀ (l : List (Pass × UnitRecord)) (s : ℕ × ℕ × Array (ℚ × ℚ)),
    (l.foldl creditStep s).1 =
      s.1 + ((l.filter fun q => recordCells q.1 q.2 ≠ 0).map fun q => recordCells q.1 q.2 * q.2.kKept).sum ∧
    (l.foldl creditStep s).2.2.toList =
      s.2.2.toList ++ (l.filter fun q => recordCells q.1 q.2 ≠ 0).map fun q => entry q.1 q.2
  | [], s => by simp
  | q :: l, s => by
    obtain ⟨h1, h2⟩ := creditStep_fold l (creditStep s q)
    rw [List.foldl_cons, h1, h2, List.filter_cons]
    unfold creditStep
    split_ifs <;> simp_all [Nat.add_assoc]

/-- The verifier's fill of a sorted list is the deployed `fill`. -/
theorem fill_fold : ∀ (S : List (ℚ × ℚ)) (b a : ℚ),
    ((S.foldl (fun s e => (s.1 - min s.1 e.2, s.2 + min s.1 e.2 * e.1)) (b, a)).2 : ℝ) = a + fill S b
  | [], b, a => by simp [fill]
  | (ρ, w) :: S, b, a => by
    rw [List.foldl_cons, fill_fold S, fill]
    push_cast
    ring

/-- `creditAtAssumption` in one formula: its macs, and its fill of the entries, sorted, from ε of their weight. -/
theorem credited_eq (passes : List Pass) (t x : ℕ) (δ : ℚ) : ∃ (S : List (ℚ × ℚ)) (v : ℚ),
    S.Perm ((units passes).map fun q => entry q.1 q.2) ∧ S.Pairwise (fun a b => b.1 ≤ a.1) ∧
    (creditAtAssumption passes t x δ).credited = ((1 - 1 / 400) * max v 0).floor.toNat ∧
    (v : ℝ) = ((units passes).map fun q => (recordCells q.1 q.2 * q.2.kKept : ℝ)).sum -
      fill S (epsilon t x δ * (((units passes).map fun q => (entry q.1 q.2).2).sum : ℚ)) := by
  unfold creditAtAssumption
  dsimp only
  simp only [Id.run, bind, pure]
  rw [forIn_fold (g := fun s p => (p.records.map (p, ·)).foldl creditStep s) (h := fun p s => by
    rw [forIn_fold (g := fun s r => creditStep s (p, r)) (h := fun r s => by
      unfold creditStep entry cellTicket recordCells
      simp only [← List.sum_eq_foldl, bne_iff_ne, Rat.mkRat_eq_div, Int.cast_natCast]
      split_ifs <;> rfl), List.foldl_map]), ← List.foldl_flatMap]
  obtain ⟨h1, h2⟩ := creditStep_fold (passes.flatMap fun p => p.records.map (p, ·)) (0, 0, #[])
  generalize List.foldl creditStep _ _ = st at h1 h2 ⊢
  refine ⟨_, _, ?_, qsort_falling st.2.2, by rw [← share_eq]; rfl, ?_⟩
  · exact (Properties.Poub.qsort_toList_perm _ _).trans (.of_eq (by simpa [units] using h2))
  · rw [← Array.forIn_toList, forIn_fold (g := fun (s e : ℚ × ℚ) => (s.1 - min s.1 e.2, s.2 + min s.1 e.2 * e.1)) (h := fun _ _ => rfl),
      Rat.cast_sub, fill_fold, h1, ← Array.foldl_toList, h2]
    have hsum : ∀ l : List (ℚ × ℚ), l.foldl (fun s e => s + e.2) 0 = (l.map (·.2)).sum := fun l => by
      rw [List.sum_eq_foldl, List.foldl_map]
    simp [units, hsum, Function.comp_def]

/-! ## The bound -/

theorem sum_filter_list {α M : Type} [AddCommMonoid M] (p : α → Prop) [DecidablePred p] (f : α → M) :
    ∀ l : List α, ((l.filter fun a => p a).map f).sum = (l.map fun a => if p a then f a else 0).sum
  | [] => rfl
  | a :: l => by rw [List.filter_cons]; by_cases h : p a <;> simp [h, sum_filter_list p f l]

theorem units_records (passes : List Pass) : units passes =
    ((runRecords passes).filter fun q => recordCells q.2.1 q.2.2.2 ≠ 0).map fun q => (q.2.1, q.2.2.2) := by
  have h : (passes.flatMap fun p => p.records.map (p, ·)) = (runRecords passes).map fun q => (q.2.1, q.2.2.2) := by
    rw [runRecords, List.map_flatMap, ← flatMap_zipIdx_fst _ passes 0]
    simp only [List.map_map]
    exact congrArg (List.flatMap · _) (funext fun q => (map_zipIdx_fst (fun r => (q.1, r)) q.1.records 0).symm)
  rw [units, h, List.filter_map]
  rfl

/-- A sum over the run's tiles, one crediting record's at a time. -/
theorem sum_units' (passes : List Pass) (F : Cell → ℝ) (hF : ∀ c, tileCells c = 0 → F c = 0) :
    ((cells passes).map F).sum = (((runRecords passes).filter fun q => recordCells q.2.1 q.2.2.2 ≠ 0).map fun q =>
      ((recordTiles q).map F).sum).sum := by
  rw [sum_cells_eq, sum_filter_list]
  refine congrArg _ (List.map_congr_left fun q _ => ?_)
  split_ifs with h
  · rfl
  · have h0 := sum_cnt_recordTiles q
    rw [not_not.1 h, ← cast_sum_nat, Nat.cast_inj, List.sum_eq_zero_iff] at h0
    exact sum_map_eq_zero' _ _ fun c hc => hF c (h0 _ (List.mem_map_of_mem hc))

theorem tileWeight_cast (c : Cell) : ((tileWeight c.r c.rows c.cols : ℚ) : ℝ) = cellTicket c.r * tileCells c := by
  unfold tileWeight cellTicket tileCells; push_cast; ring

/-- **The published number is at most the other tiles' work**: whatever tiles hold at most ε of the tickets' weight. -/
theorem credited_le (passes : List Pass) (t x : ℕ) (δ : ℚ) (bad : Cell → Prop) [DecidablePred bad]
    (hbad : (((cells passes).filter fun c => bad c).map fun c => tileWeight c.r c.rows c.cols).sum ≤
      epsilon t x δ * ((cells passes).map fun c => tileWeight c.r c.rows c.cols).sum) :
    ((creditAtAssumption passes t x δ).credited : ℚ) ≤
      (1 - share) * (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum := by
  obtain ⟨S, v, hperm, hsort, hcred, hv⟩ := credited_eq passes t x δ
  let B : ℕ × Pass × ℕ × UnitRecord → ℝ := fun q => ((recordTiles q).map fun c => if bad c then (tileCells c : ℝ) else 0).sum
  let l := (runRecords passes).filter fun q => recordCells q.2.1 q.2.2.2 ≠ 0
  let L : List (ℚ × ℚ × ℝ) := l.map fun q =>
    ((entry q.2.1 q.2.2.2).1, (entry q.2.1 q.2.2.2).2, cellTicket q.2.2.2 * B q)
  have hB : ∀ q, 0 ≤ B q ∧ B q ≤ recordCells q.2.1 q.2.2.2 := fun q =>
    ⟨sum_map_nonneg' _ _ fun c _ => by split_ifs <;> simp, by
      rw [← sum_cnt_recordTiles]; exact sum_map_le' _ _ _ fun c _ => by split_ifs <;> simp⟩
  -- a record's tiles share its ticket and its width
  have hrec : ∀ (q : ℕ × Pass × ℕ × UnitRecord) (a : UnitRecord → ℝ) (f : Cell → ℝ),
      ((recordTiles q).map fun c => a c.r * f c).sum = a q.2.2.2 * ((recordTiles q).map f).sum := fun q a f => by
    rw [← sum_map_mul_left']
    exact congrArg _ (List.map_congr_left fun c hc => by rw [mem_recordTiles_r hc])
  have hunits : ((units passes).map fun q => entry q.1 q.2) = L.map fun t => (t.1, t.2.1) := by
    rw [units_records]; simp only [L, l, List.map_map]; rfl
  have htot : (((units passes).map fun q => (entry q.1 q.2).2).sum : ℚ) =
      ((cells passes).map fun c => tileWeight c.r c.rows c.cols).sum := by
    rw [← Rat.cast_inj (α := ℝ), cast_sum_rat, cast_sum_rat, units_records, List.map_map]
    simp only [tileWeight_cast]
    rw [sum_units' _ _ fun c hc => by rw [hc]; simp]
    exact congrArg _ (List.map_congr_left fun q _ => by
      rw [hrec q (fun r => cellTicket r), sum_cnt_recordTiles]; simp [entry, mul_comm])
  have htaken : (L.map fun t => t.2.2).sum =
      ((((cells passes).filter fun c => bad c).map fun c => tileWeight c.r c.rows c.cols).sum : ℚ) := by
    rw [sum_filter_list, cast_sum_rat]
    simp only [apply_ite (Rat.cast : ℚ → ℝ), tileWeight_cast, Rat.cast_zero]
    rw [sum_units' _ _ fun c hc => by rw [hc]; simp]
    simp only [L, List.map_map]
    refine congrArg _ (List.map_congr_left fun q _ => ?_)
    rw [Function.comp, ← hrec q (fun r => cellTicket r)]
    simp only [mul_ite, mul_zero]
  have hgood : (((((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum : ℚ) : ℝ) =
      ((units passes).map fun q => (recordCells q.1 q.2 * q.2.kKept : ℝ)).sum - (L.map fun t => (t.1 : ℝ) * t.2.2).sum := by
    rw [sum_filter_list, cast_sum_rat, sum_units' _ _ fun c hc => by
      rw [show cellMacs c = tileCells c * c.r.kKept from rfl, hc]; simp, units_records, eq_sub_iff_add_eq]
    simp only [L, List.map_map]
    rw [← List.sum_map_add]
    refine congrArg _ (List.map_congr_left fun q hq => ?_)
    have h0 : recordTiles q ≠ [] := fun h => by
      have := sum_cnt_recordTiles q
      rw [h] at this
      exact absurd (by exact_mod_cast this.symm) (by simpa using (List.mem_filter.1 hq).2)
    obtain ⟨c, hc⟩ := List.exists_mem_of_ne_nil _ h0
    have hn := (mem_cells.1 (by rw [cells_eq]; exact List.mem_flatMap.2 ⟨q, (List.mem_filter.1 hq).1, hc⟩ : c ∈ cells passes)).2.2
    have hT : (cellTicket q.2.2.2 : ℝ) ≠ 0 := by
      rw [← mem_recordTiles_r hc]; exact_mod_cast (cellTicket_pos (n_pos_of_tile hn)).ne'
    simp only [Function.comp, entry, B]
    rw [← sum_cnt_recordTiles q, Rat.cast_div, div_mul_eq_mul_div, mul_div_assoc, mul_div_cancel_left₀ _ hT, Rat.cast_natCast,
      mul_comm (List.sum _), ← hrec q (fun r => r.kKept), ← hrec q (fun r => r.kKept), ← List.sum_map_add]
    refine congrArg _ (List.map_congr_left fun c _ => ?_)
    rw [show cellMacs c = tileCells c * c.r.kKept from rfl]
    split_ifs <;> simp_all [mul_comm]
  -- the fill, in the order the verifier sorted
  obtain ⟨L', rfl, hL'⟩ : Relation.Comp (· = List.map (fun t : ℚ × ℚ × ℝ => (t.1, t.2.1)) ·) List.Perm S L := by
    rw [hunits] at hperm; rw [List.eq_map_comp_perm]; exact hperm
  have hfill := sum_le_fill L' (epsilon t x δ * (((units passes).map fun q => (entry q.1 q.2).2).sum : ℚ))
    (fun e he => by
      obtain ⟨q, -, rfl⟩ := List.mem_map.1 (hL'.mem_iff.1 he)
      exact ⟨div_nonneg (Nat.cast_nonneg _) (cellTicket_nonneg _), mul_nonneg (Nat.cast_nonneg _) (cellTicket_nonneg _)⟩)
    (fun e he => by
      obtain ⟨q, -, rfl⟩ := List.mem_map.1 (hL'.mem_iff.1 he)
      have hT : (0 : ℝ) ≤ cellTicket q.2.2.2 := by exact_mod_cast cellTicket_nonneg _
      refine ⟨mul_nonneg hT (hB q).1, ?_⟩
      simp only [entry]; push_cast
      rw [mul_comm (_ : ℝ) (cellTicket _ : ℝ)]
      exact mul_le_mul_of_nonneg_left (hB q).2 hT)
    (by rw [(hL'.map _).sum_eq, htaken, htot]; exact_mod_cast hbad)
  rw [List.mergeSort_of_pairwise (hsort.imp fun h => by simpa using h), (hL'.map _).sum_eq] at hfill
  have hpos : 0 ≤ (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum :=
    List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨c, -, rfl⟩; exact Nat.cast_nonneg _)
  have hle : v ≤ (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum := by
    rw [← Rat.cast_le (K := ℝ), hgood, hv]
    exact sub_le_sub_left hfill _
  have h0 : ∀ u : ℚ, 0 ≤ u → ((u.floor.toNat : ℕ) : ℤ) = ⌊u⌋ := fun u h => Int.toNat_of_nonneg (Int.floor_nonneg.2 h)
  rw [hcred, share_eq, ← Int.cast_natCast (R := ℚ), h0 _ (by positivity)]
  exact (Int.floor_le _).trans (mul_le_mul_of_nonneg_left (max_le hle hpos) (by norm_num))

end Verity.Constructions.PearlPlus
