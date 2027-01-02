module

public import constructions.FlockTyped.IOP

/-! The authenticated positions and caps depend only on the schedule,
initial cap, fold messages and challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

theorem foldl_tails_eq {σ α β γ : Type} (f : σ × List β × List γ → α → σ × List β × List γ) (g : α → β) (h : α → γ)
    (step : ∀ acc a, (f acc a).2.1 = acc.2.1 ++ [g a] ∧ (f acc a).2.2 = acc.2.2 ++ [h a]) :
    ∀ (l : List α) (init : σ × List β × List γ),
      (l.foldl f init).2.1 = init.2.1 ++ l.map g ∧ (l.foldl f init).2.2 = init.2.2 ++ l.map h
  | [], _ => by simp
  | a :: l, init => by
    rw [List.foldl_cons, (foldl_tails_eq f g h step l _).1, (foldl_tails_eq f g h step l _).2, (step init a).1,
      (step init a).2]
    simp

/-- An entry is of the level its index names, with that level's parameters and cap, at one of its positions. -/
theorem mem_entries_pos {Digest : Type} {levels : List (Level × List Digest × List Nat)} {o : Openings Digest} {e : Entry Digest}
    (h : e ∈ entries levels o) : ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) ∧ e.pos ∈ pos := by
  unfold entries at h
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hz, he⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨p, row, salt, path⟩, hp, rfl⟩ := List.mem_map.mp he
  exact ⟨pos, List.mem_zipIdx_iff_getElem?.mp hz, (List.of_mem_zip hp).1⟩

variable {E : Type} {Digest : Type}

/-- The verifier uses the initial cap and the caps of the folds it actually
visits. Keep the truncating zip even for malformed messages and challenges. -/
def checkedLevels (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) : List (Level × List Digest × List Nat) :=
  let steps := (List.range (sch.length - 1)).zip (caps.zip c.folds)
  let queries := steps.map fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries
  let last := positions low (sch.getD (sch.length - 1) noLevel) c.query.queries
  sch.zip ((cap :: steps.map (·.2.1)).zip (queries ++ [last]))

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  (ω : Nat → E) (pack : Word → E) (low : E → Nat) {Digest : Type}

/-- **The levels the opening's check reads**: the schedule's, under the cap given and then each fold's, at each level
    below the last its fold coins' queries' positions and at the last the last queries'. -/
theorem checkFrom_levels (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest A)) (last : List (Said A)) (word : List A) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E A) :
    (checkFrom ω pack low sch S cap basis folds last word c o start).2.2 =
      checkedLevels low sch cap (folds.map (·.cap)) c := by
  unfold checkFrom
  dsimp only
  rw [(foldl_tails_eq _ (fun x => x.2.1.cap) (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries)
    (fun acc a => ⟨rfl, rfl⟩) _ _).1, (foldl_tails_eq _ (fun x => x.2.1.cap)
      (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries) (fun acc a => ⟨rfl, rfl⟩) _ _).2]
  simp only [checkedLevels, List.zip_map_left, List.zip_map_right, List.map_map, Function.comp_def, Prod.map, id_eq]
  rfl
end

/-- Entry zero uses the initial cap. Every later level uses the cap
of the preceding fold, even when the answer lists have wrong lengths. -/
theorem checked_entry (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) (o : Openings Digest) {e : Entry Digest}
    (he : e ∈ entries (checkedLevels low sch cap caps c) o) :
    e.level < sch.length ∧ e.lv = sch.getD e.level noLevel ∧
      e.cap = (cap :: caps).getD e.level [] := by
  obtain ⟨pos, hl, -⟩ := mem_entries_pos he
  simp only [checkedLevels] at hl
  obtain ⟨hs, hc⟩ := List.getElem?_zip_eq_some.mp hl
  obtain ⟨hcap, -⟩ := List.getElem?_zip_eq_some.mp hc
  refine ⟨(List.getElem?_eq_some_iff.mp hs).1, by simp [List.getD_eq_getElem?_getD, hs], ?_⟩
  cases hj : e.level with
  | zero =>
    rw [hj, List.getElem?_cons_zero] at hcap
    exact (Option.some.inj hcap).symm
  | succ j =>
    rw [hj, List.getElem?_cons_succ, List.getElem?_map] at hcap
    obtain ⟨z, hz, hzc⟩ := Option.map_eq_some_iff.mp hcap
    obtain ⟨-, hf⟩ := List.getElem?_zip_eq_some.mp hz
    obtain ⟨hf1, -⟩ := List.getElem?_zip_eq_some.mp hf
    simp [List.getD_eq_getElem?_getD, hf1, hzc]

private theorem zip_positions {I C L D P : Type} (pos : I × D × C → P)
    (last : P) (is : List I) (fs : List D) (cs : List C) (sch : List L) (root : D) :
    let steps := is.zip (fs.zip cs)
    let levels := sch.zip ((root :: steps.map (fun x => x.2.1)).zip (steps.map pos ++ [last]))
    sch.zip ((root :: fs).zip (levels.map (·.2.2))) = levels := by
  induction is generalizing fs cs sch root with
  | nil => cases sch <;> simp
  | cons i is ih =>
    cases sch with
    | nil => simp
    | cons l sch =>
      cases fs with
      | nil => simp
      | cons f fs =>
        cases cs with
        | nil => simp
        | cons c cs =>
          simpa only [List.zip_cons_cons, List.map_cons, List.cons_append, List.cons.injEq, true_and]
            using congrArg (List.cons (l, root, pos (i,f,c))) (ih fs cs sch f)

/-- Retaining the positions and restoring the original caps preserves even
a truncated set of checks. Neither length equality nor path validity is required. -/
theorem checkedLevels_positions {E D : Type} (low : E → Nat) (sch : List Level)
    (root : List D) (caps : List (List D)) (c : OpeningCoins E) :
    sch.zip ((root :: caps).zip ((checkedLevels low sch root caps c).map (·.2.2))) =
      checkedLevels low sch root caps c := by
  unfold checkedLevels
  exact zip_positions (fun z : Nat × List D × FoldCoins E => positions low (sch.getD z.1 noLevel) z.2.2.query.queries)
      (positions low (sch.getD (sch.length - 1) noLevel) c.query.queries)
      (List.range (sch.length - 1)) caps c.folds sch root

namespace IOP
variable {D : Type} (low : E → Nat)

theorem requests_length (sch : List Level) (c : OpeningCoins E)
    (hc : c.folds.length = sch.length-1) :
    (requests low sch c).length = sch.length-1+1 := by
  simp [requests,rounds,hc]

/-- On a complete schedule the final query is exactly the one following
the folds. The circuit can therefore route challenges by level index. -/
theorem requests_by_level (sch : List Level) (c : OpeningCoins E)
    (pos : 0 < sch.length) (hc : c.folds.length = sch.length-1) :
    requests low sch c = sch.zipIdx.map fun (lv,i) =>
      (lv,positions low lv ((c.folds.map (·.query)).getD i c.query).queries) := by
  apply List.ext_getElem
  · rw [requests_length low sch c hc]; simp; omega
  intro i hi hj
  have lt : i < sch.length := by simpa using hj
  have len : (rounds sch c).length = sch.length-1 := by simp [rounds,hc]
  by_cases h : i < sch.length-1
  · simp [requests,requestAt,List.getElem_append_left,rounds,hc,h,lt,List.getD_eq_getElem?_getD]
  · have e : i = sch.length-1 := by omega
    subst i
    simp only [requests]
    rw [List.getElem_append_right (by simp [len])]
    simp [len,requestAt,lt,List.getD_eq_getElem?_getD,List.getElem?_eq_none (show c.folds.length ≤ sch.length-1 by omega)]

/-- The cap at a level always authenticates the addresses requested at that level. -/
theorem checked_requests {A : Type} (sch : List Level) (cap : List D)
    (fs : List (Fold D A)) (c : OpeningCoins E)
    (pos : 0 < sch.length) (hf : fs.length = sch.length-1) (hc : c.folds.length = sch.length-1) :
    checkedLevels low sch cap (fs.map (·.cap)) c =
      ((cap :: fs.map (·.cap)).zip (requests low sch c)).map fun (a,l,is) => (l,a,is) := by
  let xs := (List.range (sch.length-1)).zip (fs.zip c.folds)
  have caps : xs.map (fun x => x.2.1.cap) = fs.map (·.cap) := by
    apply List.ext_getElem
    · simp [xs,hf,hc]
    · intros; simp [xs]
  have idx : (requests low sch c).map Prod.fst = sch := by
    simp [requests_by_level low sch c pos hc,Function.comp_def,List.map_map]
  have qs : (requests low sch c).map Prod.snd =
      (xs.map fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ++
        [positions low (sch.getD (sch.length-1) noLevel) c.query.queries] := by
    simp only [requests,requestAt,List.map_append,List.map_map,List.map_cons,List.map_nil]
    apply congrArg (· ++ _)
    apply List.ext_getElem
    · simp [xs,rounds,hf,hc]
    · intros; simp [xs,rounds]
  simp only [checkedLevels,List.zip_map_left,List.zip_map_right,List.map_map,Function.comp_def,Prod.map,id_eq]
  rw [caps,← qs]
  generalize requests low sch c = us at idx ⊢
  rw [← idx]
  apply List.ext_getElem
  · simp [List.length_zip,Nat.min_comm]
  · intros; simp

end IOP

end Constructions.FlockTyped
