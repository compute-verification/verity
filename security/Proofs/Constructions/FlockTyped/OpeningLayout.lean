module

public import constructions.FlockTyped.IOP

/-! The authenticated positions and caps depend only on the schedule,
initial cap, fold messages and challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- An entry is of the level its index names, with that level's parameters and cap, at one of its positions. -/
theorem mem_entries_pos {Digest : Type} {levels : List (Level × List Digest × List Nat)} {o : Openings Digest} {e : Entry Digest}
    (h : e ∈ entries levels o) : ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) ∧ e.pos ∈ pos := by
  unfold entries at h
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hz, he⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨p, row, salt, path⟩, hp, rfl⟩ := List.mem_map.mp he
  exact ⟨pos, List.mem_zipIdx_iff_getElem?.mp hz, (List.of_mem_zip hp).1⟩

variable {E : Type} {Digest : Type}

/-- With at least one cap per fold, every request is available.
The schedule and the challenges may still have different lengths. -/
theorem checkedLevels_eq (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) (enough : c.folds.length ≤ caps.length) :
    checkedLevels low sch cap caps c =
      sch.zip ((cap :: caps).zip ((IOP.requests low sch c).map Prod.snd)) := by
  simp only [checkedLevels, List.take_of_length_le enough]

/-- Even an incomplete list of checks uses the original level and cap at each index. -/
theorem checked_at (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) {l : Nat} {lv : Level} {cp : List Digest} {pos : List Nat}
    (h : (checkedLevels low sch cap caps c)[l]? = some (lv, cp, pos)) :
    sch[l]? = some lv ∧ (cap :: caps)[l]? = some cp := by
  unfold checkedLevels at h
  obtain ⟨hs, hp⟩ := List.getElem?_zip_eq_some.mp h
  exact ⟨hs, (List.getElem?_zip_eq_some.mp hp).1⟩

/-- Entry zero uses the initial cap. Every later level uses the cap
of the preceding fold, even when the answer lists have wrong lengths. -/
theorem checked_entry (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) (o : Openings Digest) {e : Entry Digest}
    (he : e ∈ entries (checkedLevels low sch cap caps c) o) :
    e.level < sch.length ∧ e.lv = sch.getD e.level noLevel ∧
      e.cap = (cap :: caps).getD e.level [] := by
  obtain ⟨pos, hl, -⟩ := mem_entries_pos he
  obtain ⟨hs, hc⟩ := checked_at low sch cap caps c hl
  exact ⟨(List.getElem?_eq_some_iff.mp hs).1, by simp [List.getD_eq_getElem?_getD, hs],
    by simp [List.getD_eq_getElem?_getD, hc]⟩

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
  have idx : (requests low sch c).map Prod.fst = sch := by
    simp [requests_by_level low sch c pos hc,Function.comp_def,List.map_map]
  rw [checkedLevels_eq low sch cap _ c (by simp [hf,hc])]
  generalize requests low sch c = us at idx ⊢
  rw [← idx]
  apply List.ext_getElem
  · simp [List.length_zip,Nat.min_comm]
  · intros; simp

end IOP

end Constructions.FlockTyped
