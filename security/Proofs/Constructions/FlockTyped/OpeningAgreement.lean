module

public import Proofs.Constructions.FlockTyped.OpeningPrefixRows
public import Proofs.Constructions.FlockTyped.OpeningLayout

/-! The counted disagreement event and the conditions used to replay verified rows. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ)

/-- For nonempty verified rows, equality excludes both a missing row
and a conflicting opening. At width zero the default row could agree
even when no entry was saved. -/
theorem recoveredWord_iff (lv : Level) (width : ℕ) (positive : 0 < width)
    (pool : List (Entry Digest)) (e : Entry Digest)
    (ok : opens node leaf saltBits e.cap lv.cap lv.d width e.pos e.row e.salt e.path = true) :
    e.row = recoveredWord node leaf saltBits e.cap lv width pool e.pos ↔
      savedRow node leaf saltBits e.cap lv width pool e.pos ≠ none ∧
      rowBreak node leaf saltBits e.cap lv width pool e = none := by
  refine ⟨fun eq => ?_, fun h => recoveredWord_eq node leaf saltBits e.cap lv width pool e ok h.1 h.2⟩
  unfold recoveredWord at eq
  cases saved : savedRow node leaf saltBits e.cap lv width pool e.pos with
  | none =>
    have len : e.row.length = width := by
      simp only [opens, Bool.and_eq_true, beq_iff_eq] at ok
      exact ok.1.1.1
    rw [saved] at eq
    change e.row = [] at eq
    rw [eq, List.length_nil] at len
    omega
  | some a =>
    rw [saved] at eq
    change e.row = a.row at eq
    refine ⟨by simp, ?_⟩
    unfold rowBreak
    simp only [ok, ↓reduceDIte]
    split
    · rfl
    · rename_i b h
      have same := Option.some.inj (saved.symm.trans h)
      subst b
      simp [eq]

/-- The counting argument groups entries by level. Authentication
visits them in query order. These tests agree, including duplicate
positions and the final query. -/
theorem verified_rows_iff {E A : Type} (low : E → ℕ)
    (sch : List Level) (root : List Digest) (folds : List (Fold Digest A))
    (c : OpeningCoins E) (o : Openings Digest) (pool : ℕ → List (Entry Digest))
    (width : ℕ → Level → ℕ) (positive : ∀ l lv, 0 < width l lv)
    (ok : opened node leaf saltBits width (checkedLevels low sch root (folds.map (·.cap)) c) o = true) :
    let es := entries (checkedLevels low sch root (folds.map (·.cap)) c) o
    (∀ l < sch.length, ¬ rowDisagrees node leaf saltBits (sch.getD l noLevel)
      (width l (sch.getD l noLevel)) l (pool l) es) ↔
    ∀ e ∈ es, savedRow node leaf saltBits e.cap e.lv (width e.level e.lv) (pool e.level) e.pos ≠ none ∧
      rowBreak node leaf saltBits e.cap e.lv (width e.level e.lv) (pool e.level) e = none := by
  intro es
  constructor
  · intro agree e mem
    obtain ⟨lt, lv, _⟩ := checked_entry low sch root (folds.map (·.cap)) c o mem
    have valid := entries_open node leaf saltBits width _ o ok e mem
    apply (recoveredWord_iff node leaf saltBits e.lv _ (positive _ _) _ e valid).mp
    by_contra ne
    have good := agree e.level lt
    rw [← lv] at good
    exact good ⟨e, mem, rfl, valid, ne⟩
  · rintro good l _ ⟨e, mem, rfl, valid, ne⟩
    obtain ⟨_, lv, _⟩ := checked_entry low sch root (folds.map (·.cap)) c o mem
    rw [← lv] at valid ne
    exact ne ((recoveredWord_iff node leaf saltBits e.lv _ (positive _ _) _ e valid).mpr (good e mem))

end Constructions.FlockTyped
