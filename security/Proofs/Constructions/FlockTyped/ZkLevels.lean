import Proofs.Constructions.FlockTyped.ZkInner

/-! The levels above level 0 against the core's `aboveAt`: level 0's commitment reaches only level 0's answers
(`levelsFrom_cm`), and the tape only through the salts of the levels above level 0 (`levelsFrom_tape`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped

section levels
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [Inv F] [Extension F] (ω : ℕ → F) {Digest : Type}
  [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : F → ℕ)
  (saltBits : ℕ) (unpack : F → Word) (sch : List Level)

/-- One level's step of `levelsFrom`. -/
def levelStep (tape : List Bool) :
    Front F × Committed Digest × List (Fold Digest F) × Openings Digest → ℕ × FoldCoins F →
      Front F × Committed Digest × List (Fold Digest F) × Openings Digest :=
  fun (f, cm, folds, os) (l, fc) =>
    let ((f, cm), (fd, o)) := foldLevel ω node leaf low saltBits unpack sch l tape cm f fc
    (f, cm, folds ++ [fd], os ++ [o])

theorem levelsFrom_eq (tape : List Bool) (f : Front F) (cm : Committed Digest) (folds : List (FoldCoins F)) :
    levelsFrom ω node leaf low saltBits unpack sch tape f cm folds =
      ((List.range (sch.length - 1)).zip folds).foldl (levelStep ω node leaf low saltBits unpack sch tape)
        (f, cm, [], []) := rfl

/-- The steps append to what they are given. -/
theorem foldl_levelStep (tape : List Bool) : ∀ (xs : List (ℕ × FoldCoins F)) (f : Front F) (cm : Committed Digest)
    (A : List (Fold Digest F)) (B : Openings Digest),
    xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, A, B) =
      let r := xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], [])
      (r.1, r.2.1, A ++ r.2.2.1, B ++ r.2.2.2)
  | [], _, _, _, _ => by simp
  | x :: xs, f, cm, A, B => by
    simp only [List.foldl_cons, levelStep]
    rw [foldl_levelStep tape xs _ _ (A ++ _) (B ++ _), foldl_levelStep tape xs _ _ ([] ++ _) ([] ++ _)]
    simp

/-- **Level 0's commitment reaches only level 0's answers.** -/
theorem levelsFrom_cm (tape : List Bool) (f : Front F) (cm cm' : Committed Digest) (fc : FoldCoins F)
    (fcs : List (FoldCoins F)) (n : ℕ) (hn : sch.length - 1 = n + 1) :
    let a := levelsFrom ω node leaf low saltBits unpack sch tape f cm (fc :: fcs)
    let b := levelsFrom ω node leaf low saltBits unpack sch tape f cm' (fc :: fcs)
    a.1 = b.1 ∧ a.2.1 = b.2.1 ∧ a.2.2.1 = b.2.2.1 ∧ a.2.2.2.tail = b.2.2.2.tail ∧
      a.2.2.2 = (foldLevel ω node leaf low saltBits unpack sch 0 tape cm f fc).2.2 :: a.2.2.2.tail := by
  intro a b
  have e : ∀ c₀, levelsFrom ω node leaf low saltBits unpack sch tape f c₀ (fc :: fcs) =
      let s := foldLevel ω node leaf low saltBits unpack sch 0 tape c₀ f fc
      let r := (((List.range n).map Nat.succ).zip fcs).foldl (levelStep ω node leaf low saltBits unpack sch tape)
        (s.1.1, s.1.2, [], [])
      (r.1, r.2.1, [s.2.1] ++ r.2.2.1, [s.2.2] ++ r.2.2.2) := fun c₀ => by
    rw [levelsFrom_eq, hn, List.range_succ_eq_map, List.zip_cons_cons, List.foldl_cons]
    exact foldl_levelStep ω node leaf low saltBits unpack sch tape _ _ _ _ _
  simp only [a, b, e]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- **The tape reaches the levels only through the salts of the levels above level 0.** -/
theorem levelsFrom_tape (t₁ t₂ : List Bool)
    (h : ∀ l, 1 ≤ l → l < sch.length → saltsAt saltBits sch t₁ l = saltsAt saltBits sch t₂ l)
    (f : Front F) (cm : Committed Digest) (folds : List (FoldCoins F)) :
    levelsFrom ω node leaf low saltBits unpack sch t₁ f cm folds =
      levelsFrom ω node leaf low saltBits unpack sch t₂ f cm folds := by
  rw [levelsFrom_eq, levelsFrom_eq]
  apply List.foldl_ext
  intro acc x hx
  obtain ⟨f, cm, A, B⟩ := acc
  obtain ⟨l, fc⟩ := x
  have hl := List.mem_range.mp (List.of_mem_zip hx).1
  simp only [levelStep, foldLevel, h (l + 1) (by omega) (by omega)]

/-- **The salts of a level above level 0 lie in the tape's part past level 0's, within the levels' total.** -/
theorem saltsAt_above (t₁ t₂ : List Bool)
    (h : ((t₁.drop ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        ((sch.map fun lv => 2 ^ lv.d * saltBits).sum - ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum)) =
      ((t₂.drop ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        ((sch.map fun lv => 2 ^ lv.d * saltBits).sum - ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum)))
    (l : ℕ) (h1 : 1 ≤ l) (h2 : l < sch.length) : saltsAt saltBits sch t₁ l = saltsAt saltBits sch t₂ l := by
  set g := fun lv : Level => 2 ^ lv.d * saltBits
  set first := ((sch.take 1).map g).sum
  set start := ((sch.take l).map g).sum
  have sz : start + g (sch.getD l ⟨0, 0, 0, 0⟩) ≤ (sch.map g).sum := by
    have : ((sch.take (l + 1)).map g).sum = start + g (sch.getD l ⟨0, 0, 0, 0⟩) := by
      rw [List.take_add_one, List.map_append, List.sum_append]
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, start]
    rw [← this]
    conv_rhs => rw [← List.take_append_drop (l + 1) sch]
    rw [List.map_append, List.sum_append]
    omega
  have fs : first ≤ start := by
    have : sch.take l = sch.take 1 ++ (sch.drop 1).take (l - 1) := by
      conv_lhs => rw [show l = 1 + (l - 1) by omega, List.take_add]
    simp only [start, this, List.map_append, List.sum_append]
    omega
  simp only [saltsAt]
  refine List.map_congr_left fun p hp => ?_
  have hp := List.mem_range.mp hp
  have hpb : (p + 1) * saltBits ≤ g (sch.getD l ⟨0, 0, 0, 0⟩) := by
    simp only [g]; exact Nat.mul_le_mul_right _ hp
  have key : ∀ t : List Bool, (t.drop (start + p * saltBits)).take saltBits =
      (((t.drop first).take ((sch.map g).sum - first)).drop (start - first + p * saltBits)).take saltBits := by
    intro t
    have e1 : first = ((sch.take 1).map g).sum := rfl
    have e2 : start = ((sch.take l).map g).sum := rfl
    rw [List.drop_take, List.drop_drop, List.take_take]
    have : (p + 1) * saltBits = p * saltBits + saltBits := by ring
    congr 2 <;> omega
  rw [key t₁, key t₂, h]

end levels

end Constructions.FlockTyped
