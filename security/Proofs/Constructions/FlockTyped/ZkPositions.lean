import Proofs.Constructions.FlockTyped.ZkTableAt

/-! The positions the trees open and the others: the shown pads columns are `innerQueries` distinct columns of the
code (`padsShown_length`, `padsShown_nodup`, `padsShown_lt`), and a list's others below 2^d are the rest of the
positions (`others_length`, `mem_others`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped

theorem mem_others {d p : ℕ} {l : List ℕ} : p ∈ others d l ↔ p < 2 ^ d ∧ p ∉ l := by
  simp [others]

theorem others_nodup (d : ℕ) (l : List ℕ) : (others d l).Nodup :=
  (List.nodup_range).filter _

/-- The others of a list of distinct positions below 2^d: 2^d less its length. -/
theorem others_length (d : ℕ) (l : List ℕ) (nd : l.Nodup) (lt : ∀ p ∈ l, p < 2 ^ d) :
    (others d l).length = 2 ^ d - l.length := by
  have : (List.range (2 ^ d)).length = (others d l).length + ((List.range (2 ^ d)).filter fun p => l.contains p).length := by
    simp only [others]
    rw [List.length_eq_length_filter_add (fun p => !l.contains p)]
    simp
  have perm : ((List.range (2 ^ d)).filter fun p => l.contains p).Perm l := by
    apply (List.perm_ext_iff_of_nodup ((List.nodup_range).filter _) nd).2
    intro p
    simp only [List.mem_filter, List.mem_range, List.contains_iff_mem]
    exact ⟨fun h => h.2, fun h => ⟨lt p h, h⟩⟩
  rw [perm.length_eq, List.length_range] at this
  omega

section shown
variable {E : Type} (low : E → ℕ)

theorem innerQueries_le (k : ℕ) : innerQueries ≤ 2 ^ innerDepth k := by
  unfold innerDepth innerQueries
  calc 168 ≤ 2 ^ 10 := by norm_num
    _ ≤ 2 ^ (Nat.log2 (k + innerPadding).nextPowerOfTwo + 3) :=
      Nat.pow_le_pow_right (by norm_num) (by
        have : 2 ^ 7 ≤ (k + innerPadding).nextPowerOfTwo :=
          le_trans (by simp [innerPadding]) (Nat.le_nextPowerOfTwo _)
        have := Nat.le_log2 (by omega) |>.mpr this
        omega)

variable (k : ℕ) (coins : List E)

/-- The columns the column coins choose, each once, in order. -/
def chosen : List ℕ := (List.range (2 ^ innerDepth k)).filter fun j => (columnsAt (k := k) low coins).contains j

theorem padsShown_eq : padsShown k low coins = chosen low k coins ++
    (others (innerDepth k) (chosen low k coins)).take (innerQueries - (chosen low k coins).length) := by
  have : others (innerDepth k) (chosen low k coins) =
      (List.range (2 ^ innerDepth k)).filter fun j => !(columnsAt (k := k) low coins).contains j := by
    simp only [others, chosen]
    apply List.filter_congr
    intro j hj
    simp [List.mem_range.mp hj]
  rw [this]
  rfl

theorem chosen_nodup : (chosen low k coins).Nodup := (List.nodup_range).filter _

theorem chosen_lt : ∀ j ∈ chosen low k coins, j < 2 ^ innerDepth k := fun _ hj =>
  List.mem_range.mp (List.mem_of_mem_filter hj)

theorem padsShown_nodup : (padsShown k low coins).Nodup := by
  rw [padsShown_eq, List.nodup_append]
  refine ⟨chosen_nodup low k coins, (others_nodup _ _).sublist (List.take_sublist _ _), ?_⟩
  intro a ha b hb e
  subst e
  exact (mem_others.mp (List.mem_of_mem_take hb)).2 ha

theorem padsShown_lt : ∀ j ∈ padsShown k low coins, j < 2 ^ innerDepth k := by
  intro j hj
  rw [padsShown_eq, List.mem_append] at hj
  rcases hj with h | h
  · exact chosen_lt low k coins j h
  · exact (mem_others.mp (List.mem_of_mem_take h)).1

/-- At the deployed column coins the repetition shows `innerQueries` columns. -/
theorem padsShown_length (hc : coins.length = innerQueries) : (padsShown k low coins).length = innerQueries := by
  have le : (chosen low k coins).length ≤ innerQueries := by
    have sub : (chosen low k coins).Subperm (columnsAt (k := k) low coins) :=
      (chosen_nodup low k coins).subperm fun j hj => by
        simpa [chosen] using (List.mem_filter.mp hj).2
    calc _ ≤ (columnsAt (k := k) low coins).length := sub.length_le
      _ = innerQueries := by simp [columnsAt, hc]
  rw [padsShown_eq, List.length_append, List.length_take,
    others_length _ _ (chosen_nodup low k coins) (chosen_lt low k coins)]
  have := innerQueries_le k
  omega

end shown

/-- **A tree's leaves by position**: from the opened leaves, listed by a list of distinct positions below 2^d, and the
    others', each the true leaf at its position, every position's leaf is the true one. -/
theorem byPosition_eq {α : Type} [Inhabited α] (d : ℕ) (opened : List ℕ) (nd : opened.Nodup)
    (lt : ∀ p ∈ opened, p < 2 ^ d) {n n' : ℕ} (hn : opened.length = n) (hn' : (others d opened).length = n')
    (a : Fin n → α) (b : Fin n' → α) (f : ℕ → α)
    (ha : ∀ k : Fin n, a k = f (opened.getD k.val 0)) (hb : ∀ k : Fin n', b k = f ((others d opened).getD k.val 0))
    (j : ℕ) (hj : j < 2 ^ d) : byPosition opened (others d opened) a b j = f j := by
  unfold byPosition
  by_cases h : j ∈ opened
  · have hi : opened.idxOf j < n := hn ▸ List.idxOf_lt_length_iff.mpr h
    simp only [List.contains_iff_mem, h, ↓reduceIte, atIdx, hi, ↓reduceDIte, ha]
    congr 1
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hn ▸ hi), Option.getD_some, List.getElem_idxOf]
  · have m : j ∈ others d opened := mem_others.mpr ⟨hj, h⟩
    have hi : (others d opened).idxOf j < n' := hn' ▸ List.idxOf_lt_length_iff.mpr m
    simp only [List.contains_iff_mem, h, ↓reduceIte, atIdx, hi, ↓reduceDIte, hb, Bool.false_eq_true]
    congr 1
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hn' ▸ hi), Option.getD_some, List.getElem_idxOf]

end Constructions.FlockTyped
