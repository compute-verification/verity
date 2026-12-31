module

/-! Indexing a concatenation by its list of block lengths. Empty blocks
    occupy an index in the list but no positions in the concatenation. -/

@[expose] public section
set_option autoImplicit false
namespace List

/-- The block containing a zero-based position, and its offset in that block. -/
def locate : List Nat → Nat → Option (Nat × Nat)
  | [], _ => none
  | n :: ns, u =>
    if u < n then some (0, u) else (locate ns (u - n)).map fun x => (x.1 + 1, x.2)

variable {ns : List Nat} {u i j n : Nat}

/-- Local coordinates are valid exactly when they lie in the indicated block
    and adding back the preceding lengths recovers the global position. -/
theorem locate_eq_some_iff :
    ns.locate u = some (i, j) ↔
      (∃ n, ns[i]? = some n ∧ j < n) ∧ u = (ns.take i).sum + j := by
  induction ns generalizing i u with
  | nil => simp [locate]
  | cons m ns ih =>
    by_cases h : u < m
    · cases i <;> simp [locate, h] <;> omega
    · cases i with
      | zero => simp [locate, h, Option.map_eq_some_iff]; omega
      | succ i =>
        have shift : u - m = (ns.take i).sum + j ↔ u = m + (ns.take i).sum + j := by omega
        simp [locate, h, Option.map_eq_some_iff, Prod.exists, ih, shift]

theorem locate_eq_none_iff : ns.locate u = none ↔ ns.sum ≤ u := by
  induction ns generalizing u with
  | nil => simp [locate]
  | cons n ns ih =>
    by_cases h : u < n <;> simp [locate, h, ih] <;> omega

theorem locate_lt_sum {x : Nat × Nat} (h : ns.locate u = some x) : u < ns.sum :=
  Nat.lt_of_not_ge fun le => by rw [locate_eq_none_iff.mpr le] at h; cases h

theorem locate_of_getElem? (h : ns[i]? = some n) (hj : j < n) :
    ns.locate ((ns.take i).sum + j) = some (i, j) :=
  locate_eq_some_iff.mpr ⟨⟨n, h, hj⟩, rfl⟩

theorem locate_of_getD (ns : List Nat) (hi : i < ns.length) (hj : j < ns.getD i 0) :
    ns.locate ((ns.take i).sum + j) = some (i, j) := by
  rw [getD_eq_getElem?_getD, getElem?_eq_getElem hi] at hj
  exact locate_of_getElem? (getElem?_eq_getElem hi) hj

theorem locate_bounds (h : ns.locate u = some (i, j)) :
    i < ns.length ∧ j < ns.getD i 0 := by
  obtain ⟨n, hn, lt⟩ := (locate_eq_some_iff.mp h).1
  exact ⟨(getElem?_eq_some_iff.mp hn).1, by simpa [getD_eq_getElem?_getD, hn] using lt⟩

/-- A lookup after concatenation can be performed in the original blocks. -/
theorem getElem?_flatMap_locate {α : Type _} {β : Type _} (f : α → List β) : ∀ (xs : List α) (u : Nat),
    (xs.flatMap f)[u]? = ((xs.map fun a => (f a).length).locate u).bind fun x =>
      xs[x.1]?.bind fun a => (f a)[x.2]?
  | [], _ => rfl
  | a :: xs, u => by
    rw [flatMap_cons, map_cons, locate]
    by_cases h : u < (f a).length
    · rw [getElem?_append_left h, ite_eq_left h]
      simp
    · rw [getElem?_append_right (by omega), ite_eq_right h, getElem?_flatMap_locate f xs]
      cases locate (xs.map fun a => (f a).length) (u - (f a).length) <;> simp

end List
