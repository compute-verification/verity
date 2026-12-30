module

/-!
# Lists and arrays read by a partial function

`bind_eq_ok_iff`: a step into `Except` succeeds exactly when its two parts do. What more than one construction reads of
`List.lookup`, and of `mapM` into `Option` and `Except`: it succeeds exactly when every element does, index by index.
-/

@[expose] public section

namespace Verity.Constructions

variable {ε α β : Type}

/-- A step that succeeds is its first part's result, passed on. -/
theorem bind_eq_ok_iff {x : Except ε α} {f : α → Except ε β} {b : β} :
    x >>= f = .ok b ↔ ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x <;> simp [bind, Except.bind]

theorem mem_of_lookup [BEq α] [LawfulBEq α] {l : List (α × β)} {k : α} {v : β} (h : l.lookup k = some v) : (k, v) ∈ l := by
  obtain ⟨_, _, rfl, -⟩ := List.lookup_eq_some_iff.1 h
  simp

theorem mapM_eq_some_iff {f : α → Option β} : ∀ {l : List α} {l' : List β}, l.mapM f = some l' ↔
    ∃ h : l'.length = l.length, ∀ i (hi : i < l.length), f l[i] = some (l'[i]'(h ▸ hi))
  | [], l' => by simp [eq_comm]
  | a :: l, [] => by
    rw [List.mapM_cons]
    cases f a <;> cases l.mapM f <;> simp
  | a :: l, b :: l' => by
    simp [List.mapM_cons, Option.bind_eq_some_iff, mapM_eq_some_iff, Nat.forall_lt_succ_left']

theorem mapM_eq_ok_iff {f : α → Except ε β} : ∀ {l : List α} {l' : List β}, l.mapM f = .ok l' ↔
    ∃ h : l'.length = l.length, ∀ i (hi : i < l.length), f l[i] = .ok (l'[i]'(h ▸ hi))
  | [], l' => by simp [pure, Except.pure, eq_comm]
  | a :: l, [] => by
    rw [List.mapM_cons]
    cases f a <;> cases l.mapM f <;> simp [bind, Except.bind, pure, Except.pure]
  | a :: l, b :: l' => by
    have ih := mapM_eq_ok_iff (f := f) (l := l) (l' := l')
    rw [List.mapM_cons]
    cases ha : f a <;> cases hl : l.mapM f <;> rw [hl] at ih <;>
      simp_all [bind, Except.bind, pure, Except.pure, Nat.forall_lt_succ_left']

theorem mapM_range {f : Nat → Except ε β} {n : Nat} {l : Array β} :
    (Array.range n).mapM f = .ok l ↔ ∃ h : l.size = n, ∀ i (hi : i < n), f i = .ok (l[i]'(h ▸ hi)) := by
  have e : (Array.range n).mapM f = .ok l ↔ (List.range n).mapM f = .ok l.toList := by
    rw [Array.mapM_eq_mapM_toList, Array.toList_range]
    cases (List.range n).mapM f <;> simp [Functor.map, Except.map, ← Array.toList_inj]
  simp [e, mapM_eq_ok_iff]

end Verity.Constructions
