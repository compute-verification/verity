import evidence.Proofs.Reference.Interact

/-!
# A run from its entries

The forward converse of `interact_entry`: a history whose every entry is what its round dispatches on the
entries before it is the run. An entry may be absent (`none`); the rounds that read it then dispatch on an
absent message, as Core's loop does. Candidate for Core's `Interact.lean`.
-/

set_option autoImplicit false

namespace Rounds

variable {I : Inputs} {reply : Reply I}

/-- **A history whose every entry is its round's dispatch on the entries before it is the fold's.** The
converse of `fold_entry`. -/
theorem fold_of_entries : ∀ (g : Protocol I) (h m : History), m.size = h.size + g.length →
    (∀ i, i < h.size → m[i]? = h[i]?) →
    (∀ (k : Nat) (lt : k < g.length), ∃ x,
      g[k].dispatch (reply (h.size + k) g[k]) (fun i => if i < h.size + k then m[i]?.join else none) = .ok x ∧
        m[h.size + k]? = some x) →
    g.foldlM (Protocol.step reply) h = .ok m
  | [], h, m, size, keep, _ => by
    have : m = h := by
      apply Array.ext_getElem?
      intro i
      by_cases hi : i < h.size
      · exact keep i hi
      · rw [Array.getElem?_eq_none (by simp at size; omega), Array.getElem?_eq_none (by omega)]
    rw [this]; rfl
  | r :: g, h, m, size, keep, entries => by
    obtain ⟨x, sent, at_⟩ := entries 0 (by simp)
    have same : (fun i => if i < h.size + 0 then m[i]?.join else none) = fun i => h[i]?.join := by
      funext i
      by_cases hi : i < h.size
      · rw [Nat.add_zero, ite_eq_left hi, keep i hi]
      · rw [Nat.add_zero, ite_eq_right hi, Array.getElem?_eq_none (by omega)]; rfl
    rw [List.getElem_cons_zero, same, Nat.add_zero] at sent
    rw [List.foldlM_cons]
    have step : Protocol.step reply h r = .ok (h.push x) := by unfold Protocol.step; rw [sent]; rfl
    rw [step]
    refine fold_of_entries g (h.push x) m (by rw [Array.size_push, size, List.length_cons]; omega) (fun i hi => ?_)
      fun k lt => ?_
    · rw [Array.size_push] at hi
      by_cases lt : i < h.size
      · rw [keep i lt, Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]
      · obtain rfl : i = h.size := by omega
        rw [Array.getElem?_push_size]
        simpa using at_
    · obtain ⟨y, sent', at'⟩ := entries (k + 1) (by simpa using lt)
      rw [Array.size_push, show h.size + 1 + k = h.size + (k + 1) by omega]
      exact ⟨y, by simpa using sent', at'⟩

/-- **A valid protocol's run is the history whose every entry is its round's dispatch on the entries before
it.** The converse of `interact_entry`. -/
theorem interact_of_entries {g : Protocol I} {m : History} (valid : g.valid = true) (size : m.size = g.length)
    (entries : ∀ (k : Nat) (lt : k < g.length), ∃ x,
      g[k].dispatch (reply k g[k]) (fun i => if i < k then m[i]?.join else none) = .ok x ∧ m[k]? = some x) :
    Protocol.interact g reply = .ok m := by
  unfold Protocol.interact
  rw [valid]
  exact fold_of_entries g #[] m (by simpa using size) (fun i hi => absurd hi (by simp)) (by simpa using entries)

end Rounds

namespace FlockArgument

/-- A list read whole: where each element reads, the list reads as its map. -/
theorem mapM_some {α β : Type} {f : α → Option β} (g : α → β) : ∀ {l : List α}, (∀ a ∈ l, f a = some (g a)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    rw [List.mapM_cons, h a (List.mem_cons_self ..), mapM_some g fun b hb => h b (List.mem_cons_of_mem _ hb)]
    rfl

end FlockArgument
