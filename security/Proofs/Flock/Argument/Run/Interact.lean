import evidence.Proofs.Reference.Interact

/-!
# Reading a list by a function that succeeds on every element
-/

namespace FlockArgument

/-- `mapM` of a function that succeeds on every element is `map`. -/
theorem mapM_some {α β : Type} {f : α → Option β} (g : α → β) : ∀ {l : List α}, (∀ a ∈ l, f a = some (g a)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    rw [List.mapM_cons, h a (List.mem_cons_self ..), mapM_some g fun b hb => h b (List.mem_cons_of_mem _ hb)]
    rfl

end FlockArgument
