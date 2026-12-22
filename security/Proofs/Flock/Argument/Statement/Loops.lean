import Proofs.Flock.Soundness.ExecCheck

/-!
# Loops and traversals of the executable's monad, read back

What a `forIn`, a `mapM` or a guard of `Flock.V` that returned says of its result: a loop as a fold
(`forIn_list_fold`), a fold's invariant (`foldl_inv`, `foldl_size`), a guard that passed (`ite_else_throw`,
`ite_then_throw`), a traversal's results (`mapM_mem`, `mapM_map`, `mapM_id_get`), and writes of a run of cells
(`fold_set`, `forIn_set`).
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness

/-- A loop that finished, each step `g`: every element has `P`, and the state is the fold of `g`. -/
theorem forIn_list_fold {α β ε : Type} {l : List α} {b v : β} {f : α → β → Except ε (ForInStep β)}
    {g : α → β → β} {P : α → Prop} (hf : ∀ a ∈ l, ∀ s t, f a s = .ok t → t = .yield (g a s) ∧ P a)
    (h : forIn l b f = .ok v) : (∀ a ∈ l, P a) ∧ v = l.foldl (fun s a => g a s) b := by
  induction l generalizing b with
  | nil =>
    rw [List.forIn_nil] at h
    cases h
    exact ⟨fun a ha => (by cases ha), rfl⟩
  | cons x l ih =>
    rw [List.forIn_cons] at h
    obtain ⟨t, ht, h⟩ := except_bind_ok h
    obtain ⟨rfl, hx⟩ := hf x List.mem_cons_self b t ht
    obtain ⟨hl, hv⟩ := ih (fun a ha => hf a (List.mem_cons_of_mem _ ha)) h
    exact ⟨fun a ha => by rcases List.mem_cons.1 ha with rfl | ha; exacts [hx, hl a ha], hv⟩

/-- A fold of steps that keep an array's size keeps it. -/
theorem foldl_size {α γ : Type} {g : α → Array γ → Array γ} (hg : ∀ a s, (g a s).size = s.size) (l : List α)
    (b : Array γ) : (l.foldl (fun s a => g a s) b).size = b.size := by
  induction l generalizing b with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih, hg]

/-- The options a list of options holds, when it holds no `none`, are as many as the list. -/
theorem mapM_id_length {α : Type} : ∀ {l : List (Option α)} {r : List α}, l.mapM id = some r → r.length = l.length
  | [], r, h => by cases h; rfl
  | none :: l, r, h => by simp [List.mapM_cons] at h
  | some a :: l, r, h => by
      rw [List.mapM_cons] at h
      rcases hl : l.mapM id with _ | r' <;> rw [hl] at h
      · cases h
      · cases h
        exact congrArg (· + 1) (mapM_id_length hl)

/-- An invariant of every step of a fold holds of the fold. -/
theorem foldl_inv {α β : Type} {g : α → β → β} (Q : β → Prop) :
    ∀ (l : List α) (b : β), Q b → (∀ a ∈ l, ∀ s, Q s → Q (g a s)) → Q (l.foldl (fun s a => g a s) b)
  | [], _, hb, _ => hb
  | a :: l, b, hb, h =>
    foldl_inv Q l (g a b) (h a List.mem_cons_self b hb) fun a' ha' => h a' (List.mem_cons_of_mem _ ha')

/-- The options a list of options holds, when it holds no `none`, are its entries. -/
theorem mapM_id_get {α : Type} : ∀ {l : List (Option α)} {r : List α}, l.mapM id = some r →
    ∀ i (h : i < r.length), l[i]? = some (some r[i])
  | [], r, h, i, hi => by cases h; cases hi
  | none :: l, r, h, i, hi => by simp [List.mapM_cons] at h
  | some a :: l, r, h, i, hi => by
      rw [List.mapM_cons] at h
      rcases hl : l.mapM id with _ | r' <;> rw [hl] at h
      · cases h
      · cases h
        cases i with
        | zero => rfl
        | succ i => exact mapM_id_get hl i (Nat.lt_of_succ_lt_succ hi)

/-- Bit `b` of word `w` of sixteen positions a column. -/
theorem flatMap_get16 : ∀ (cols : List ℕ) (w b : ℕ) (hw : w < cols.length), b < 16 →
    (cols.flatMap fun col => (List.range 16).map (col + ·))[16 * w + b]? = some (cols[w] + b)
  | [], w, b, hw, _ => by cases hw
  | c :: cols, 0, b, _, hb => by
      rw [List.flatMap_cons, List.getElem?_append_left (by simpa using hb), List.getElem?_map,
        List.getElem?_range (by omega)]
      simp
  | c :: cols, w + 1, b, hw, hb => by
      rw [List.flatMap_cons, List.getElem?_append_right (by simp; omega)]
      have e : 16 * (w + 1) + b - ((List.range 16).map (c + ·)).length = 16 * w + b := by simp; omega
      rw [e, flatMap_get16 cols w b (Nat.lt_of_succ_lt_succ hw) hb]
      rfl

/-- A check that throws where it fails passed. -/
theorem ite_else_throw {γ β : Type} {c : Prop} [Decidable c] {e : String} {f : γ → Except String β}
    {x : Except String β} {v : β} (h : (if c then x else ((throw e : Except String γ) >>= f)) = .ok v) :
    c ∧ x = .ok v := by
  by_cases hc : c
  · rw [ite_eq_left hc] at h; exact ⟨hc, h⟩
  · rw [ite_eq_right hc] at h; cases h

/-- A refusal that throws where it holds did not hold. -/
theorem ite_then_throw {γ β : Type} {c : Prop} [Decidable c] {e : String} {f : γ → Except String β}
    {x : Except String β} {v : β} (h : (if c then ((throw e : Except String γ) >>= f) else x) = .ok v) :
    ¬c ∧ x = .ok v := by
  by_cases hc : c
  · rw [ite_eq_left hc] at h; cases h
  · rw [ite_eq_right hc] at h; exact ⟨hc, h⟩

/-- Writing a run of `n` cells from `c`: the cells in the array hold the run, the others what they held. -/
theorem fold_set {α : Type} (v : ℕ → α) (c n : ℕ) (s : Array α) :
    ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s).size = s.size ∧
    ∀ r, ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s)[r]? =
      if c ≤ r ∧ r < c + n ∧ r < s.size then some (v (r - c)) else s[r]? := by
  induction n with
  | zero => exact ⟨rfl, fun r => by rw [ite_eq_right (by omega)]; rfl⟩
  | succ n ih =>
    obtain ⟨h1, h2⟩ := ih
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Array.set!_eq_setIfInBounds]
    refine ⟨by rw [Array.size_setIfInBounds, h1], fun r => ?_⟩
    by_cases hr : c + n = r
    · subst hr
      rw [Array.getElem?_setIfInBounds_self, h1]
      by_cases hs : c + n < s.size
      · rw [ite_eq_left hs, ite_eq_left ⟨by omega, by omega, hs⟩, Nat.add_sub_cancel_left]
      · rw [ite_eq_right hs, ite_eq_right (by omega), Array.getElem?_eq_none (by omega)]
    · rw [Array.getElem?_setIfInBounds_ne hr, h2]
      by_cases hc : c ≤ r ∧ r < c + n ∧ r < s.size
      · rw [ite_eq_left hc, ite_eq_left ⟨hc.1, by omega, hc.2.2⟩]
      · rw [ite_eq_right hc, ite_eq_right (by omega)]

/-- The loop that writes a run of cells is the fold that writes them. -/
theorem forIn_set {α : Type} (v : ℕ → α) (c n : ℕ) (s : Array α) :
    forIn (m := Except String) [:n] s (fun t s => pure (ForInStep.yield (s.set! (c + t) (v t)))) =
      .ok ((List.range n).foldl (fun s t => s.set! (c + t) (v t)) s) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl]
  simp [Std.Legacy.Range.size, List.range_eq_range']
  rfl

/-- The pair of two arrays' entries at an index of both is in their zip. -/
theorem mem_zip {α β : Type} [Inhabited α] [Inhabited β] (xs : Array α) (ys : Array β) {j : ℕ} (hx : j < xs.size)
    (hy : j < ys.size) : (xs[j]!, ys[j]!) ∈ (xs.zip ys).toList := by
  have hlen : j < (xs.zip ys).toList.length := by simp; omega
  have := List.getElem_mem hlen
  simpa [getElem!_pos xs j hx, getElem!_pos ys j hy] using this

/-- Every result of a traversal that finished is its function's at an element of the list. -/
theorem mapM_mem {α β ε : Type} {f : α → Except ε β} :
    ∀ {l : List α} {l' : List β}, l.mapM f = .ok l' → ∀ y ∈ l', ∃ x ∈ l, f x = .ok y
  | [], l', h, y, hy => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h; cases hy
  | a :: l, l', h, y, hy => by
      rw [List.mapM_cons] at h
      obtain ⟨b, hb, h⟩ := except_bind_ok h
      obtain ⟨bs, hbs, h⟩ := except_bind_ok h
      obtain rfl := Except.ok.inj h
      rcases List.mem_cons.1 hy with rfl | hy
      · exact ⟨a, List.mem_cons_self, hb⟩
      · obtain ⟨x, hx, hf⟩ := mapM_mem hbs y hy
        exact ⟨x, List.mem_cons_of_mem _ hx, hf⟩

/-- A traversal that finished, read through a view `g` its function fixes, is a map. -/
theorem mapM_map {α β γ ε : Type} {f : α → Except ε β} {g : β → γ} {f' : α → γ}
    (hf : ∀ x y, f x = .ok y → g y = f' x) :
    ∀ {l : List α} {l' : List β}, l.mapM f = .ok l' → l'.map g = l.map f'
  | [], l', h => by
      simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst h; rfl
  | a :: l, l', h => by
      rw [List.mapM_cons] at h
      obtain ⟨b, hb, h⟩ := except_bind_ok h
      obtain ⟨bs, hbs, h⟩ := except_bind_ok h
      obtain rfl := Except.ok.inj h
      rw [List.map_cons, List.map_cons, hf a b hb, mapM_map hf hbs]

end FlockArgument
