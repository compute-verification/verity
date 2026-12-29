import constructions.PearlPlus.Sound

/-! The check accepts whenever the equations hold: the converse of `Tile.accepts_holds`, on the words
    of a ticket and of openings. What a refinement of a deployed check, or an honest run, must supply
    is then the equations alone. ONE execution; no assumption. -/
set_option autoImplicit false
namespace Constructions.PearlPlus

private theorem framesN_unframes : ∀ (fs : List (List Nat)) (fuel : Nat), (unframes fs).length ≤ fuel →
    framesN fuel (unframes fs) = some fs
  | [], _, _ => by simp [unframes, framesN]
  | f :: fs, 0, h => by simp [unframes] at h
  | f :: fs, fuel+1, h => by
    have rest : (unframes fs).length ≤ fuel := by
      simp only [unframes, List.flatMap_cons, List.length_cons, List.length_append] at h ⊢
      omega
    have ih := framesN_unframes fs fuel rest
    simp only [unframes, List.flatMap_cons, List.cons_append] at ih ⊢
    simp [framesN, ih]

/-- Sequences of words sent as lengths and words are read back. -/
theorem frames_unframes (fs : List (List Nat)) : frames (unframes fs) = some fs :=
  framesN_unframes fs _ (Nat.le_refl _)

/-- A ticket's words are read back as the ticket. -/
theorem readTicket_words (T : Ticket) : readTicket T.words = some T := by
  have calls : ∀ cs : List Call, (cs.map fun c => c.operand :: c.rootA :: c.shape).mapM readCall = some cs := by
    intro cs
    induction cs with
    | nil => rfl
    | cons c cs ih => simp [List.mapM_cons, readCall, ih]
  simp [readTicket, Ticket.words, frames_unframes, calls]

private theorem pairs_flat : ∀ l : List (List Nat × List Nat), pairs (l.flatMap fun r => [r.1, r.2]) = l
  | [] => rfl
  | r :: l => by simp [pairs, pairs_flat l]

private theorem length_flat (l : List (List Nat × List Nat)) : (l.flatMap fun r => [r.1, r.2]).length = 2 * l.length := by
  induction l with
  | nil => rfl
  | cons r l ih => simp [ih]; omega

/-- An opening's words are read back as the opening, at its own numbers of rows. -/
theorem readTileOpening_words (o : TileOpening) : readTileOpening o.a.length o.b.length o.words = some o := by
  simp only [readTileOpening, TileOpening.words, frames_unframes, Option.bind_some, List.flatMap_append]
  have la := length_flat o.a
  have lb := length_flat o.b
  rw [List.append_assoc, List.take_left' la, List.drop_left' la, List.take_left' lb,
    show 2 * o.a.length + 2 * o.b.length = ((o.a.flatMap fun r => [r.1, r.2]) ++ o.b.flatMap fun r => [r.1, r.2]).length by
      simp [la, lb],
    ← List.append_assoc, List.drop_left, pairs_flat, pairs_flat]

theorem opensAll_length {S : Scheme} {domain : List Nat} {root : Nat} : ∀ {is : List Nat}
    {os : List (List Nat × List Nat)}, opensAll S domain root is os = true → os.length = is.length
  | [], [], _ => rfl
  | i :: is, (v, π) :: os, h => by
    simp only [opensAll, Bool.and_eq_true] at h
    simp [opensAll_length h.2]
  | [], _ :: _, h => by simp [opensAll] at h
  | _ :: _, [], h => by simp [opensAll] at h

variable {S : Scheme}

/-- **A tile's check passes on an opening whose equation holds.** -/
theorem tileCheck_of_holds {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {o : TileOpening}
    {inBound : Bool} (h : Tile.Holds S roots salt T u o inBound) :
    tileCheck S roots salt T u o.words = some inBound := by
  obtain ⟨c, g, rootB, words, ht, hr, ha, hb, hp, hl, hrule, hw⟩ := h
  have read := readTileOpening_words o
  rw [opensAll_length ha, opensAll_length hb] at read
  simp [tileCheck, ht, hr, read, hp, ha, hb, hl, hrule, hw]

/-- Where every item of a list has its result, an item's partner among the results is its own. -/
theorem mem_zip_some {α β : Type} (f : α → Option β) : ∀ {l : List α} {os : List β}, l.map f = os.map some →
    ∀ x ∈ l.zip os, x.1 ∈ l ∧ f x.1 = some x.2
  | a :: l, o :: os, all, x, h => by
    simp only [List.map_cons, List.cons.injEq] at all
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨List.mem_cons_self, all.1⟩
    · exact (mem_zip_some f all.2 x h).imp (List.mem_cons_of_mem _) id

/-- An item paired with its image is of the list, and its partner is its image. -/
theorem mem_zip_map {α β : Type} (g : α → β) (l : List α) (x : α × β) (h : x ∈ l.zip (l.map g)) : x.1 ∈ l ∧ x.2 = g x.1 :=
  (mem_zip_some (some ∘ g) List.map_map.symm x h).imp id fun e => (Option.some.inj e).symm

theorem mapM_isSome {α β : Type} (f : α → Option β) (l : List α) (all : ∀ x ∈ l, (f x).isSome) :
    (l.mapM f).isSome :=
  Option.isSome_iff_exists.mpr ⟨l.attach.map fun x => (f x.1).get (all x.1 x.2), mapM_eq_some.mpr <| by
    simp [Function.comp_def]⟩

/-- **The check accepts when the equations hold.** On a ticket with tickets and one opening for each
    ticket the sample draws, each satisfying its tile's equation at the salt of the coin and the
    declared roots, the check of the ticket's words and the openings' words passes. -/
theorem checks_of_holds (roots : List Nat) (coin source : Nat) (T : Ticket) (os : List TileOpening)
    (ticketed : 0 < total S T) (each : os.length = (picks S T source).length)
    (hold : ∀ x ∈ (picks S T source).zip os, ∃ inBound, Tile.Holds S roots (S.salt coin roots) T x.1 x.2 inBound) :
    (checks S roots coin T.words source (unframes (os.map TileOpening.words))).isSome := by
  simp only [checks, readTicket_words, frames_unframes, Option.bind_eq_bind, Option.bind_some,
    List.length_map, ticketed, each, and_self, ite_true]
  refine mapM_isSome _ _ fun x mem => ?_
  rw [List.zip_map_right] at mem
  obtain ⟨y, my, rfl⟩ := List.mem_map.mp mem
  obtain ⟨b, eq⟩ := hold y my
  exact Option.isSome_iff_exists.mpr ⟨b, tileCheck_of_holds eq⟩

end Constructions.PearlPlus
