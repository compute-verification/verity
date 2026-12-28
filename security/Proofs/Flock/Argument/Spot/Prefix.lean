import security.Proofs.Protocols.Strategy

/-!
# Two runs of one graph agree as far as their replies do

A statement about TWO executions of one graph on the same inputs, against any two reply tables, on Core's execution.
Nothing here is about Flock or SPOT. If the second run gives, entry by entry, the replies of a prefix `P` of the
first run's log, then `P` is a prefix of the second run's log, and the entry after `P` is in both runs the same turn
on the same arguments (`play_prefix`): what a party is delivered is fixed by the replies before it.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution

variable {I : Inputs} {X Y : Type}

/-- Two log entries that are the same turn on the same arguments, or the same choice; the replies may differ. -/
def Alike : Delivery → Delivery → Prop
  | .turn i q xs _, .turn i' q' xs' _ => i = i' ∧ q = q' ∧ xs = xs'
  | .choice ps b, .choice ps' b' => ps = ps' ∧ b = b'
  | _, _ => False

/-- The second computation repeats the first while the first stays inside `P`, and where the first leaves `P` both
append to `P` an entry for the same turn. -/
private structure Track (P L L' : Log) (w w' : StateM Log X) : Prop where
  grows : ∀ h, h <+: (w.run h).2
  grows' : ∀ h, h <+: (w'.run h).2
  same : ∀ h, (w.run h).2 <+: P → (w'.run h).2 <+: L' → w'.run h = w.run h
  cross : ∀ h, h <+: P → (w.run h).2 <+: L → (w'.run h).2 <+: L' → ¬(w.run h).2 <+: P →
    ∃ e e', P ++ [e] <+: (w.run h).2 ∧ P ++ [e'] <+: (w'.run h).2 ∧ Alike e e'

variable {P L L' : Log}

private theorem Track.pure (x : X) : Track P L L' (pure x) (pure x) :=
  ⟨fun _ => List.prefix_refl _, fun _ => List.prefix_refl _, fun _ _ _ => rfl, fun _ inP _ _ out => absurd inP out⟩

private theorem Track.bind {w w' : StateM Log X} {f f' : X → StateM Log Y} (a : Track P L L' w w')
    (b : ∀ x, Track P L L' (f x) (f' x)) : Track P L L' (w >>= f) (w' >>= f') where
  grows h := (a.grows h).trans ((b _).grows _)
  grows' h := (a.grows' h).trans ((b _).grows' _)
  same h inside inside' := by
    have first : w'.run h = w.run h :=
      a.same h (((b _).grows _).trans inside) (((b _).grows' _).trans inside')
    change (f' (w'.run h).1).run (w'.run h).2 = (f (w.run h).1).run (w.run h).2
    change ((f' (w'.run h).1).run (w'.run h).2).2 <+: L' at inside'
    rw [first] at inside' ⊢
    exact (b _).same _ inside inside'
  cross h start inside inside' out := by
    change ((f (w.run h).1).run (w.run h).2).2 <+: L at inside
    change ((f' (w'.run h).1).run (w'.run h).2).2 <+: L' at inside'
    change ¬((f (w.run h).1).run (w.run h).2).2 <+: P at out
    change ∃ e e', P ++ [e] <+: ((f (w.run h).1).run (w.run h).2).2 ∧
      P ++ [e'] <+: ((f' (w'.run h).1).run (w'.run h).2).2 ∧ Alike e e'
    by_cases early : (w.run h).2 <+: P
    · have first : w'.run h = w.run h := a.same h early (((b _).grows' _).trans inside')
      rw [first] at inside' ⊢
      exact (b _).cross _ early inside inside' out
    · obtain ⟨e, e', pre, pre', alike⟩ :=
        a.cross h start (((b _).grows _).trans inside) (((b _).grows' _).trans inside') early
      exact ⟨e, e', pre.trans ((b _).grows _), pre'.trans ((b _).grows' _), alike⟩

/-- Past a prefix `h` of `P`, an entry of a log that holds `P` and is not inside `P` comes right after `P`. -/
private theorem at_end {h : Log} {e : Delivery} (whole : P <+: L) (start : h <+: P) (inside : h ++ [e] <+: L)
    (out : ¬h ++ [e] <+: P) : P = h := by
  rcases List.prefix_or_prefix_of_prefix whole inside with le | le
  · rcases List.prefix_concat_iff.mp le with eq | short
    · exact absurd (eq ▸ List.prefix_refl _) out
    · exact List.IsPrefix.eq_of_length_le short (start.length_le)
  · exact absurd le out

private theorem track_iterate {S : Type} {n : Nat}
    {f f' : Fin n → (S ⊕ X → Option Message) → StateM Log (S ⊕ Y → Option Message)}
    (ok : ∀ i x, Track P L L' (f i x) (f' i x)) (x : Dataflow.Batch S n X → Option Message) :
    Track P L L' (Dataflow.iterateM f x) (Dataflow.iterateM f' x) := by
  induction n with
  | zero => exact Track.pure _
  | succ n ih =>
    simp only [Dataflow.iterateM]
    exact (ok 0 _).bind fun _ => (ih (fun i => ok i.succ) _).bind fun _ => Track.pure _

/-- **Two runs of one graph agree as far as their replies do.** `P` is a prefix of the log of Core's run of `g`
against the table `a`. If the run against `a'` gives the replies of `P` (`agree`: an entry of its log at a place of
`P`, for the same turn on the same arguments, is `P`'s entry), then `P` is a prefix of its log too, and the entry
after `P` in the first run, if there is one, is in the second run the same turn on the same arguments. -/
theorem play_prefix (a a' : Answers I) (g : Dataflow (Action I) WireFn X Y) (x : X → Option Message) (P : Log)
    (inside : P <+: ((play a g x).run []).2)
    (agree : ∀ (h : Log) (e e' : Delivery), h ++ [e] <+: P → h ++ [e'] <+: ((play a' g x).run []).2 → Alike e e' →
      e' = e) :
    P <+: ((play a' g x).run []).2 ∧
      ∀ e, P ++ [e] <+: ((play a g x).run []).2 → ∃ e', P ++ [e'] <+: ((play a' g x).run []).2 ∧ Alike e e' := by
  have step : ∀ {n : Nat} (op : Action I n) (args : Option (List Message)),
      Track P ((play a g x).run []).2 ((play a' g x).run []).2 (record a op args) (record a' op args) :=
    fun op args =>
    { grows := fun h => List.prefix_append _ _
      grows' := fun h => List.prefix_append _ _
      same := fun h inP inL' => by
        have eq := agree h _ _ inP inL' ⟨rfl, rfl, rfl⟩
        have reply : answer a' (nextTurn h op.party) op args = answer a (nextTurn h op.party) op args := by
          injection eq
        change (answer a' _ op args, h ++ [.turn _ op.party args (answer a' _ op args)]) =
          (answer a _ op args, h ++ [.turn _ op.party args (answer a _ op args)])
        rw [reply]
      cross := fun h start inL _ out => by
        obtain rfl := at_end inside start inL out
        exact ⟨_, _, List.prefix_refl _, List.prefix_refl _, rfl, rfl, rfl⟩ }
  have chosen : ∀ (ps : List Party) (b : Option Bool),
      Track P ((play a g x).run []).2 ((play a' g x).run []).2 (select ps b) (select ps b) := fun ps b =>
    { grows := fun h => List.prefix_append _ _
      grows' := fun h => List.prefix_append _ _
      same := fun _ _ _ => rfl
      cross := fun h start inL _ out => by
        obtain rfl := at_end inside start inL out
        exact ⟨_, _, List.prefix_refl _, List.prefix_refl _, rfl, rfl⟩ }
  have all : ∀ {X Y : Type} (k : Dataflow (Action I) WireFn X Y) (z : X → Option Message),
      Track P ((play a g x).run []).2 ((play a' g x).run []).2 (play a k z) (play a' k z) := by
    intro X Y k z
    unfold play interactFlow
    induction k with
    | ret => exact Track.pure _
    | apply op args rest ih =>
      simp only [Dataflow.foldM]
      exact (step _ _).bind fun _ => ih _
    | letMany f args rest ih =>
      simp only [Dataflow.foldM, localResults]
      split <;> exact (Track.pure _).bind fun _ => ih _
    | cond b t e rest it ie ih =>
      simp only [Dataflow.foldM, branch]
      refine Track.bind ((chosen _ _).bind fun _ => ?_) fun _ => ih _
      cases selectorBit (z b) with
      | none => exact Track.pure _
      | some v => cases v <;> first | exact it z | exact ie z
    | loop body args rest it ih =>
      simp only [Dataflow.foldM]
      exact (track_iterate it _).bind fun _ => ih _
  have whole := all g x
  by_cases full : ((play a g x).run []).2 <+: P
  · have eq := whole.same [] full (List.prefix_refl _)
    have same : P = ((play a g x).run []).2 := List.IsPrefix.eq_of_length_le inside full.length_le
    refine ⟨by rw [eq]; exact inside, fun e more => ?_⟩
    have := more.length_le
    rw [← same] at this
    simp at this
    omega
  · obtain ⟨e₀, e₀', pre, pre', alike⟩ :=
      whole.cross [] List.nil_prefix (List.prefix_refl _) (List.prefix_refl _) full
    refine ⟨(List.prefix_append _ _).trans pre', fun e more => ⟨e₀', pre', ?_⟩⟩
    have eq : P ++ [e] = P ++ [e₀] :=
      List.IsPrefix.eq_of_length_le
        ((List.prefix_or_prefix_of_prefix more pre).elim id fun le =>
          (List.IsPrefix.eq_of_length_le le (by simp)).symm ▸ List.prefix_refl _) (by simp)
    obtain rfl : e = e₀ := by simpa using eq
    exact alike

end FlockArgument.Spot
