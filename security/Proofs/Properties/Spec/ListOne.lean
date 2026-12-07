module

public import Proofs.Properties.Spec.ListStep

/-!
# One step of the list's game and of the entry's

The move each game's step makes where the prover against entry `k` follows its plan at the list's state: the list's
step and the entry's make the same move inside entry `k`, or the entry's is its own message to no one or a wait while
the list's makes none inside entry `k`.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Core Properties.Spec.Loop

/-- Every place a real move's position starts at is after `k`. -/
def High (k : Nat) (a : Move) : Prop := ∀ j rest, a.position = j :: rest → k < j

theorem position_under (a : Move) (k : Nat) (h : real a = true) : (a.under k).position = k :: a.position := by
  cases a <;> simp_all [real, Move.under, Move.position]

theorem position_ne_nil (a : Move) (h : real a = true) : a.position ≠ [] := by
  cases a <;> simp_all [real, Move.position]

theorem under_strip (k : Nat) (m : Move) (h : inEntry k m = true) : (strip m).under k = m := by
  rcases m with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;>
    simp_all [inEntry, strip, Move.under]

theorem real_strip (m : Move) : real (strip m) = real m := by
  rcases m with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;> rfl

theorem real_eq_false_passes {a : Move} (h : passes a = true) : real a = false := by
  cases a <;> simp_all [passes, real]

theorem pick_first (a b : Move) (hb : real b = true) : pickOf true [(.verifier, a), (.prover, b)] = some (.prover, b) := by
  rw [pickOf_two]; simp [hb]

/-- Where the prover moves in entry `k` behind the order, the two steps make the same move inside the entry. -/
theorem pick_forward (k : Nat) (m aS aL : Move) (hm : real m = true) (hin : inEntry k m = true)
    (ha : (real aS = true ∧ aL = aS.under k) ∨ (real aS = false ∧ High k aL)) :
    ∃ q mv, pickOf false [(.verifier, aS), (.prover, strip m)] = some (q, mv) ∧
      pickOf false [(.verifier, aL), (.prover, m)] = some (q, mv.under k) := by
  have hs : real (strip m) = true := by rw [real_strip]; exact hm
  have hpm : m.position = k :: (strip m).position := by
    conv_lhs => rw [← under_strip k m hin]
    exact position_under _ _ hs
  rw [pickOf_two, pickOf_two]
  rcases ha with ⟨ha, rfl⟩ | ⟨ha, hH⟩
  · have hu : real (aS.under k) = true := by rw [real_under]; exact ha
    rw [hpm, position_under _ _ ha]
    by_cases hlt : (strip m).position < aS.position
    · refine ⟨.prover, strip m, by simp [ha, hs, hlt], ?_⟩
      simp [hu, hm, hlt, under_strip k m hin]
    · refine ⟨.verifier, aS, by simp [ha, hs, hlt], ?_⟩
      simp [hu, hm, hlt]
  · refine ⟨.prover, strip m, by simp [ha, hs], ?_⟩
    rw [under_strip k m hin]
    by_cases hr : real aL = true
    · obtain ⟨j, rest, hj⟩ : ∃ j rest, aL.position = j :: rest := by
        cases h : aL.position with
        | nil => exact absurd h (position_ne_nil _ hr)
        | cons j rest => exact ⟨j, rest, rfl⟩
      have hk := hH j rest hj
      have : m.position < aL.position := by
        rw [hpm, hj]; exact List.cons_lt_cons_iff.mpr (.inl hk)
      simp [hr, hm, this]
    · simp [hr, hm]

theorem position_inEntry (a : Move) (k : Nat) (h : inEntry k a = true) : ∃ rest, a.position = k :: rest := by
  rcases a with ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | ⟨_ | ⟨j, run⟩, _⟩ | _ | _ | _ <;>
    simp_all [inEntry, Move.position]

theorem high_of (k : Nat) (m : Move) (hin : inEntry k m = false) (hb : beats k m = false) : High k m := by
  intro j rest hj
  rcases m with ⟨_ | ⟨i, run⟩, place⟩ | ⟨_ | ⟨i, run⟩, place⟩ | ⟨_ | ⟨i, run⟩, place⟩ | _ | _ | _ <;>
    simp only [Move.position, List.nil_append, List.cons_append, List.cons.injEq, List.ne_cons_self] at hj <;>
    simp_all [inEntry, beats, Move.position] <;> omega

theorem pickOf_mem {first : Bool} {ms : List (Party × Move)} {q : Party} {mv : Move}
    (h : pickOf first ms = some (q, mv)) : (q, mv) ∈ ms := by
  have key : ∀ (l : List (Party × Move)) (init : Option (Party × Move)),
      (∀ x, init = some x → x ∈ ms) → (∀ x ∈ l, x ∈ ms) →
      ∀ x, l.foldl (init := init) (fun first next => match first with
        | some earlier => if next.2.position < earlier.2.position then some next else some earlier
        | none => some next) = some x → x ∈ ms := by
    intro l
    induction l with
    | nil => intro init hi _ x hx; exact hi x hx
    | cons a l ih =>
      intro init hi hl x hx
      refine ih _ ?_ (fun y hy => hl y (by simp [hy])) x hx
      intro y hy
      cases init with
      | none => cases hy; exact hl a (by simp)
      | some e =>
        simp only at hy
        split at hy
        · cases hy; exact hl a (by simp)
        · cases hy; exact hi _ rfl
  have hf : ∀ (l : List (Party × Move)), (∀ x ∈ l, x ∈ ms) → ∀ x, firstOf l = some x → x ∈ ms := by
    intro l hl x hx
    exact key _ none (by simp) (fun y hy => hl y (List.mem_of_mem_filter hy)) x hx
  unfold pickOf at h
  split at h
  · rcases ho : firstOf (ms.filter fun (p, _) => p == .prover) with _ | y
    · rw [ho] at h; exact hf ms (fun _ h => h) _ h
    · rw [ho] at h; cases h; exact hf _ (fun y hy => List.mem_of_mem_filter hy) _ ho
  · exact hf ms (fun _ h => h) _ h

/-- Where entry `k`'s verifier moves and the prover moves behind it, both steps make the verifier's move. -/
theorem pick_low (k : Nat) (m aS : Move) (hm : real m = true → High k m) (ha : real aS = true) (f : Bool)
    (hf : real m = true → f = false) :
    pickOf false [(.verifier, aS), (.prover, .wait (some 0) [])] = some (.verifier, aS) ∧
      pickOf f [(.verifier, aS.under k), (.prover, m)] = some (.verifier, aS.under k) := by
  have hu : real (aS.under k) = true := by rw [real_under]; exact ha
  have hw : real (Move.wait (some 0) []) = false := rfl
  refine ⟨by rw [pickOf_two]; simp [ha, hw], ?_⟩
  rw [pickOf_two]
  by_cases hr : real m = true
  · obtain ⟨j, rest, hj⟩ : ∃ j rest, m.position = j :: rest := by
      cases h : m.position with
      | nil => exact absurd h (position_ne_nil _ hr)
      | cons j rest => exact ⟨j, rest, rfl⟩
    have hk := hm hr j rest hj
    have : ¬ m.position < (aS.under k).position := by
      rw [hj, position_under _ _ ha, List.cons_lt_cons_iff]; omega
    simp [hu, hr, hf hr, this]
  · simp [hu, hr]

/-- Where the list verifier moves in an entry before `k`, the list's step makes a move outside entry `k`. -/
theorem pick_junk_below (k : Nat) (m aL : Move) (f : Bool) (ha : real aL = true)
    (hj : ∃ j rest, aL.position = j :: rest ∧ j < k) (hm : ¬ (real m = true ∧ inEntry k m = true ∧ f = true)) :
    ∃ q mv, pickOf f [(.verifier, aL), (.prover, m)] = some (q, mv) ∧ inEntry k mv = false := by
  obtain ⟨j, rest, hjp, hjk⟩ := hj
  have haL : inEntry k aL = false := by
    by_contra h
    obtain ⟨r, hr⟩ := position_inEntry aL k (by simpa using h)
    rw [hjp] at hr; cases hr; omega
  rw [pickOf_two]
  by_cases hr : real m = true
  · by_cases hfm : f = true
    · have : inEntry k m = false := by simpa [hr, hfm] using hm
      exact ⟨.prover, m, by simp [hr, hfm], this⟩
    · by_cases hlt : m.position < aL.position
      · refine ⟨.prover, m, by simp [hr, hfm, ha, hlt], ?_⟩
        by_contra h
        obtain ⟨r, hr'⟩ := position_inEntry m k (by simpa using h)
        rw [hr', hjp, List.cons_lt_cons_iff] at hlt
        omega
      · exact ⟨.verifier, aL, by simp [hr, hfm, ha, hlt], haL⟩
  · exact ⟨.verifier, aL, by simp [hr, ha], haL⟩

/-- Where the prover's move outside entry `k` comes first or before every move inside the entry, the list's step
makes it. -/
theorem pick_junk_beats (k : Nat) (m aS aL : Move) (f : Bool) (hr : real m = true) (hin : inEntry k m = false)
    (hfb : f = true ∨ beats k m = true)
    (ha : (real aS = true ∧ aL = aS.under k) ∨ (real aS = false ∧ High k aL)) :
    pickOf f [(.verifier, aL), (.prover, m)] = some (.prover, m) := by
  rw [pickOf_two]
  rcases hfb with hf | hb
  · simp [hf, hr]
  · have hpos : ∀ j rest, aL.position = j :: rest → (j = k ∧ rest ≠ []) ∨ k < j → m.position < aL.position := by
      intro j rest hj hc
      unfold beats at hb
      cases hm : m.position with
      | nil => exact absurd hm (position_ne_nil _ hr)
      | cons i r =>
        rw [hm] at hb
        rw [hj, List.cons_lt_cons_iff]
        have hb' : i < k ∨ (i = k ∧ r = []) := by
          by_cases hik : i < k
          · exact .inl hik
          · right
            cases r with
            | nil => simp at hb; exact ⟨by omega, rfl⟩
            | cons _ _ => simp at hb; omega
        rcases hb' with hb | ⟨rfl, rfl⟩
        · rcases hc with ⟨rfl, _⟩ | hc
          · exact .inl hb
          · exact .inl (by omega)
        · rcases hc with ⟨rfl, hc⟩ | hc
          · cases rest with
            | nil => exact absurd rfl hc
            | cons _ _ => exact .inr ⟨rfl, List.nil_lt_cons _ _⟩
          · exact .inl hc
    by_cases hra : real aL = true
    · have hlt : m.position < aL.position := by
        rcases ha with ⟨haS, rfl⟩ | ⟨_, hH⟩
        · exact hpos k aS.position (position_under _ _ haS) (.inl ⟨rfl, position_ne_nil _ haS⟩)
        · cases hp : aL.position with
          | nil => exact absurd hp (position_ne_nil _ hra)
          | cons j rest => rw [← hp]; exact hpos j rest hp (.inr (hH j rest hp))
      simp [hr, hra, hlt]
    · simp [hr, hra]

end Core.Spec.ListSim
