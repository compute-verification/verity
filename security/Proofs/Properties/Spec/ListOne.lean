module

public import Proofs.Properties.Spec.ListStep

/-!
# One step of the list's game and of the entry's

The move each game's step makes where the prover against entry `k` follows its plan at the list's state: the list's
step and the entry's make the same move inside entry `k`, or the entry's is its own message to no one or a wait while
the list's makes none inside entry `k`. `one_step` is the simulation one step on, coin for coin: where both steps go
on, the simulation relates the next states (`Rel`), the entry's prover's device having flipped the list verifier's
bytes and the list prover's side by side.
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

theorem passes_of_real {a : Move} (h : real a = true) : passes a = false := by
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

theorem firstAt_zipIdx_some {α : Type*} (g : α → Nat → Move) (l : List α) (j : Nat) (a : Move) :
    firstAt ((l.zipIdx).map fun (e, j) => (j, g e j)) = some (j, a) ↔
      ∃ h : j < l.length, a = g l[j] j ∧ passes a = false ∧ ∀ i (hi : i < j), passes (g l[i] i) = true := by
  unfold firstAt
  rw [List.find?_eq_some_iff_getElem]
  constructor
  · rintro ⟨hp, i, hi, he, hall⟩
    simp only [List.length_map, List.length_zipIdx] at hi
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    refine ⟨hi, rfl, by simpa using hp, fun i' hi' => ?_⟩
    have := hall i' hi'
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add] at this
    simpa using this
  · rintro ⟨h, rfl, hp, hall⟩
    refine ⟨by simpa using hp, j, by simpa using h, by simp, fun i' hi' => ?_⟩
    simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
    simpa using hall i' hi'

theorem firstAt_zipIdx_none {α : Type*} (g : α → Nat → Move) (l : List α) :
    firstAt ((l.zipIdx).map fun (e, j) => (j, g e j)) = none ↔ ∀ i (hi : i < l.length), passes (g l[i] i) = true := by
  unfold firstAt
  rw [List.find?_eq_none]
  constructor
  · intro h i hi
    have := h (i, g l[i] i) (List.mem_map.mpr ⟨(l[i], i), List.mem_zipIdx_iff_getElem?.mpr (by simp [hi]), rfl⟩)
    simpa using this
  · rintro h ⟨j, a⟩ hm
    obtain ⟨⟨e, i⟩, he, hx⟩ := List.mem_map.mp hm
    simp only [Prod.mk.injEq] at hx
    obtain ⟨rfl, rfl⟩ := hx
    obtain ⟨hi, rfl⟩ : ∃ hi : i < l.length, e = l[i] := by
      have := List.mem_zipIdx_iff_getElem?.mp he
      rw [List.getElem?_eq_some_iff] at this
      obtain ⟨hi, h2⟩ := this
      exact ⟨hi, h2.symm⟩
    simpa using h i hi

theorem deviceAt_rand (device : Party → Nat → Device) (σ : State) (p : Party) (r : Nat → Option ByteArray) :
    deviceAt device σ p r = { deviceAt device σ p (fun _ => none) with randomness := r } := rfl

theorem build_passes (S : Spec) (pp : S.Params) (x : S.Statement) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (h : passes (build S pp .verifier x () held { d with randomness := fun _ => none }) = true) :
    build S pp .verifier x () held { d with randomness := r } =
      build S pp .verifier x () held { d with randomness := fun _ => none } :=
  walk_randomness d r _ _ _ _ _ _ h

theorem build_rand (S : Spec) (pp : S.Params) (x : S.Statement) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (h : ∀ n, build S pp .verifier x () held { d with randomness := fun _ => none } ≠ .flip n) :
    build S pp .verifier x () held { d with randomness := r } =
      build S pp .verifier x () held { d with randomness := fun _ => none } :=
  walk_randomness' d r _ _ _ _ _ _ h

theorem build_flip (S : Spec) (pp : S.Params) (x : S.Statement) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (n : Nat)
    (h : build S pp .verifier x () held { d with randomness := fun _ => none } = .flip n) (hr : (r n).isSome) :
    real (build S pp .verifier x () held { d with randomness := r }) = true :=
  walk_flip d r _ _ _ _ _ _ n h hr

theorem entryMove_passes (E : (S : Spec) × S.Params × S.Statement) (j : Nat) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (h : passes (entryMove E j held { d with randomness := fun _ => none }) = true) :
    entryMove E j held { d with randomness := r } = entryMove E j held { d with randomness := fun _ => none } := by
  unfold entryMove at h ⊢
  split
  · rw [if_pos (by assumption)] at h; exact build_passes _ _ _ _ d r h
  · rfl

theorem entryMove_rand (E : (S : Spec) × S.Params × S.Statement) (j : Nat) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (h : ∀ n, entryMove E j held { d with randomness := fun _ => none } ≠ .flip n) :
    entryMove E j held { d with randomness := r } = entryMove E j held { d with randomness := fun _ => none } := by
  unfold entryMove at h ⊢
  split
  · rw [if_pos (by assumption)] at h; exact build_rand _ _ _ _ d r h
  · rfl

theorem entryMove_flip (E : (S : Spec) × S.Params × S.Statement) (j : Nat) (held : Log) (d : Device)
    (r : Nat → Option ByteArray) (n : Nat) (h : entryMove E j held { d with randomness := fun _ => none } = .flip n)
    (hr : (r n).isSome) : real (entryMove E j held { d with randomness := r }) = true := by
  unfold entryMove at h ⊢
  split
  · rw [if_pos (by assumption)] at h; exact build_flip _ _ _ _ d r n h hr
  · rw [if_neg (by assumption)] at h; cases h

section Moves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

theorem movesWith_some (σ : State) (r : Nat → Option ByteArray) (mk : Move) (j : Nat) (a : Move) :
    firstAt (movesWith specs pp x k device σ r mk) = some (j, a) ↔
      ∃ h : j < (entries specs pp x).length,
        a = (if j = k then mk else
          entryMove (entries specs pp x)[j] j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) ∧
        passes a = false ∧ ∀ i (hi : i < j), passes (if i = k then mk else
          entryMove (entries specs pp x)[i] i (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) = true :=
  firstAt_zipIdx_some (fun E j => if j = k then mk else
    entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) _ j a

theorem movesWith_none (σ : State) (r : Nat → Option ByteArray) (mk : Move) :
    firstAt (movesWith specs pp x k device σ r mk) = none ↔
      ∀ i (hi : i < (entries specs pp x).length), passes (if i = k then mk else
        entryMove (entries specs pp x)[i] i (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) = true :=
  firstAt_zipIdx_none (fun E j => if j = k then mk else
    entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) _

theorem entryMove_at_passes (σ : State) (r : Nat → Option ByteArray) (E : (S : Spec) × S.Params × S.Statement) (j : Nat)
    (h : passes (entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier fun _ => none)) = true) :
    entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r) =
      entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier fun _ => none) := by
  rw [deviceAt_rand device σ .verifier r]
  exact entryMove_passes E j _ _ r h

theorem entryMove_at_rand (σ : State) (r : Nat → Option ByteArray) (E : (S : Spec) × S.Params × S.Statement) (j : Nat)
    (h : ∀ n, entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier fun _ => none) ≠ .flip n) :
    entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r) =
      entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier fun _ => none) := by
  rw [deviceAt_rand device σ .verifier r]
  exact entryMove_rand E j _ _ r h

theorem entryMove_at_flip (σ : State) (r : Nat → Option ByteArray) (E : (S : Spec) × S.Params × S.Statement) (j : Nat)
    (n : Nat) (h : entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier fun _ => none) = .flip n)
    (hr : (r n).isSome) : real (entryMove E j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) = true := by
  rw [deviceAt_rand device σ .verifier r]
  exact entryMove_flip E j _ _ r n h hr

/-- Where the list verifier moves in no entry before `k`, every entry's move before `k` passes, on any randomness. -/
theorem passes_before (σ : State) (hb : below specs pp x k device σ = false) (r : Nat → Option ByteArray) (i : Nat)
    (hi : i < (entries specs pp x).length) (hik : i < k) :
    passes (entryMove (entries specs pp x)[i] i (holdsAt device σ .verifier) (deviceAt device σ .verifier r)) = true := by
  have h0 : passes (entryMove (entries specs pp x)[i] i (holdsAt device σ .verifier)
      (deviceAt device σ .verifier fun _ => none)) = true := by
    unfold below at hb
    cases h : firstAt (movesWith specs pp x k device σ (fun _ => none) (.wait none [])) with
    | none =>
      have := (movesWith_none specs pp x k device σ _ _).mp h i hi
      rwa [if_neg (by omega)] at this
    | some ja =>
      obtain ⟨j, a⟩ := ja
      rw [h] at hb
      simp only [decide_eq_false_iff_not, Nat.not_lt] at hb
      obtain ⟨_, _, _, hall⟩ := (movesWith_some specs pp x k device σ _ _ j a).mp h
      have := hall i (by omega)
      rwa [if_neg (by omega)] at this
  rw [entryMove_at_passes device σ r _ _ h0]
  exact h0

/-- Where the list verifier moves in no entry before `k` and entry `k`'s move does not pass, the walk stops at `k`. -/
theorem firstAt_k (σ : State) (hb : below specs pp x k device σ = false) (hkl : k < (entries specs pp x).length)
    (r : Nat → Option ByteArray) (mk : Move) (hmk : passes mk = false) :
    firstAt (movesWith specs pp x k device σ r mk) = some (k, mk) := by
  refine (movesWith_some specs pp x k device σ r mk k mk).mpr ⟨hkl, by simp, hmk, fun i hi => ?_⟩
  rw [if_neg (by omega)]
  exact passes_before specs pp x k device σ hb r i (by omega) hi

/-- Where the list verifier moves in no entry before `k` and entry `k`'s move passes, the walk stops after `k`, if
anywhere. -/
theorem firstAt_high (σ : State) (hb : below specs pp x k device σ = false) (r : Nat → Option ByteArray) (mk : Move)
    (hmk : passes mk = true) :
    ∀ j b, firstAt (movesWith specs pp x k device σ r mk) = some (j, b) → k < j := by
  intro j b h
  obtain ⟨hj, hb', hp, _⟩ := (movesWith_some specs pp x k device σ r mk j b).mp h
  by_contra hc
  rcases Nat.lt_or_ge j k with hlt | hge
  · rw [hb', if_neg (by omega), passes_before specs pp x k device σ hb r j hj hlt] at hp
    cases hp
  · have : j = k := by omega
    subst this
    rw [hb', if_pos rfl, hmk] at hp
    cases hp

/-- Two moves of entry `k` that pass leave the walk's first stop where it was. -/
theorem firstAt_swap (σ : State) (r : Nat → Option ByteArray) (mk mk' : Move) (h : passes mk = true)
    (h' : passes mk' = true) :
    firstAt (movesWith specs pp x k device σ r mk) = firstAt (movesWith specs pp x k device σ r mk') := by
  cases h1 : firstAt (movesWith specs pp x k device σ r mk) with
  | none =>
    symm
    refine (movesWith_none specs pp x k device σ r mk').mpr fun i hi => ?_
    have := (movesWith_none specs pp x k device σ r mk).mp h1 i hi
    by_cases hik : i = k
    · simp [hik, h']
    · simpa [hik] using this
  | some ja =>
    obtain ⟨j, a⟩ := ja
    obtain ⟨hj, ha, hpa, hall⟩ := (movesWith_some specs pp x k device σ r mk j a).mp h1
    have hjk : j ≠ k := by rintro rfl; rw [ha, if_pos rfl, h] at hpa; cases hpa
    symm
    refine (movesWith_some specs pp x k device σ r mk' j a).mpr ⟨hj, by rw [ha, if_neg hjk, if_neg hjk], hpa,
      fun i hi => ?_⟩
    have := hall i hi
    by_cases hik : i = k
    · simp [hik, h']
    · simpa [hik] using this

/-- Where the list verifier moves in an entry `j` before `k`, its move there with randomness that has the bytes it
flips is a real one, and the walk stops there whatever entry `k`'s move is. -/
theorem firstAt_below' (σ : State) (hb : below specs pp x k device σ = true) (r : Nat → Option ByteArray)
    (hr : ∀ n, verifierMove specs pp x k device σ (fun _ => none) (.wait none []) = .flip n → (r n).isSome) :
    ∃ j b, j < k ∧ real b = true ∧ ∀ mk, firstAt (movesWith specs pp x k device σ r mk) = some (j, b) := by
  unfold below at hb
  cases h : firstAt (movesWith specs pp x k device σ (fun _ => none) (.wait none [])) with
  | none => rw [h] at hb; cases hb
  | some ja =>
    obtain ⟨j, a⟩ := ja
    rw [h] at hb
    simp only [decide_eq_true_eq] at hb
    obtain ⟨hj, ha, hpa, hall⟩ := (movesWith_some specs pp x k device σ _ _ j a).mp h
    rw [if_neg (by omega)] at ha
    let b := entryMove (entries specs pp x)[j] j (holdsAt device σ .verifier) (deviceAt device σ .verifier r)
    have hbr : real b = true := by
      by_cases hf : ∃ n, a = .flip n
      · obtain ⟨n, rfl⟩ := hf
        have hv : verifierMove specs pp x k device σ (fun _ => none) (.wait none []) = .flip n := by
          simp only [verifierMove, ahead, h, Option.map_some, Option.getD_some]; rfl
        exact entryMove_at_flip device σ r _ j n ha.symm (hr n hv)
      · push_neg at hf
        have : b = a := by
          rw [ha]; exact entryMove_at_rand device σ r _ j (fun n hn => hf n (ha.trans hn))
        rw [this]
        rcases a with _ | _ | _ | n | _ | _
        · rfl
        · rfl
        · rfl
        · exact absurd rfl (hf n)
        · cases hpa
        · cases hpa
    refine ⟨j, b, hb, hbr, fun mk => (movesWith_some specs pp x k device σ r mk j b).mpr
      ⟨hj, by rw [if_neg (by omega)], passes_of_real hbr, fun i hi => ?_⟩⟩
    have := hall i hi
    rw [if_neg (by omega)] at this ⊢
    rw [entryMove_at_passes device σ r _ _ this]
    exact this

end Moves

/-- A turn whose fields no lemma reads. -/
def noTurn : Turn := ⟨.done none, false, 0, fun _ => 0, fun _ => .empty, fun _ _ b => pure b⟩

theorem high_under (k j : Nat) (b : Move) (hj : k < j) : High k (b.under j) := by
  intro i rest h
  cases b <;> simp_all [Move.under, Move.position]

theorem high_wait (k : Nat) (w : Option Nat) (s : List Party) : High k (.wait w s) := by
  intro i rest h; simp [Move.position] at h

theorem not_inEntry_of_high {k : Nat} {a : Move} (h : High k a) : inEntry k a = false := by
  by_contra hc
  obtain ⟨r, hr⟩ := position_inEntry a k (by simpa using hc)
  exact absurd (h k r hr) (Nat.lt_irrefl k)

theorem pickOf_real {first : Bool} {ms : List (Party × Move)} {q : Party} {mv : Move}
    (h : pickOf first ms = some (q, mv)) : real mv = true := by
  have key : ∀ (l : List (Party × Move)) (init : Option (Party × Move)),
      (∀ x, init = some x → real x.2 = true) → (∀ x ∈ l, real x.2 = true) →
      ∀ x, l.foldl (init := init) (fun first next => match first with
        | some earlier => if next.2.position < earlier.2.position then some next else some earlier
        | none => some next) = some x → real x.2 = true := by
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
  have hf : ∀ (l : List (Party × Move)) x, firstOf l = some x → real x.2 = true := by
    intro l x hx
    refine key _ none (by simp) (fun y hy => ?_) x hx
    have := (List.mem_filter.mp hy).2
    rcases y with ⟨_, _ | _ | _ | _ | _ | _⟩ <;> first | rfl | cases this
  unfold pickOf at h
  split at h
  · rcases ho : firstOf (ms.filter fun (p, _) => p == .prover) with _ | y
    · rw [ho] at h; exact hf ms _ h
    · rw [ho] at h; cases h; exact hf _ _ ho
  · exact hf ms _ h

/-- A step that ends the run leaves its bit, but where it is the verifier's bit of the run itself. -/
theorem step_inl_bit {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inl R) :
    R.bit = run.bit ∨ ∃ place result, pickOf first ms = some (.verifier, .output [] place result) := by
  unfold step at h
  split at h
  · split at h
    · cases h
    · cases h; exact .inl rfl
  · rename_i path place result hp
    cases path with
    | nil => exact .inr ⟨place, result, hp⟩
    | cons _ _ => simp at h
  · cases h; exact .inl rfl
  · cases h; exact .inl rfl
  · split at h
    · cases h
    · cases h; exact .inl rfl

/-- A step that goes on is fixed by the move it makes, and by whether some party waits where it makes none. -/
theorem step_congr {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first first' : Bool}
    {ms ms' : List (Party × Move)} {run R : Run} (hp : pickOf first ms = pickOf first' ms')
    (hw : pickOf first ms = none → waiting ms = true → waiting ms' = true)
    (h : step send first ms run = .inr R) : step send first' ms' run = .inr R := by
  unfold step at h ⊢
  rw [hp] at h hw
  rcases hpk : pickOf first' ms' with _ | ⟨q, mv⟩
  · rw [hpk] at h
    simp only at h ⊢
    split at h
    · rename_i hwt; rw [hw hpk hwt]; exact h
    · cases h
  · rw [hpk] at h
    have hr := pickOf_real hpk
    rcases mv with _ | _ | _ | _ | _ | _
    · exact h
    · cases q <;> exact h
    · exact h
    · cases hr
    · cases hr
    · cases hr

/-- What the devices store after a step that sends `e` by `q`'s move `mv`. -/
def keptMv (q : Party) (mv : Move) (e : Entry) (kept : List (Party × String × ByteArray)) :
    List (Party × String × ByteArray) :=
  match mv with
  | .send _ _ _ _ spec _ true => (q, spec, e.bytes) :: kept
  | _ => kept

section Same

variable {k : Nat} {sendS sendL : Party → String → Option String → ByteArray → Flock.V ByteArray} {fS fL : Bool}
  {msS msL : List (Party × Move)} {runS runL : Run} {q : Party} {mv : Move}
  (hsend : ∀ spec pg bytes, sendS q spec pg bytes = sendL q spec pg bytes)
  (hc : runS.log.size + runS.waits = runL.log.size + runL.waits)
  (hS : pickOf fS msS = some (q, mv)) (hL : pickOf fL msL = some (q, mv.under k))

include hL in
/-- Where the list's step makes a move inside entry `k` and ends the run, its bit is unchanged. -/
theorem same_inl_bit (RL : Run) (h : step sendL fL msL runL = .inl RL) : RL.bit = runL.bit := by
  rcases step_inl_bit h with h | ⟨place, result, hp⟩
  · exact h
  · rw [hL] at hp
    rcases mv with _ | _ | _ | _ | _ | _ <;> simp [Move.under] at hp

include hsend hc hS hL in
/-- **Where both steps make the same move**, the entry's inside entry `k` of the list's, and both go on, each pushes
the same message, the list's inside entry `k`, and each device stores the same. -/
theorem same_inr (RS RL : Run) (h1 : step sendS fS msS runS = .inr RS) (h2 : step sendL fL msL runL = .inr RL) :
    ∃ e : Entry, RS.log = runS.log.push e ∧ RL.log = runL.log.push { e with run := k :: e.run } ∧
      RS.waits = runS.waits ∧ RL.waits = runL.waits ∧ e.sender = q ∧ e.time = runS.log.size + runS.waits ∧
      ((∃ spec pg kp, mv = .send e.run e.place e.receivers e.bytes spec pg kp ∨
          ∃ bytes, mv = .send e.run e.place e.receivers bytes spec pg kp) ∨
        (q = .verifier ∧ e.receivers = [] ∧ ∃ result, mv = .output e.run e.place result)) ∧
      RS.kept = keptMv q mv e runS.kept ∧ RL.kept = keptMv q mv e runL.kept := by
  unfold step at h1 h2
  rw [hS] at h1
  rw [hL] at h2
  rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
  · dsimp only [Move.under] at h1 h2
    rw [← hsend] at h2
    cases hs : sendS q spec pg bytes with
    | error e => rw [hs] at h1; cases h1
    | ok sent =>
      rw [hs] at h1 h2
      simp only [Sum.inr.injEq] at h1 h2
      subst h1 h2
      refine ⟨⟨run, place, q, rs, sent, runS.log.size + runS.waits⟩, rfl, by simp [hc], rfl, rfl, rfl, rfl,
        .inl ⟨spec, pg, kp, .inr ⟨bytes, rfl⟩⟩, ?_⟩
      cases kp <;> exact ⟨rfl, rfl⟩
  · cases q with
    | verifier =>
      simp only [Move.under, List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h2
      cases run with
      | nil => simp at h1
      | cons j r =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h1
        subst h1 h2
        exact ⟨⟨j :: r, place, .verifier, [], if result.isOk then ACCEPT else REJECT, runS.log.size + runS.waits⟩,
          rfl, by simp [hc], rfl, rfl, rfl, rfl, .inr ⟨rfl, rfl, result, rfl⟩, rfl, rfl⟩
    | prover => simp at h1
    | attester n => simp at h1
  · cases h1
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])

include hsend hS hL in
/-- Where both steps make the same move and the entry's goes on, so does the list's. -/
theorem same_goes_on (RS : Run) (h1 : step sendS fS msS runS = .inr RS) : ∃ RL, step sendL fL msL runL = .inr RL := by
  unfold step at h1 ⊢
  rw [hS] at h1
  rw [hL]
  rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
  · dsimp only [Move.under] at h1 ⊢
    rw [← hsend]
    cases hs : sendS q spec pg bytes with
    | error e => rw [hs] at h1; cases h1
    | ok sent => exact ⟨_, rfl⟩
  · cases q with
    | verifier => simp [Move.under]
    | prover => simp at h1
    | attester n => simp at h1
  · cases h1
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])

include hsend hc hS hL in
/-- **Where both steps make the same move and the entry's ends the run**, the list's ends it too, or the move is the
verifier's bit of the entry's run, which the list pushes inside entry `k` and goes on. -/
theorem same_inl (RS : Run) (h1 : step sendS fS msS runS = .inl RS) :
    (∃ RL, step sendL fL msL runL = .inl RL) ∨
      ∃ RL place result, step sendL fL msL runL = .inr RL ∧ q = .verifier ∧ mv = .output [] place result ∧
        RS.bit = result.isOk ∧
        RS.log = runS.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          runS.log.size + runS.waits⟩ ∧
        RL.log = runL.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          runS.log.size + runS.waits⟩ := by
  unfold step at h1 ⊢
  rw [hS] at h1
  rw [hL]
  rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
  · dsimp only [Move.under] at h1 ⊢
    rw [← hsend]
    cases hs : sendS q spec pg bytes with
    | error e => exact .inl ⟨_, rfl⟩
    | ok sent => rw [hs] at h1; cases h1
  · cases q with
    | verifier =>
      cases run with
      | nil =>
        simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h1
        subst h1
        refine .inr ⟨_, place, result, rfl, rfl, rfl, rfl, rfl, by simp [hc]⟩
      | cons j r => simp at h1
    | prover => exact .inl ⟨_, rfl⟩
    | attester n => exact .inl ⟨_, rfl⟩
  · exact .inl ⟨_, rfl⟩
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])
  · exact absurd (pickOf_real hS) (by simp [real])

end Same

theorem inside_push_in (L : Log) (k : Nat) (e : Entry) :
    Log.inside (L.push { e with run := k :: e.run }) k = (L.inside k).push e := by
  simp [Log.inside]

theorem inside_push_out (L : Log) (k : Nat) (e : Entry) (h : e.run.head? ≠ some k) :
    Log.inside (L.push e) k = L.inside k := by
  rcases e with ⟨_ | ⟨j, run⟩, place, sender, receivers, bytes, time⟩
  · simp [Log.inside]
  · have : j ≠ k := by simpa using h
    simp [Log.inside, this]

theorem shared_push (L : Log) (e : Entry) :
    shared (L.push e) = if e.sender != .prover || e.receivers.any (· != .prover) then (shared L).push e else shared L := by
  simp only [shared, Array.filter_push]

theorem shared_push_hidden (L : Log) (e : Entry) (hs : e.sender = .prover) (hr : e.receivers = []) :
    shared (L.push e) = shared L := by
  rw [shared_push]; simp [hs, hr]

theorem lookup_cons (kept : List (Party × String × ByteArray)) (q : Party) (spec : String) (b : ByteArray) (p : Party)
    (id : String) : lookup ((q, spec, b) :: kept) p id = if q = p ∧ spec = id then some b else lookup kept p id := by
  simp only [lookup, List.find?_cons]
  by_cases h : q = p ∧ spec = id
  · obtain ⟨rfl, rfl⟩ := h; simp
  · have : (q == p && spec == id) = false := by
      simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne]; tauto
    simp [this, h]

theorem holds_push (device : Party → Nat → Device) (run : Run) (e : Entry) (p : Party) :
    interaction.holds device { run with log := run.log.push e } p =
      if e.sender == p || e.receivers.contains p then
        (interaction.holds device run p).push { e with time := (device p e.time).now }
      else interaction.holds device run p := by
  simp only [interaction.holds, Log.of, Array.filter_push]
  split <;> simp

theorem forall₂_push {k : Nat} {l l' : Log} {e e' : Entry} (h : List.Forall₂ (Same k) l.toList l'.toList)
    (he : Same k e e') : List.Forall₂ (Same k) (l.push e).toList (l'.push e').toList := by
  simp only [Array.toList_push]
  exact List.rel_append h (.cons he .nil)

theorem lookup_agree_cons {uses : String → Prop} {kept kept' : List (Party × String × ByteArray)}
    (h : ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup kept p id = lookup kept' p id) (x : Party × String × ByteArray) :
    ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup (x :: kept) p id = lookup (x :: kept') p id := by
  intro p id hp
  obtain ⟨q, spec, b⟩ := x
  rw [lookup_cons, lookup_cons]
  split
  · rfl
  · exact h p id hp

/-- **A step on two runs that agree** but for what entry `k`'s verifier does not show the prover makes the same move
on both, and the runs it goes on with agree. -/
theorem step_agree {k : Nat} {uses : String → Prop} {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {τr σr R : Run}
    (hlog : List.Forall₂ (Same k) τr.log.toList σr.log.toList) (hw : τr.waits = σr.waits)
    (hkp : ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup τr.kept p id = lookup σr.kept p id)
    (h : step send first ms σr = .inr R) :
    ∃ R', step send first ms τr = .inr R' ∧ List.Forall₂ (Same k) R'.log.toList R.log.toList ∧ R'.waits = R.waits ∧
      ∀ p id, ¬ (p = .verifier ∧ uses id) → lookup R'.kept p id = lookup R.kept p id := by
  have hsz := forall₂_size hlog
  unfold step at h ⊢
  rcases hpk : pickOf first ms with _ | ⟨q, mv⟩
  · rw [hpk] at h
    simp only at h ⊢
    split at h
    · rename_i hwt
      simp only [Sum.inr.injEq] at h
      subst h
      exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
    · cases h
  · rw [hpk] at h
    rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | ⟨run, place, result⟩ | ⟨run, place, reason⟩ | _ | _ | _
    · dsimp only at h ⊢
      cases hs : send q spec pg bytes with
      | error e => rw [hs] at h; cases h
      | ok sent =>
        rw [hs] at h
        simp only [Sum.inr.injEq] at h
        subst h
        refine ⟨_, rfl, forall₂_push hlog (.inl (by simp [hsz, hw])), hw, ?_⟩
        cases kp
        · exact hkp
        · exact lookup_agree_cons hkp _
    · cases q with
      | verifier =>
        dsimp only at h ⊢
        cases run with
        | nil => simp at h
        | cons j r =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h ⊢
          subst h
          exact ⟨_, rfl, forall₂_push hlog (.inl (by simp [hsz, hw])), hw, hkp⟩
      | prover => cases h
      | attester n => cases h
    · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h
    · simp only at h ⊢
      split at h
      · rename_i hwt
        simp only [Sum.inr.injEq] at h; subst h
        exact ⟨{ τr with waits := τr.waits + 1 }, by simp [hwt], hlog, by simp [hw], hkp⟩
      · cases h

/-- **A step that makes no move inside entry `k`** leaves entry `k`'s run and what the verifier stores under an id
entry `k` uses, and counts one message or wait. -/
theorem step_out {k : Nat} {uses : String → Prop} {send : Party → String → Option String → ByteArray → Flock.V ByteArray}
    {first : Bool} {ms : List (Party × Move)} {run R : Run}
    (hp : ∀ q mv, pickOf first ms = some (q, mv) → inEntry k mv = false ∧
      ∀ run' place rs bytes spec pg, q = .verifier → mv = .send run' place rs bytes spec pg true → ¬ uses spec)
    (h : step send first ms run = .inr R) :
    R.log.size + R.waits = run.log.size + run.waits + 1 ∧ Log.inside R.log k = Log.inside run.log k ∧
      ∀ id, uses id → lookup R.kept .verifier id = lookup run.kept .verifier id := by
  unfold step at h
  rcases hpk : pickOf first ms with _ | ⟨q, mv⟩
  · rw [hpk] at h
    simp only at h
    split at h
    · simp only [Sum.inr.injEq] at h; subst h; simp; omega
    · cases h
  · rw [hpk] at h
    obtain ⟨hin, hkp⟩ := hp q mv hpk
    rcases mv with ⟨run', place, rs, bytes, spec, pg, kp⟩ | ⟨run', place, result⟩ | ⟨run', place, reason⟩ | _ | _ | _
    · dsimp only at h
      cases hs : send q spec pg bytes with
      | error e => rw [hs] at h; cases h
      | ok sent =>
        rw [hs] at h
        simp only [Sum.inr.injEq] at h
        subst h
        have hh : run'.head? ≠ some k := by
          cases run' with
          | nil => simp
          | cons j r => simpa [inEntry] using hin
        refine ⟨by simp; omega, inside_push_out _ _ _ hh, fun id hu => ?_⟩
        cases kp
        · rfl
        · simp only [ite_true]
          rw [lookup_cons]
          split
          · rename_i hq
            obtain ⟨rfl, rfl⟩ := hq
            exact absurd hu (hkp run' place rs bytes spec pg rfl rfl)
          · rfl
    · cases q with
      | verifier =>
        dsimp only at h
        cases run' with
        | nil => simp at h
        | cons j r =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
          subst h
          have hh : (j :: r).head? ≠ some k := by simpa [inEntry] using hin
          exact ⟨by simp; omega, inside_push_out _ _ _ hh, fun _ _ => rfl⟩
      | prover => cases h
      | attester n => cases h
    · cases h
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])
    · exact absurd (pickOf_real hpk) (by simp [real])

section LMoves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

/-- The list verifier's move at `σ` with the randomness `r`. -/
abbrev listV (σ : State) (r : Nat → Option ByteArray) : Move :=
  build (Spec.list specs) pp .verifier x () (holdsAt device σ .verifier) (deviceAt device σ .verifier r)

/-- Entry `k`'s verifier's move at `σ` in the entry's game with the randomness `r`. -/
abbrev entryV (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray) : Move :=
  build S ppS .verifier xS () (holdsAt device σ .verifier) (deviceAt device σ .verifier r)

theorem entryV_passes (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray)
    (h : passes (entryV device S ppS xS σ fun _ => none) = true) :
    entryV device S ppS xS σ r = entryV device S ppS xS σ fun _ => none := by
  exact build_passes _ _ _ _ (deviceAt device σ .verifier fun _ => none) r h

theorem entryV_rand (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray)
    (h : ∀ n, entryV device S ppS xS σ (fun _ => none) ≠ .flip n) :
    entryV device S ppS xS σ r = entryV device S ppS xS σ fun _ => none := by
  exact build_rand _ _ _ _ (deviceAt device σ .verifier fun _ => none) r h

theorem entryV_flip (S : Spec) (ppS : S.Params) (xS : S.Statement) (σ : State) (r : Nat → Option ByteArray) (n : Nat)
    (h : entryV device S ppS xS σ (fun _ => none) = .flip n) (hr : (r n).isSome) :
    real (entryV device S ppS xS σ r) = true := by
  exact build_flip _ _ _ _ (deviceAt device σ .verifier fun _ => none) r n h hr

theorem passes_of_not_real {a : Move} (h : real a = false) (hf : ∀ n, a ≠ .flip n) : passes a = true := by
  rcases a with _ | _ | _ | n | _ | _ <;> simp_all [real, passes]

variable {specs pp x k device} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {P : Prover} {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
include hk hv h

omit hv h in
theorem k_lt : k < (entries specs pp x).length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at hk
  cases hk

omit hk hv h in
/-- Entry `k`'s verifier's move with randomness that has the bytes it flips is not a flip. -/
theorem entryV_not_flip (r : Nat → Option ByteArray)
    (hr : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (r n).isSome) :
    ∀ n, entryV device S ppS xS σS r ≠ .flip n := by
  intro n hn
  by_cases hf : ∃ m, entryV device S ppS xS σS (fun _ => none) = .flip m
  · obtain ⟨m, hm⟩ := hf
    have := entryV_flip device S ppS xS σS r m hm (hr m hm)
    rw [hn] at this; cases this
  · push_neg at hf
    rw [entryV_rand device S ppS xS σS r hf] at hn
    exact hf n hn

/-- **Where the list verifier moves in no entry before `k`**, its move is entry `k`'s verifier's where that one is
real, and else one after `k` or none. -/
theorem listV_high (hb : below specs pp x k device σL = false)
    (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b) (r : Nat → Option ByteArray)
    (hr : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (r n).isSome) :
    (real (entryV device S ppS xS σS r) = true ∧ listV specs pp x device σL r = (entryV device S ppS xS σS r).under k) ∨
      (real (entryV device S ppS xS σS r) = false ∧ High k (listV specs pp x device σL r)) := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept r noTurn noTurn
  simp only [moveAt] at LM
  have hkl := k_lt S ppS xS hk
  by_cases hre : real (entryV device S ppS xS σS r) = true
  · left
    refine ⟨hre, LM.1 _ ?_⟩
    simp only [ahead, firstAt_k specs pp x k device σL hb hkl r _ (passes_of_real hre), Option.map_some]
  · right
    simp only [Bool.not_eq_true] at hre
    refine ⟨hre, ?_⟩
    have hnf := entryV_not_flip S ppS xS r hr
    have hp := passes_of_not_real hre hnf
    cases hf : firstAt (movesWith specs pp x k device σL r (entryV device S ppS xS σS r)) with
    | some jb =>
      obtain ⟨j, b⟩ := jb
      have hj := firstAt_high specs pp x k device σL hb r _ hp j b hf
      have := LM.1 (b.under j) (by simp [ahead, hf])
      simp only [listV]; rw [this]
      exact high_under k j b hj
    | none =>
      have hw : ∃ w s, entryV device S ppS xS σS r = .wait w s := by
        have hnd' : ∀ b, entryV device S ppS xS σS r ≠ .done b := by
          intro b hb'
          by_cases hf : ∃ m, entryV device S ppS xS σS (fun _ => none) = .flip m
          · obtain ⟨m, hm⟩ := hf
            have := entryV_flip device S ppS xS σS r m hm (hr m hm)
            rw [hb'] at this; cases this
          · push_neg at hf
            rw [entryV_rand device S ppS xS σS r hf] at hb'
            exact hnd b hb'
        generalize entryV device S ppS xS σS r = a at hp hnd' ⊢
        rcases a with _ | _ | _ | _ | ⟨w, s⟩ | b <;> simp_all [passes]
      obtain ⟨w, s, hws⟩ := LM.2.1 (by simp [ahead, hf]) hw
      simp only [listV]; rw [hws]; exact high_wait k w s

omit hk hv h in
/-- Entry `k`'s verifier's move that is no message, bit or abort, on randomness with the bytes it flips, is a wait,
where its move is never done. -/
theorem entryV_wait (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b) (r : Nat → Option ByteArray)
    (hr : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (r n).isSome)
    (hre : real (entryV device S ppS xS σS r) = false) : ∃ w s, entryV device S ppS xS σS r = .wait w s := by
  have hnf := entryV_not_flip S ppS xS r hr
  have hnd' : ∀ b, entryV device S ppS xS σS r ≠ .done b := by
    intro b hb'
    by_cases hf : ∃ m, entryV device S ppS xS σS (fun _ => none) = .flip m
    · obtain ⟨m, hm⟩ := hf
      have := entryV_flip device S ppS xS σS r m hm (hr m hm)
      rw [hb'] at this; cases this
    · push_neg at hf
      rw [entryV_rand device S ppS xS σS r hf] at hb'
      exact hnd b hb'
  generalize entryV device S ppS xS σS r = a at hre hnf hnd' ⊢
  rcases a with _ | _ | _ | n | ⟨w, s⟩ | b <;> simp_all [real]

/-- **Where the list verifier moves in an entry `j` before `k`**, on randomness with the bytes it flips there, its
move is a real one in `j`, whatever entry `k`'s is. -/
theorem listV_below (hb : below specs pp x k device σL = true) (r : Nat → Option ByteArray)
    (hr : ∀ n, verifierMove specs pp x k device σL (fun _ => none) (.wait none []) = .flip n → (r n).isSome) :
    ∃ j b, j < k ∧ real b = true ∧ listV specs pp x device σL r = b.under j ∧
      verifierMove specs pp x k device σL r (.wait none []) = b.under j := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept r noTurn noTurn
  simp only [moveAt] at LM
  obtain ⟨j, b, hjk, hbr, hall⟩ := firstAt_below' specs pp x k device σL hb r hr
  exact ⟨j, b, hjk, hbr, LM.1 _ (by simp [ahead, hall]), by simp [verifierMove, ahead, hall]⟩

omit hk hv h in
/-- Where the list verifier moves in no entry before `k`, its move with entry `k`'s waiting is after `k`, if real. -/
theorem verifierMove_high (hb : below specs pp x k device σL = false) (r : Nat → Option ByteArray) :
    High k (verifierMove specs pp x k device σL r (.wait none [])) := by
  cases hf : firstAt (movesWith specs pp x k device σL r (.wait none [])) with
  | some jb =>
    obtain ⟨j, b⟩ := jb
    have hj := firstAt_high specs pp x k device σL hb r _ rfl j b hf
    simp only [verifierMove, ahead, hf, Option.map_some, Option.getD_some]
    exact high_under k j b hj
  | none =>
    simp only [verifierMove, ahead, hf, Option.map_none, Option.getD_none]
    exact high_wait k _ _

/-- **Where entry `k`'s verifier makes no real move** and the list verifier moves in no entry before `k`, the list
verifier's move is its move with entry `k`'s waiting, but where that one is a wait at once and the list's another. -/
theorem listV_wait (hb : below specs pp x k device σL = false)
    (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b) (r : Nat → Option ByteArray)
    (hr : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (r n).isSome)
    (hre : real (entryV device S ppS xS σS r) = false) :
    (∃ (j : Nat) (b : Move), k < j ∧ listV specs pp x device σL r = b.under j ∧
        verifierMove specs pp x k device σL r (.wait none []) = b.under j) ∨
      (∃ w s, listV specs pp x device σL r = .wait w s ∧
        verifierMove specs pp x k device σL r (.wait none []) = .wait (some 0) []) := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept r noTurn noTurn
  simp only [moveAt] at LM
  obtain ⟨w, s, hws⟩ := entryV_wait S ppS xS hnd r hr hre
  have hp : passes (entryV device S ppS xS σS r) = true := by rw [hws]; rfl
  have hsw := firstAt_swap specs pp x k device σL r _ (.wait none []) hp rfl
  cases hf : firstAt (movesWith specs pp x k device σL r (entryV device S ppS xS σS r)) with
  | some jb =>
    obtain ⟨j, b⟩ := jb
    refine .inl ⟨j, b, firstAt_high specs pp x k device σL hb r _ hp j b hf, LM.1 _ (by simp [ahead, hf]), ?_⟩
    rw [hf] at hsw
    simp [verifierMove, ahead, ← hsw]
  | none =>
    obtain ⟨w', s', hws'⟩ := LM.2.1 (by simp [ahead, hf]) ⟨w, s, hws⟩
    rw [hf] at hsw
    exact .inr ⟨w', s', hws', by simp [verifierMove, ahead, ← hsw]⟩

/-- **A message of the list verifier** is in an entry's run, of an id that entry uses. -/
theorem listV_send (r : Nat → Option ByteArray) {run : Path} {place : Nat} {rs : List Party} {bytes : ByteArray}
    {spec : String} {pg : Option String} {kp : Bool}
    (hs : listV specs pp x device σL r = .send run place rs bytes spec pg kp) :
    ∃ j rest, run = j :: rest ∧ ∃ hj : j < (entries specs pp x).length,
      Uses (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 spec := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept r noTurn noTurn
  simp only [moveAt] at LM
  cases hf : firstAt (movesWith specs pp x k device σL r (entryV device S ppS xS σS r)) with
  | none =>
    obtain ⟨_, _, ho⟩ := LM.2.2 (by simp [ahead, hf]) (by simp only [listV] at hs; rw [hs]; rfl)
    simp only [listV] at hs; rw [hs] at ho; cases ho
  | some jb =>
    obtain ⟨j, b⟩ := jb
    have hl := LM.1 (b.under j) (by simp [ahead, hf])
    simp only [listV] at hs
    rw [hs] at hl
    obtain ⟨hj, hb, _, _⟩ := (movesWith_some specs pp x k device σL r _ j b).mp hf
    rcases b with ⟨rest, pl, rs', by', sp', pg', kp'⟩ | _ | _ | _ | _ | _ <;> simp [Move.under] at hl
    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := hl
    refine ⟨j, rest, rfl, hj, ?_⟩
    by_cases hjk : j = k
    · subst hjk
      rw [if_pos rfl] at hb
      have hE : (entries specs pp x)[j] = ⟨S, ppS, xS⟩ := by
        rw [List.getElem?_eq_getElem hj] at hk; exact Option.some.inj hk
      rw [hE]
      exact walk_spec _ _ _ _ _ _ _ _ _ _ _ _ _ _ hb.symm
    · rw [if_neg hjk] at hb
      unfold entryMove at hb
      split at hb
      · exact walk_spec _ _ _ _ _ _ _ _ _ _ _ _ _ _ hb.symm
      · cases hb

end LMoves

section Kinds

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover)

/-- The list verifier's randomness as the prover against entry `k` has it, where its plan is `p` and its device then
flipped `c`. -/
def rF (p : Plan) (c : ByteArray) : Nat → Option ByteArray := fun n => if n = p.need then some (front c p.need) else none

/-- **The coins the two games share**: where entry `k`'s verifier flips and the list verifier moves in no entry before
`k`, the list verifier's randomness is entry `k`'s verifier's, `ρS`; else it is what the prover against entry `k` is
flipped, `c`. -/
def listCoins (S : Spec) (ppS : S.Params) (xS : S.Statement) (σL σS : State) (ρS : Nat → Option ByteArray)
    (c : ByteArray) : Nat → Option ByteArray :=
  match entryV device S ppS xS σS (fun _ => none) with
  | .flip _ => if below specs pp x k device σL = false then ρS else rF (plan specs pp x k device P σL) c
  | _ => rF (plan specs pp x k device P σL) c

theorem kind_forward (σ : State) (hpk : (plan specs pp x k device P σ).kind = .forward) :
    real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ below specs pp x k device σ = false) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · rename_i hc; simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc; exact ⟨hc.1.1, hc.1.2, hc.2⟩
  · split at hpk <;> cases hpk

theorem kind_junk (σ : State) (hpk : (plan specs pp x k device P σ).kind = .junk) :
    ¬ (real (plan specs pp x k device P σ).turn.move = true ∧ inEntry k (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ below specs pp x k device σ = false)) ∧
    (below specs pp x k device σ = true ∨ (real (plan specs pp x k device P σ).turn.move = true ∧
      ((plan specs pp x k device P σ).turn.first = true ∨ beats k (plan specs pp x k device P σ).turn.move = true))) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hc hc'
      exact ⟨fun ⟨a, b, c⟩ => hc ⟨⟨a, b⟩, c⟩, hc'⟩
    · cases hpk

theorem kind_low (σ : State) (hpk : (plan specs pp x k device P σ).kind = .low) :
    below specs pp x k device σ = false ∧
      (real (plan specs pp x k device P σ).turn.move = true →
        inEntry k (plan specs pp x k device P σ).turn.move = false ∧ (plan specs pp x k device P σ).turn.first = false ∧
          beats k (plan specs pp x k device P σ).turn.move = false) := by
  simp only [plan] at hpk ⊢
  split at hpk
  · cases hpk
  · rename_i hc
    split at hpk
    · cases hpk
    · rename_i hc'
      simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', not_or, not_and] at hc hc'
      refine ⟨by simpa using hc'.1, fun hr => ?_⟩
      have h1 := hc'.2 hr
      simp only [Bool.not_eq_true] at h1
      refine ⟨?_, h1.1, h1.2⟩
      by_contra hin
      simp only [Bool.not_eq_false] at hin
      exact (hc ⟨hr, hin⟩).2 (by simpa using hc'.1)

theorem rF_need (σ : State) (c : ByteArray) :
    ∀ n, verifierMove specs pp x k device σ (fun _ => none) (.wait none []) = .flip n →
      (rF (plan specs pp x k device P σ) c n).isSome := by
  intro n hn
  have : (plan specs pp x k device P σ).need = n := by simp only [plan, hn]
  simp [rF, this]

end Kinds

section KPicks

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)
  (ρS : Nat → Option ByteArray) (hρS : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρS n).isSome)
  (c : ByteArray)

include hρS in
theorem coins_hr (hb : below specs pp x k device σL = false) :
    ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n →
      (listCoins specs pp x k device P S ppS xS σL σS ρS c n).isSome := by
  intro n hn
  simp only [listCoins, hn, hb, ite_true]
  exact hρS n hn

include hρS in
theorem coins_eq (hb : below specs pp x k device σL = false) :
    entryV device S ppS xS σS (listCoins specs pp x k device P S ppS xS σL σS ρS c) =
      entryV device S ppS xS σS ρS := by
  by_cases hf : ∃ n, entryV device S ppS xS σS (fun _ => none) = .flip n
  · obtain ⟨n, hn⟩ := hf
    simp only [listCoins, hn, hb, ite_true]
  · push_neg at hf
    rw [entryV_rand device S ppS xS σS (listCoins specs pp x k device P S ppS xS σL σS ρS c) hf,
      entryV_rand device S ppS xS σS ρS hf]

theorem coins_rF (hf : ∀ n, entryV device S ppS xS σS (fun _ => none) ≠ .flip n) :
    listCoins specs pp x k device P S ppS xS σL σS ρS c = rF (plan specs pp x k device P σL) c := by
  unfold listCoins
  split
  · rename_i n hn; exact absurd hn (hf n)
  · rfl

theorem coins_below (hb : below specs pp x k device σL = true) :
    listCoins specs pp x k device P S ppS xS σL σS ρS c = rF (plan specs pp x k device P σL) c := by
  unfold listCoins
  split
  · simp [hb]
  · rfl

include hk hv h hnd hρS

/-- **Forward**: both steps make the list prover's move inside entry `k`, or both entry `k`'s verifier's. -/
theorem pick_fwd (hpk : (plan specs pp x k device P σL).kind = .forward) :
    ∃ q mv, pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
          some (q, mv) ∧
      pickOf (plan specs pp x k device P σL).turn.first
        [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
          (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv.under k) := by
  obtain ⟨hr, hin, hfb⟩ := kind_forward specs pp x k device P σL hpk
  have hmv : (turnOf (plan specs pp x k device P σL)).move = strip (plan specs pp x k device P σL).turn.move := by
    simp [turnOf, hpk]
  have hfs : (turnOf (plan specs pp x k device P σL)).first = (plan specs pp x k device P σL).turn.first := by
    simp [turnOf, hpk]
  rw [hmv, hfs]
  by_cases hf : (plan specs pp x k device P σL).turn.first = true
  · rw [hf]
    refine ⟨.prover, strip (plan specs pp x k device P σL).turn.move,
      pick_first _ _ (by rw [real_strip]; exact hr), ?_⟩
    rw [under_strip k _ hin]
    exact pick_first _ _ hr
  · have hb : below specs pp x k device σL = false := by simpa [hf] using hfb
    simp only [Bool.not_eq_true] at hf
    rw [hf]
    have ha := listV_high S ppS xS hk hv h hb hnd _ (coins_hr S ppS xS ρS hρS c hb (P := P))
    rw [coins_eq S ppS xS ρS hρS c hb (P := P)] at ha
    exact pick_forward k _ _ _ hr hin ha

/-- **Low, where entry `k`'s verifier moves**: both steps make its move. -/
theorem pick_lowR (hpk : (plan specs pp x k device P σL).kind = .low)
    (hre : real (entryV device S ppS xS σS ρS) = true) :
    pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
          some (.verifier, entryV device S ppS xS σS ρS) ∧
      pickOf (plan specs pp x k device P σL).turn.first
        [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
          (.prover, (plan specs pp x k device P σL).turn.move)] =
        some (.verifier, (entryV device S ppS xS σS ρS).under k) := by
  obtain ⟨hb, hm⟩ := kind_low specs pp x k device P σL hpk
  have hmv : (turnOf (plan specs pp x k device P σL)).move = .wait (some 0) [] := by simp [turnOf, hpk]
  have hfs : (turnOf (plan specs pp x k device P σL)).first = false := by simp [turnOf, hpk]
  rw [hmv, hfs]
  have ha := listV_high S ppS xS hk hv h hb hnd _ (coins_hr S ppS xS ρS hρS c hb (P := P))
  rw [coins_eq S ppS xS ρS hρS c hb (P := P)] at ha
  rcases ha with ⟨_, hL⟩ | ⟨hre', _⟩
  · rw [hL]
    exact pick_low k _ _ (fun hr => high_of k _ (hm hr).1 (hm hr).2.2) hre _ (fun hr => (hm hr).2.1)
  · rw [hre] at hre'; cases hre'

/-- **Low, where entry `k`'s verifier makes no real move**: the entry's run waits, and the list's step is the one
with entry `k`'s verifier waiting, outside entry `k`. -/
theorem pick_lowW (hpk : (plan specs pp x k device P σL).kind = .low)
    (hre : real (entryV device S ppS xS σS ρS) = false) :
    pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] = none ∧
      waiting [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
        true ∧
      listCoins specs pp x k device P S ppS xS σL σS ρS c = rF (plan specs pp x k device P σL) c ∧
      (∀ send run R, step send (plan specs pp x k device P σL).turn.first
          [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
            (.prover, (plan specs pp x k device P σL).turn.move)] run = .inr R →
        step send (plan specs pp x k device P σL).turn.first
          [(.verifier, verifierMove specs pp x k device σL (rF (plan specs pp x k device P σL) c) (.wait none [])),
            (.prover, (plan specs pp x k device P σL).turn.move)] run = .inr R) ∧
      (∀ q mv, pickOf (plan specs pp x k device P σL).turn.first
          [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
            (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv) →
        inEntry k mv = false ∧ (q = .verifier →
          mv = listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) ∧
            ∃ j b, k < j ∧ mv = Move.under j b)) := by
  obtain ⟨hb, hm⟩ := kind_low specs pp x k device P σL hpk
  have hmv : (turnOf (plan specs pp x k device P σL)).move = .wait (some 0) [] := by simp [turnOf, hpk]
  have hfs : (turnOf (plan specs pp x k device P σL)).first = false := by simp [turnOf, hpk]
  have hf : ∀ n, entryV device S ppS xS σS (fun _ => none) ≠ .flip n := by
    intro n hn
    have := entryV_flip device S ppS xS σS ρS n hn (hρS n hn)
    rw [hre] at this; cases this
  have hco := coins_rF S ppS xS ρS c hf (σL := σL) (specs := specs) (pp := pp) (x := x) (k := k) (P := P)
  have hSr : entryV device S ppS xS σS (rF (plan specs pp x k device P σL) c) = entryV device S ppS xS σS ρS := by
    rw [entryV_rand device S ppS xS σS (rF (plan specs pp x k device P σL) c) hf, entryV_rand device S ppS xS σS ρS hf]
  have hW := listV_wait S ppS xS hk hv h hb hnd (rF (plan specs pp x k device P σL) c) (fun n hn => absurd hn (hf n))
    (by rw [hSr]; exact hre)
  rw [hmv, hco]
  have hw0 : real (Move.wait (some 0) []) = false := rfl
  refine ⟨by rw [pickOf_two]; simp [hre, hw0], by simp [waiting], rfl, ?_, ?_⟩
  · intro send run R hR
    rcases hW with ⟨j, b, _, hL, hV⟩ | ⟨w, s', hL, hV⟩
    · rw [hV, ← hL]; exact hR
    · refine step_congr ?_ (fun _ _ => by simp [waiting, hV]) hR
      rw [hL, hV, pickOf_two, pickOf_two]
      have h1 : real (Move.wait w s') = false := rfl
      simp [h1, hw0]
  · intro q mv hp
    have hmem := pickOf_mem hp
    have hrm := pickOf_real hp
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hmem
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · refine ⟨?_, fun _ => ⟨rfl, ?_⟩⟩
      · rcases hW with ⟨j, b, hj, hL, _⟩ | ⟨w, s', hL, _⟩
        · rw [hL]; exact not_inEntry_of_high (high_under k j b hj)
        · rw [hL] at hrm; cases hrm
      · rcases hW with ⟨j, b, hj, hL, _⟩ | ⟨w, s', hL, _⟩
        · exact ⟨j, b, hj, hL⟩
        · rw [hL] at hrm; cases hrm
    · exact ⟨(hm hrm).1, fun hq => by cases hq⟩

/-- **Junk**: the entry's step is the prover's message to no one, and the list's makes a move outside entry `k`, the
one it makes with entry `k`'s verifier waiting. -/
theorem pick_junk (hpk : (plan specs pp x k device P σL).kind = .junk) :
    pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
          some (.prover, junk) ∧
      ∃ q mv, pickOf (plan specs pp x k device P σL).turn.first
          [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
            (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv) ∧
        pickOf (plan specs pp x k device P σL).turn.first
          [(.verifier, verifierMove specs pp x k device σL (rF (plan specs pp x k device P σL) c) (.wait none [])),
            (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv) ∧
        inEntry k mv = false ∧ (q = .verifier →
          mv = listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) ∧
            ∃ j b, j ≠ k ∧ mv = Move.under j b) := by
  obtain ⟨hnf, hbr⟩ := kind_junk specs pp x k device P σL hpk
  have hmv : (turnOf (plan specs pp x k device P σL)).move = junk := by simp [turnOf, hpk]
  have hfs : (turnOf (plan specs pp x k device P σL)).first = true := by simp [turnOf, hpk]
  rw [hmv, hfs]
  refine ⟨pick_first _ _ rfl, ?_⟩
  cases hb : below specs pp x k device σL with
  | true =>
    rw [coins_below S ppS xS ρS c hb (P := P) (σS := σS)]
    obtain ⟨j, b, hjk, hbr', hL, hV⟩ := listV_below S ppS xS hk hv h hb _ (rF_need specs pp x k device P σL c)
    rw [hL, hV]
    have hrb : real (b.under j) = true := by rw [real_under]; exact hbr'
    obtain ⟨q, mv, hp, hin⟩ := pick_junk_below k _ (b.under j) _ hrb ⟨j, b.position, position_under b j hbr', hjk⟩
      (fun ⟨a1, a2, a3⟩ => hnf ⟨a1, a2, .inl a3⟩)
    refine ⟨q, mv, hp, hp, hin, fun hq => ?_⟩
    subst hq
    have hmem := pickOf_mem hp
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hmem
    rcases hmem with ⟨_, rfl⟩ | ⟨h1, _⟩
    · exact ⟨rfl, j, b, by omega, rfl⟩
    · cases h1
  | false =>
    rcases hbr with hbr | ⟨hr, hfb⟩
    · rw [hb] at hbr; cases hbr
    have hin : inEntry k (plan specs pp x k device P σL).turn.move = false := by
      by_contra hc
      simp only [Bool.not_eq_false] at hc
      exact hnf ⟨hr, hc, .inr hb⟩
    have ha := listV_high S ppS xS hk hv h hb hnd _ (coins_hr S ppS xS ρS hρS c hb (P := P))
    rw [coins_eq S ppS xS ρS hρS c hb (P := P)] at ha
    refine ⟨.prover, _, pick_junk_beats k _ _ _ _ hr hin hfb ha,
      pick_junk_beats k _ (.wait none []) _ _ hr hin hfb (.inr ⟨rfl, verifierMove_high hb _⟩), hin,
      fun hq => by cases hq⟩

end KPicks

section Replay

/-- What the prover's device stores after the entry's message `e` where the prover against entry `k`'s plan is `p`. -/
def keptOf (p : Plan) (e : Entry) (kept : List (Party × String × ByteArray)) : List (Party × String × ByteArray) :=
  match p.kind, p.turn.move with
  | .forward, .send _ _ _ _ spec _ true => if e.sender = .prover then (.prover, spec, e.bytes) :: kept else kept
  | _, _ => kept

/-- The entry the list's log gets for the entry's message `e`: `e` inside entry `k` where the prover holds it, and
else a message of entry `k`'s verifier to no one at `e`'s time. -/
def entryOf (k : Nat) (e : Entry) : Entry :=
  if e.sender = .prover ∨ Party.prover ∈ e.receivers then { e with run := k :: e.run } else ⟨[k], 0, .verifier, [], .empty, e.time⟩

/-- **The list's run the prover against entry `k` rebuilds** where the entry's run pushed `e`. -/
theorem entryStep_push (device : Party → Nat → Device) (k : Nat) (τ σS σ' : State) (p : Plan) (e : Entry)
    (hRS : σ'.run.log = σS.run.log.push e) (hw : σ'.run.waits = σS.run.waits)
    (he : e.time = σS.run.log.size + σS.run.waits) :
    let R := entryStep k τ p (seenAt device σS) (seenAt device σ')
    R.log = τ.run.log.push (entryOf k e) ∧ R.waits = τ.run.waits ∧ R.kept = keptOf p e τ.run.kept := by
  intro R
  have hheld : (seenAt device σ').held =
      if e.sender == .prover || e.receivers.contains .prover then
        (seenAt device σS).held.push { e with time := (device .prover e.time).now }
      else (seenAt device σS).held := by
    simp only [seenAt, interaction.holds, Log.of, hRS, Array.filter_push]
    split <;> simp
  have ht : (seenAt device σS).messages + (seenAt device σS).waits = e.time := by simp [seenAt, he]
  by_cases hp : e.sender = .prover ∨ Party.prover ∈ e.receivers
  · have hb : (e.sender == .prover || e.receivers.contains .prover) = true := by
      rcases hp with hp | hp <;> simp [hp]
    simp only [R, entryStep, ht, hheld, hb, ite_true, Array.size_push, Array.back?_push]
    refine ⟨by simp [entryOf, hp], trivial, ?_⟩
    simp only [keptOf]
    rfl
  · have hb : (e.sender == .prover || e.receivers.contains .prover) = false := by
      simp only [not_or] at hp; simp [hp.1, hp.2]
    simp only [R, entryStep, ht, hheld, hb, Bool.false_eq_true, ite_false, Nat.ne_add_one]
    refine ⟨by simp [entryOf, hp], trivial, ?_⟩
    simp only [not_or] at hp
    simp only [keptOf]
    split <;> simp_all

end Replay

section Next

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device)

/-- The list game's state after a step at `σ` in which the list prover's turn was `turn`, the run went on as `R`
and the list prover's device flipped `coins`. -/
def nextOf (σ : State) (turn : Turn) (R : Run) (coins : ByteArray) : State :=
  ⟨R, fun t q => if t = σ.run.log.size + σ.run.waits then turn.arrival q else σ.arrival t q,
    seenAt device σ :: σ.seen, coins⟩

theorem sendAt_count (σ τ : State) (h : σ.run.log.size + σ.run.waits = τ.run.log.size + τ.run.waits) (turn : Turn) :
    sendAt device σ turn = sendAt device τ turn := by
  funext q spec pg bytes
  cases pg <;> simp [sendAt, h]

/-- **The rebuilt list state agrees with the list game's next one** where their runs agree. -/
theorem agree_next {uses : String → Prop} {τ σL : State} (hA : Agree k uses τ σL) (p : Plan) (prev now : Seen) (RL : Run)
    (hlog : List.Forall₂ (Same k) (advance specs pp x k device τ p prev now).run.log.toList RL.log.toList)
    (hw : (advance specs pp x k device τ p prev now).run.waits = RL.waits)
    (hkp : ∀ q id, ¬ (q = .verifier ∧ uses id) →
      lookup (advance specs pp x k device τ p prev now).run.kept q id = lookup RL.kept q id) :
    Agree k uses (advance specs pp x k device τ p prev now)
      (nextOf device σL p.turn RL (back now.coins p.need p.turn.flip)) where
  log := hlog
  waits := hw
  kept := hkp
  arrival := by
    funext t q
    simp only [advance, nextOf, forall₂_size hA.log, hA.waits, hA.arrival]
  seen := by simp only [advance, nextOf, seenAt_agree device hA, hA.seen]
  coins := rfl

theorem advance_run_ran (σ : State) (p : Plan) (prev now : Seen)
    (hran : now.messages = prev.messages + 1 ∧ p.kind ≠ .junk) :
    (advance specs pp x k device σ p prev now).run = entryStep k σ p prev now := by
  simp only [advance, hran, ne_eq, not_false_eq_true, and_self, ite_true]

theorem advance_run_list (σ : State) (p : Plan) (prev now : Seen)
    (hran : ¬ (now.messages = prev.messages + 1 ∧ p.kind ≠ .junk)) :
    (advance specs pp x k device σ p prev now).run =
      match listStep specs pp x k device σ p.turn (rF p now.coins) with
      | .inl run | .inr run => run := by
  simp only [advance, hran, ite_false]
  rfl

theorem sendAt_turnOf (device : Party → Nat → Device) (σS σL : State) (p : Plan)
    (h : σS.run.log.size + σS.run.waits = σL.run.log.size + σL.run.waits) :
    sendAt device σS (turnOf p) = sendAt device σL p.turn := by
  funext q spec pg bytes
  cases pg <;> simp [sendAt, turnOf, h]

theorem keptOf_not_prover (p : Plan) (e : Entry) (kept : List (Party × String × ByteArray)) (h : e.sender ≠ .prover) :
    keptOf p e kept = kept := by
  unfold keptOf
  split <;> simp_all

/-- The prover's message to no one, where the step makes it and goes on, is pushed and stored nowhere. -/
theorem step_junk {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (hp : pickOf first ms = some (.prover, junk))
    (h : step send first ms run = .inr R) :
    ∃ e : Entry, R.log = run.log.push e ∧ e.sender = .prover ∧ e.receivers = [] ∧ R.waits = run.waits ∧
      R.kept = run.kept := by
  unfold step at h
  rw [hp] at h
  dsimp only [junk] at h
  cases hs : send .prover "" none .empty with
  | error _ => rw [hs] at h; cases h
  | ok sent =>
    rw [hs] at h
    simp only [Sum.inr.injEq] at h
    subst h
    exact ⟨_, rfl, rfl, rfl, rfl, by simp⟩

/-- Where no party moves and one waits, the step is a wait. -/
theorem step_none {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (hp : pickOf first ms = none) (h : step send first ms run = .inr R) :
    R.log = run.log ∧ R.waits = run.waits + 1 ∧ R.kept = run.kept := by
  unfold step at h
  rw [hp] at h
  simp only at h
  split at h
  · simp only [Sum.inr.injEq] at h; subst h; simp
  · cases h

theorem replay_cons (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (device : Party → Nat → Device) (P : Prover) (now prev : Seen) (rest : List Seen) :
    replay specs pp x k device P (now :: prev :: rest) =
      advance specs pp x k device (replay specs pp x k device P (prev :: rest))
        (plan specs pp x k device P (replay specs pp x k device P (prev :: rest))) prev now := rfl

end Next

section RelNext

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)

include h hdisj

/-- **The simulation goes on where both steps make the same move**, the entry's inside entry `k` of the list's. -/
theorem rel_next_same (q : Party) (mv : Move) (hq : q = .verifier ∨ q = .prover)
    (hkind : (plan specs pp x k device P σL).kind ≠ .junk)
    (hpq : q = .prover → (plan specs pp x k device P σL).kind = .forward ∧
      (plan specs pp x k device P σL).turn.move = mv.under k)
    (hvq : q = .verifier → ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp → Uses S ppS xS spec)
    (RS RL : Run) (e : Entry) (hRS : RS.log = σS.run.log.push e)
    (hRL : RL.log = σL.run.log.push { e with run := k :: e.run }) (hwS : RS.waits = σS.run.waits)
    (hwL : RL.waits = σL.run.waits) (hes : e.sender = q) (het : e.time = σS.run.log.size + σS.run.waits)
    (hkS : RS.kept = keptMv q mv e σS.run.kept) (hkL : RL.kept = keptMv q mv e σL.run.kept)
    (c : ByteArray) :
    Rel specs pp x k (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [nextOf]
    rw [hRS, hRL, inside_push_in, shared_push, shared_push, h.shared]
  · simp only [nextOf, hRS, hRL, hwS, hwL, Array.size_push]
    omega
  · intro id hu
    simp only [nextOf]
    rw [hkS, hkL]
    unfold keptMv
    split
    · rw [lookup_cons, lookup_cons]
      split
      · rfl
      · exact h.kept id hu
    · exact h.kept id hu
  · intro t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival t
  · show Agree k (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) :: seenAt device σS :: σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj]
    have hran : (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk :=
      ⟨by simp [seenAt, nextOf, hRS], hkind⟩
    obtain ⟨hl, hw, hk⟩ := entryStep_push device k (replay specs pp x k device P (seenAt device σS :: σS.seen)) σS
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) (plan specs pp x k device P σL) e hRS hwS het
    refine agree_next specs pp x k device h.replay _ _ _ RL ?_ ?_ ?_
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hl, hRL]
      refine forall₂_push h.replay.log ?_
      unfold entryOf
      split
      · exact .inl rfl
      · rename_i hnp
        simp only [not_or] at hnp
        have hqv : q = .verifier := by
          rcases hq with hq | hq
          · exact hq
          · exact absurd (hes.trans hq) hnp.1
        refine .inr ⟨⟨rfl, rfl, by simp⟩, ⟨rfl, hes.trans hqv, hnp.2⟩, het.symm ▸ rfl⟩
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hw, hwL]; exact h.replay.waits
    · rw [advance_run_ran specs pp x k device _ _ _ _ hran]
      rw [hk]
      intro q' id hq'
      rcases hq with rfl | rfl
      · rw [keptOf_not_prover _ _ _ (by rw [hes]; decide), hkL]
        unfold keptMv
        split
        · rename_i run place rs bytes spec pg
          rw [lookup_cons]
          split
          · rename_i hc'
            obtain ⟨rfl, rfl⟩ := hc'
            exact absurd ⟨rfl, hvq rfl run place rs bytes _ pg true rfl⟩ hq'
          · exact h.replay.kept q' id hq'
        · exact h.replay.kept q' id hq'
      · obtain ⟨hfw, hm⟩ := hpq rfl
        rw [hkL]
        unfold keptOf keptMv
        rw [hfw, hm]
        rcases mv with ⟨run, place, rs, bytes, spec, pg, kp⟩ | _ | _ | _ | _ | _
        · cases kp
          · exact h.replay.kept q' id hq'
          · simp only [Move.under, hes, ite_true]
            exact lookup_agree_cons h.replay.kept _ q' id hq'
        all_goals exact h.replay.kept q' id hq'

/-- **The simulation goes on where the entry's step is its own** (the prover's message to no one, or a wait) and the
list's makes no move inside entry `k`, the one the rebuilt list's step makes. -/
theorem rel_next_out (RS RL : Run) (c : ByteArray)
    (hJ : (plan specs pp x k device P σL).kind = .junk ∨ RS.log = σS.run.log)
    (hS : (∃ e : Entry, RS.log = σS.run.log.push e ∧ e.sender = .prover ∧ e.receivers = [] ∧
        RS.waits = σS.run.waits ∧ RS.kept = σS.run.kept) ∨
      (RS.log = σS.run.log ∧ RS.waits = σS.run.waits + 1 ∧ RS.kept = σS.run.kept))
    (hRL : step (sendAt device σL (plan specs pp x k device P σL).turn) (plan specs pp x k device P σL).turn.first
      [(.verifier, verifierMove specs pp x k device σL (rF (plan specs pp x k device P σL) c) (.wait none [])),
        (.prover, (plan specs pp x k device P σL).turn.move)] σL.run = .inr RL)
    (hout : RL.log.size + RL.waits = σL.run.log.size + σL.run.waits + 1 ∧ Log.inside RL.log k = Log.inside σL.run.log k ∧
      ∀ id, Uses S ppS xS id → lookup RL.kept .verifier id = lookup σL.run.kept .verifier id) :
    Rel specs pp x k (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  have hc := h.count
  obtain ⟨hcL, hinL, hkL⟩ := hout
  have hsS : shared RS.log = shared σS.run.log ∧ RS.log.size + RS.waits = σS.run.log.size + σS.run.waits + 1 ∧
      RS.kept = σS.run.kept := by
    rcases hS with ⟨e, h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3⟩
    · exact ⟨by rw [h1, shared_push_hidden _ _ h2 h3], by simp [h1, h4]; omega, h5⟩
    · exact ⟨by rw [h1], by simp [h1, h2]; omega, h3⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [nextOf]
    rw [hsS.1, hinL, h.shared]
  · simp only [nextOf]
    omega
  · intro id hu
    simp only [nextOf]
    rw [hsS.2.2, hkL id hu]
    exact h.kept id hu
  · intro t
    simp only [nextOf, turnOf]
    rw [hc]
    split
    · rfl
    · exact h.arrival t
  · show Agree k (Uses S ppS xS) (replay specs pp x k device P
      (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) :: seenAt device σS :: σS.seen)) _
    rw [replay_cons, plan_agree specs pp x k device P h.replay hdisj]
    have hran : ¬ ((seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).messages =
        (seenAt device σS).messages + 1 ∧ (plan specs pp x k device P σL).kind ≠ .junk) := by
      rintro ⟨hm, hk⟩
      rcases hJ with hJ | hJ
      · exact hk hJ
      · simp [seenAt, nextOf, hJ] at hm
    have hsend := sendAt_count device (replay specs pp x k device P (seenAt device σS :: σS.seen)) σL
      (by rw [forall₂_size h.replay.log, h.replay.waits]) (plan specs pp x k device P σL).turn
    have hvm := verifierMove_agree specs pp x k device h.replay hdisj (rF (plan specs pp x k device P σL) c)
      (.wait none [])
    obtain ⟨R', hR', hl, hw, hk⟩ := step_agree h.replay.log h.replay.waits h.replay.kept hRL
    have hrun : (advance specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
        (plan specs pp x k device P σL) (seenAt device σS)
        (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c))).run = R' := by
      rw [advance_run_list specs pp x k device _ _ _ _ hran]
      have : listStep specs pp x k device (replay specs pp x k device P (seenAt device σS :: σS.seen))
          (plan specs pp x k device P σL).turn
          (rF (plan specs pp x k device P σL)
            (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).coins) = .inr R' := by
        simp only [listStep]
        rw [show (seenAt device (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)).coins = c from rfl,
          hvm, hsend]
        exact hR'
      rw [this]
    refine agree_next specs pp x k device h.replay _ _ _ RL ?_ ?_ ?_
    · rw [hrun]; exact hl
    · rw [hrun]; exact hw
    · rw [hrun]; exact hk

end RelNext

section OneStep

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)
  (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)
  (ρS : Nat → Option ByteArray) (hρS : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρS n).isSome)
  (c : ByteArray)

include hk hv h hdisj in
/-- A message the list verifier sends in an entry besides `k` is of no id entry `k` uses. -/
theorem out_uses (r : Nat → Option ByteArray) (mv : Move) (hL : mv = listV specs pp x device σL r)
    (hj : ∃ j b, j ≠ k ∧ mv = Move.under j b) :
    ∀ run' place rs bytes spec pg, mv = .send run' place rs bytes spec pg true → ¬ Uses S ppS xS spec := by
  intro run' place rs bytes spec pg hmv
  obtain ⟨j, b, hjk, hb⟩ := hj
  obtain ⟨j', rest, hrun, hj', hu⟩ := listV_send S ppS xS hk hv h r (hL ▸ hmv)
  have hjj : j' = j := by
    rw [hmv] at hb
    rcases b with _ | _ | _ | _ | _ | _ <;> simp [Move.under] at hb
    rw [hrun] at hb; exact (List.cons.inj hb.1).1
  subst hjj
  exact hdisj _ j' (List.mem_zipIdx_iff_getElem?.mpr (by simp [hj'])) hjk spec hu

include hk hv h hdisj in
/-- A message entry `k`'s verifier sends, as the list's inside entry `k`, is of an id entry `k` uses. -/
theorem in_uses (r : Nat → Option ByteArray) (mv : Move) (hL : mv.under k = listV specs pp x device σL r) :
    ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp → Uses S ppS xS spec := by
  intro run place rs bytes spec pg kp hmv
  rw [hmv] at hL
  obtain ⟨j, rest, hrun, hj, hu⟩ := listV_send S ppS xS hk hv h r hL.symm
  simp only [List.cons.injEq] at hrun
  obtain ⟨hjk, -⟩ := hrun
  have hk' : (entries specs pp x)[j]? = some ⟨S, ppS, xS⟩ := hjk ▸ hk
  rw [List.getElem?_eq_getElem hj] at hk'
  rw [Option.some.inj hk'] at hu
  exact hu

include hk hv h hdisj hnd hρS

/-- **One step of the simulation**, coin for coin: where the entry's step with entry `k`'s verifier's randomness `ρS`
goes on, and the list's with the coins the two share goes on, the simulation goes on at the next states, the entry's
prover's device having flipped `c`. -/
theorem one_step (RS RL : Run)
    (h1 : step (sendAt device σS (turnOf (plan specs pp x k device P σL))) (turnOf (plan specs pp x k device P σL)).first
      [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] σS.run =
        .inr RS)
    (h2 : step (sendAt device σL (plan specs pp x k device P σL).turn) (plan specs pp x k device P σL).turn.first
      [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
        (.prover, (plan specs pp x k device P σL).turn.move)] σL.run = .inr RL) :
    Rel specs pp x k (Uses S ppS xS) device P
      (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
  have hsend := sendAt_turnOf device σS σL (plan specs pp x k device P σL) h.count
  have hsend' : ∀ q spec pg bytes, sendAt device σS (turnOf (plan specs pp x k device P σL)) q spec pg bytes =
      sendAt device σL (plan specs pp x k device P σL).turn q spec pg bytes := fun q spec pg bytes => by rw [hsend]
  -- where both steps make the same move `mv`, by `q`
  have same : ∀ q mv,
      pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
          some (q, mv) →
      pickOf (plan specs pp x k device P σL).turn.first
        [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
          (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv.under k) →
      (plan specs pp x k device P σL).kind ≠ .junk →
      (q = .prover → (plan specs pp x k device P σL).kind = .forward ∧
        (plan specs pp x k device P σL).turn.move = mv.under k) →
      Rel specs pp x k (Uses S ppS xS) device P
        (nextOf device σL (plan specs pp x k device P σL).turn RL
          (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
        (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c) := by
    intro q mv hS hL hkind hpq
    obtain ⟨e, hRS, hRL, hwS, hwL, hes, het, _, hkS, hkL⟩ :=
      same_inr (hsend' q) h.count hS hL RS RL h1 h2
    have hmem := pickOf_mem hL
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hmem
    have hq : q = .verifier ∨ q = .prover := by
      rcases hmem with ⟨hq, _⟩ | ⟨hq, _⟩
      · exact .inl hq
      · exact .inr hq
    have hvq : q = .verifier → ∀ run place rs bytes spec pg kp, mv = .send run place rs bytes spec pg kp →
        Uses S ppS xS spec := by
      intro hqv
      rcases hmem with ⟨_, hm⟩ | ⟨hq', _⟩
      · exact in_uses S ppS xS hk hv h hdisj _ mv hm
      · rw [hqv] at hq'; cases hq'
    exact rel_next_same S ppS xS h hdisj q mv hq hkind hpq hvq RS RL e hRS hRL hwS hwL hes het hkS hkL c
  cases hpk : (plan specs pp x k device P σL).kind with
  | forward =>
    obtain ⟨q, mv, hS, hL⟩ := pick_fwd S ppS xS hk hv h hnd ρS hρS c hpk
    refine same q mv hS hL (by rw [hpk]; decide) fun hqp => ⟨hpk, ?_⟩
    subst hqp
    have hm := pickOf_mem hS
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
    rcases hm with ⟨h', _⟩ | ⟨_, hm⟩
    · cases h'
    · have hmv : (turnOf (plan specs pp x k device P σL)).move = strip (plan specs pp x k device P σL).turn.move := by
        simp [turnOf, hpk]
      rw [hm, hmv, under_strip k _ (kind_forward specs pp x k device P σL hpk).2.1]
  | low =>
    by_cases hre : real (entryV device S ppS xS σS ρS) = true
    · obtain ⟨hS, hL⟩ := pick_lowR S ppS xS hk hv h hnd ρS hρS c hpk hre
      exact same _ _ hS hL (by rw [hpk]; decide) fun hqp => by cases hqp
    · simp only [Bool.not_eq_true] at hre
      obtain ⟨hS, _, _, hstep, hp⟩ := pick_lowW S ppS xS hk hv h hnd ρS hρS c hpk hre
      obtain ⟨hl, hw, hkp⟩ := step_none hS h1
      refine rel_next_out S ppS xS h hdisj RS RL c (.inr hl) (.inr ⟨hl, hw, hkp⟩) (hstep _ _ _ h2)
        (step_out (fun q mv hq => ⟨(hp q mv hq).1, fun run' place rs bytes spec pg hqv hmv => ?_⟩) h2)
      obtain ⟨hL, j, b, hj, hb⟩ := (hp q mv hq).2 hqv
      exact out_uses S ppS xS hk hv h hdisj _ mv hL ⟨j, b, by omega, hb⟩ run' place rs bytes spec pg hmv
  | junk =>
    obtain ⟨hS, q, mv, hL, hV, hin, hqv⟩ := pick_junk S ppS xS hk hv h hnd ρS hρS c hpk
    obtain ⟨e, hl, hes, her, hw, hkp⟩ := step_junk hS h1
    have hstep := step_congr (hL.trans hV.symm) (fun hn => by rw [hL] at hn; cases hn) h2
    refine rel_next_out S ppS xS h hdisj RS RL c (.inl hpk) (.inl ⟨e, hl, hes, her, hw, hkp⟩) hstep
      (step_out (fun q' mv' hq => ?_) h2)
    rw [hL] at hq
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hq)
    refine ⟨hin, fun run' place rs bytes spec pg hqv' hmv => ?_⟩
    obtain ⟨hL', hj⟩ := hqv hqv'
    exact out_uses S ppS xS hk hv h hdisj _ mv hL' hj run' place rs bytes spec pg hmv

end OneStep

end Core.Spec.ListSim
