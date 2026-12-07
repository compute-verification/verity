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

end Core.Spec.ListSim
