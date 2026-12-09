module

public import Proofs.Properties.Spec.ListWithPick

/-!
# A list's soundness from an entry's where entries have attesters: each party's moves

Where each honest party's walk over the list stops (`movesOf`), on any randomness: before entry `k` for a party that
moves before it (`belowOf`), at entry `k` where its move there does not pass, and after it otherwise. A party's move in
the list then stands for its move in entry `k` (`party_lift`), and is the same as the simulation's or one side of entry
`k` (`party_aside`).
-/

@[expose] public section

namespace Core.Spec.ListWith

open Verity ListSim Properties.Spec.Loop

theorem entryMoveOf_rand (q : Party) (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) (j : Nat)
    (held : Log) (d : Device) (r : Nat → Option ByteArray)
    (h : ∀ n, entryMoveOf q E o j held { d with randomness := fun _ => none } ≠ .flip n) :
    entryMoveOf q E o j held { d with randomness := r } = entryMoveOf q E o j held { d with randomness := fun _ => none } := by
  unfold entryMoveOf at h ⊢
  split
  · rw [if_pos (by assumption)] at h
    cases q with
    | prover => rfl
    | verifier => exact walk_rand_of _ d r _ _ _ _ _ _ _ h
    | attester n => exact walk_rand_of _ d r _ _ _ _ _ _ _ h
  · rfl

theorem entryMoveOf_flip (q : Party) (E : (S : Spec) × S.Params × S.Statement) (o : String → ByteArray) (j : Nat)
    (held : Log) (d : Device) (r : Nat → Option ByteArray) (n : Nat)
    (h : entryMoveOf q E o j held { d with randomness := fun _ => none } = .flip n) (hr : (r n).isSome) :
    real (entryMoveOf q E o j held { d with randomness := r }) = true := by
  unfold entryMoveOf at h ⊢
  split
  · rw [if_pos (by assumption)] at h
    cases q with
    | prover => cases h
    | verifier => exact walk_flip_of _ d r _ _ _ _ _ _ _ n h hr
    | attester n' => exact walk_flip_of _ d r _ _ _ _ _ _ _ n h hr
  · rw [if_neg (by assumption)] at h; cases h

theorem passes_not_flip {a : Move} (h : passes a = true) : ∀ n, a ≠ .flip n := by
  intro n hn; rw [hn] at h; cases h

section Moves

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (q : Party) (o : String → ByteArray)

theorem entryMoveOf_at_rand (σ : State) (r : Nat → Option ByteArray) (E : (S : Spec) × S.Params × S.Statement)
    (j : Nat) (h : ∀ n, entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q fun _ => none) ≠ .flip n) :
    entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r) =
      entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q fun _ => none) := by
  rw [deviceAt_rand device σ q r]
  exact entryMoveOf_rand q E o j _ _ r h

theorem entryMoveOf_at_flip (σ : State) (r : Nat → Option ByteArray) (E : (S : Spec) × S.Params × S.Statement)
    (j : Nat) (n : Nat) (h : entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q fun _ => none) = .flip n)
    (hr : (r n).isSome) : real (entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r)) = true := by
  rw [deviceAt_rand device σ q r]
  exact entryMoveOf_flip q E o j _ _ r n h hr

theorem movesOf_some (σ : State) (r : Nat → Option ByteArray) (mk : Move) (j : Nat) (a : Move) :
    firstAt (movesOf specs pp x k device q σ o r mk) = some (j, a) ↔
      ∃ h : j < (entries specs pp x).length,
        a = (if j = k then mk else
          entryMoveOf q (entries specs pp x)[j] o j (holdsAt device σ q) (deviceAt device σ q r)) ∧
        passes a = false ∧ ∀ i (hi : i < j), passes (if i = k then mk else
          entryMoveOf q (entries specs pp x)[i] o i (holdsAt device σ q) (deviceAt device σ q r)) = true :=
  firstAt_zipIdx_some (fun E j => if j = k then mk else
    entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r)) _ j a

theorem movesOf_none (σ : State) (r : Nat → Option ByteArray) (mk : Move) :
    firstAt (movesOf specs pp x k device q σ o r mk) = none ↔
      ∀ i (hi : i < (entries specs pp x).length), passes (if i = k then mk else
        entryMoveOf q (entries specs pp x)[i] o i (holdsAt device σ q) (deviceAt device σ q r)) = true :=
  firstAt_zipIdx_none (fun E j => if j = k then mk else
    entryMoveOf q E o j (holdsAt device σ q) (deviceAt device σ q r)) _

/-- Where party `q` moves in no entry before `k`, every entry's move before `k` passes, on any randomness. -/
theorem passes_before_of (σ : State) (hb : belowOf specs pp x k device q σ o = false) (r : Nat → Option ByteArray)
    (i : Nat) (hi : i < (entries specs pp x).length) (hik : i < k) :
    passes (entryMoveOf q (entries specs pp x)[i] o i (holdsAt device σ q) (deviceAt device σ q r)) = true := by
  have h0 : passes (entryMoveOf q (entries specs pp x)[i] o i (holdsAt device σ q)
      (deviceAt device σ q fun _ => none)) = true := by
    unfold belowOf at hb
    cases h : firstAt (movesOf specs pp x k device q σ o (fun _ => none) (.wait none [])) with
    | none =>
      have := (movesOf_none specs pp x k device q o σ _ _).mp h i hi
      rwa [if_neg (by omega)] at this
    | some ja =>
      obtain ⟨j, a⟩ := ja
      rw [h] at hb
      simp only [decide_eq_false_iff_not, Nat.not_lt] at hb
      obtain ⟨_, _, _, hall⟩ := (movesOf_some specs pp x k device q o σ _ _ j a).mp h
      have := hall i (by omega)
      rwa [if_neg (by omega)] at this
  rw [entryMoveOf_at_rand device q o σ r _ _ (passes_not_flip h0)]
  exact h0

/-- Where party `q` moves in no entry before `k` and entry `k`'s move does not pass, the walk stops at `k`. -/
theorem firstAt_k_of (σ : State) (hb : belowOf specs pp x k device q σ o = false)
    (hkl : k < (entries specs pp x).length) (r : Nat → Option ByteArray) (mk : Move) (hmk : passes mk = false) :
    firstAt (movesOf specs pp x k device q σ o r mk) = some (k, mk) := by
  refine (movesOf_some specs pp x k device q o σ r mk k mk).mpr ⟨hkl, by simp, hmk, fun i hi => ?_⟩
  rw [if_neg (by omega)]
  exact passes_before_of specs pp x k device q o σ hb r i (by omega) hi

/-- Where party `q` moves in no entry before `k` and entry `k`'s move passes, the walk stops after `k`, if anywhere. -/
theorem firstAt_high_of (σ : State) (hb : belowOf specs pp x k device q σ o = false) (r : Nat → Option ByteArray)
    (mk : Move) (hmk : passes mk = true) :
    ∀ j b, firstAt (movesOf specs pp x k device q σ o r mk) = some (j, b) → k < j := by
  intro j b h
  obtain ⟨hj, hb', hp, _⟩ := (movesOf_some specs pp x k device q o σ r mk j b).mp h
  by_contra hc
  rcases Nat.lt_or_ge j k with hlt | hge
  · rw [hb', if_neg (by omega), passes_before_of specs pp x k device q o σ hb r j hj hlt] at hp
    cases hp
  · have : j = k := by omega
    subst this
    rw [hb', if_pos rfl, hmk] at hp
    cases hp

/-- Two moves of entry `k` that pass leave the walk's first stop where it was. -/
theorem firstAt_swap_of (σ : State) (r : Nat → Option ByteArray) (mk mk' : Move) (h : passes mk = true)
    (h' : passes mk' = true) :
    firstAt (movesOf specs pp x k device q σ o r mk) = firstAt (movesOf specs pp x k device q σ o r mk') := by
  cases h1 : firstAt (movesOf specs pp x k device q σ o r mk) with
  | none =>
    symm
    refine (movesOf_none specs pp x k device q o σ r mk').mpr fun i hi => ?_
    have := (movesOf_none specs pp x k device q o σ r mk).mp h1 i hi
    by_cases hik : i = k
    · simp [hik, h']
    · simpa [hik] using this
  | some ja =>
    obtain ⟨j, a⟩ := ja
    obtain ⟨hj, ha, hpa, hall⟩ := (movesOf_some specs pp x k device q o σ r mk j a).mp h1
    have hjk : j ≠ k := by rintro rfl; rw [ha, if_pos rfl, h] at hpa; cases hpa
    symm
    refine (movesOf_some specs pp x k device q o σ r mk' j a).mpr ⟨hj, by rw [ha, if_neg hjk, if_neg hjk], hpa,
      fun i hi => ?_⟩
    have := hall i hi
    by_cases hik : i = k
    · simp [hik, h']
    · simpa [hik] using this

/-- Where party `q` moves in an entry `j` before `k`, its move there with randomness that has the bytes it flips is a
real one, and the walk stops there whatever entry `k`'s move is. -/
theorem firstAt_below_of (σ : State) (hb : belowOf specs pp x k device q σ o = true) (r : Nat → Option ByteArray)
    (hr : ∀ n, partyMove specs pp x k device q σ o (fun _ => none) (.wait none []) = .flip n → (r n).isSome) :
    ∃ j b, j < k ∧ real b = true ∧ ∀ mk, firstAt (movesOf specs pp x k device q σ o r mk) = some (j, b) := by
  unfold belowOf at hb
  cases h : firstAt (movesOf specs pp x k device q σ o (fun _ => none) (.wait none [])) with
  | none => rw [h] at hb; cases hb
  | some ja =>
    obtain ⟨j, a⟩ := ja
    rw [h] at hb
    simp only [decide_eq_true_eq] at hb
    obtain ⟨hj, ha, hpa, hall⟩ := (movesOf_some specs pp x k device q o σ _ _ j a).mp h
    rw [if_neg (by omega)] at ha
    let b := entryMoveOf q (entries specs pp x)[j] o j (holdsAt device σ q) (deviceAt device σ q r)
    have hbr : real b = true := by
      by_cases hf : ∃ n, a = .flip n
      · obtain ⟨n, rfl⟩ := hf
        have hv : partyMove specs pp x k device q σ o (fun _ => none) (.wait none []) = .flip n := by
          simp only [partyMove, ahead, h, Option.map_some, Option.getD_some]; rfl
        exact entryMoveOf_at_flip device q o σ r _ j n ha.symm (hr n hv)
      · push_neg at hf
        have : b = a := by
          rw [ha]; exact entryMoveOf_at_rand device q o σ r _ j (fun n hn => hf n (ha.trans hn))
        rw [this]
        rcases a with _ | _ | _ | n | _ | _
        · rfl
        · rfl
        · rfl
        · exact absurd rfl (hf n)
        · cases hpa
        · cases hpa
    refine ⟨j, b, hb, hbr, fun mk => (movesOf_some specs pp x k device q o σ r mk j b).mpr
      ⟨hj, by rw [if_neg (by omega)], passes_of_real hbr, fun i hi => ?_⟩⟩
    have := hall i hi
    rw [if_neg (by omega)] at this ⊢
    rw [entryMoveOf_at_rand device q o σ r _ _ (passes_not_flip this)]
    exact this

end Moves

theorem entries_length (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs) :
    (entries specs pp x).length = specs.length := by
  have := congrArg List.length (entries_fst specs pp x)
  simpa using this

theorem inEntry_under (k : Nat) (m : Move) (h : real m = true) : inEntry k (m.under k) = true := by
  cases m <;> simp_all [real, Move.under, inEntry]

theorem real_of_not_passes {a : Move} (hp : passes a = false) (hf : ∀ n, a ≠ .flip n) : real a = true := by
  rcases a with _ | _ | _ | n | _ | _
  · rfl
  · rfl
  · rfl
  · exact absurd rfl (hf n)
  · cases hp
  · cases hp

section Party

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (q : Party) (hq : q ≠ .prover) (σ : State) (turn : Turn)
  (hkl : k < (entries specs pp x).length)

/-- Party `q`'s move in entry `k` in the list's game at `σ`, with the randomness `r`. -/
def entryK (r : Nat → Option ByteArray) : Move :=
  entryMoveOf q (entries specs pp x)[k] turn.observed k (holdsAt device σ q) (deviceAt device σ q r)

/-- Party `q`'s move in the list's game at `σ`, with the randomness `r`. -/
def listMove (r : Nat → Option ByteArray) : Move :=
  moveAt (fun p g => build (Spec.list specs) pp p x g) device σ turn r q

include hq hkl in
theorem listMove_of (r : Nat → Option ByteArray) :
    let ms := movesOf specs pp x k device q σ turn.observed r (entryK specs pp x k device q σ turn hkl r)
    (∀ m, ahead ms = some m → listMove specs pp x device q σ turn r = m) ∧
      (ahead ms = none → ms.any (fun (_, m) => m matches .wait _ _) →
        ∃ wake senders, listMove specs pp x device q σ turn r = .wait wake senders) ∧
      (ahead ms = none → real (listMove specs pp x device q σ turn r) = true →
        (∃ path place reason, listMove specs pp x device q σ turn r = .abort path place reason) ∨
          q = .verifier ∧ ∃ result, listMove specs pp x device q σ turn r = .output [] specs.length result) := by
  intro ms
  have M := moveAt_list specs pp x device q hq σ turn r
  have hms : ms = (entries specs pp x).zipIdx.map fun (E, j) =>
      (j, entryMoveOf q E turn.observed j (holdsAt device σ q) (deviceAt device σ q r)) := by
    simp only [ms, movesOf, entryK]
    refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
    by_cases hj : j = k
    · subst hj
      have := List.mem_zipIdx_iff_getElem?.mp hE
      rw [List.getElem?_eq_some_iff] at this
      obtain ⟨_, h2⟩ := this
      simp only [ite_true, h2]
    · simp only [hj, ite_false]
  rw [hms]
  exact M

include hq hkl in
/-- **Where party `q` moves in no entry before `k`**, its move in the list stands for its move in entry `k`, on
randomness with the bytes it flips there. -/
theorem party_lift (hb : belowOf specs pp x k device q σ turn.observed = false) (r : Nat → Option ByteArray)
    (hr : ∀ n, entryK specs pp x k device q σ turn hkl (fun _ => none) = .flip n → (r n).isSome) :
    Lifts k (entryK specs pp x k device q σ turn hkl r) (listMove specs pp x device q σ turn r) := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl r
  have hnf : ∀ n, entryK specs pp x k device q σ turn hkl r ≠ .flip n := by
    intro n hn
    by_cases hf : ∃ m, entryK specs pp x k device q σ turn hkl (fun _ => none) = .flip m
    · obtain ⟨m, hm⟩ := hf
      have := entryMoveOf_at_flip device q turn.observed σ r _ k m hm (hr m hm)
      simp only [entryK] at hn; rw [hn] at this; cases this
    · push_neg at hf
      have := entryMoveOf_at_rand device q turn.observed σ r _ k hf
      simp only [entryK] at hn hf; rw [this] at hn; exact hf n hn
  by_cases hre : real (entryK specs pp x k device q σ turn hkl r) = true
  · left
    refine ⟨hre, LM.1 _ ?_⟩
    simp only [ahead, firstAt_k_of specs pp x k device q turn.observed σ hb hkl r _ (passes_of_real hre),
      Option.map_some]
  · right
    simp only [Bool.not_eq_true] at hre
    refine ⟨hre, fun hrl => ?_⟩
    have hp := passes_of_not_real hre hnf
    cases hf : firstAt (movesOf specs pp x k device q σ turn.observed r (entryK specs pp x k device q σ turn hkl r)) with
    | some jb =>
      obtain ⟨j, b⟩ := jb
      have hj := firstAt_high_of specs pp x k device q turn.observed σ hb r _ hp j b hf
      rw [LM.1 (b.under j) (by simp [ahead, hf])]
      exact .inl (high_under k j b hj)
    | none =>
      rcases LM.2.2 (by simp [ahead, hf]) hrl with ⟨path, place, reason, ha⟩ | ⟨_, result, ho⟩
      · right; rw [ha]; rfl
      · left
        rw [ho]
        intro i rest hpos
        simp only [Move.position, List.nil_append, List.cons.injEq] at hpos
        rw [← hpos.1, ← entries_length specs pp x]
        exact hkl

include hq hkl in
/-- **Where party `q` moves in an entry before `k`**, its move in the list there is real, and is the simulation's,
on randomness with the bytes it flips there. -/
theorem party_early (hb : belowOf specs pp x k device q σ turn.observed = true) (r : Nat → Option ByteArray)
    (hr : ∀ n, partyMove specs pp x k device q σ turn.observed (fun _ => none) (.wait none []) = .flip n →
      (r n).isSome) :
    listMove specs pp x device q σ turn r = partyMove specs pp x k device q σ turn.observed r (.wait none []) ∧
      real (listMove specs pp x device q σ turn r) = true ∧
      ∃ j rest, (listMove specs pp x device q σ turn r).position = j :: rest ∧ j < k := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl r
  obtain ⟨j, b, hjk, hbr, hall⟩ := firstAt_below_of specs pp x k device q turn.observed σ hb r hr
  have hl : listMove specs pp x device q σ turn r = b.under j := LM.1 _ (by simp [ahead, hall])
  refine ⟨?_, ?_, j, b.position, ?_, hjk⟩
  · rw [hl]; simp [partyMove, ahead, hall]
  · rw [hl, real_under]; exact hbr
  · rw [hl]; exact position_under _ _ hbr

theorem partyMove_under (σ' : State) (o : String → ByteArray) (r : Nat → Option ByteArray)
    (h : real (partyMove specs pp x k device q σ' o r (.wait none [])) = true) :
    ∃ j b, j ≠ k ∧ real b = true ∧ partyMove specs pp x k device q σ' o r (.wait none []) = b.under j := by
  unfold partyMove at h ⊢
  cases hf : firstAt (movesOf specs pp x k device q σ' o r (.wait none [])) with
  | none => simp [ahead, hf] at h; cases h
  | some jb =>
    obtain ⟨j, b⟩ := jb
    obtain ⟨_, hb', hp, _⟩ := (movesOf_some specs pp x k device q o σ' r _ j b).mp hf
    have hjk : j ≠ k := by rintro rfl; rw [hb', if_pos rfl] at hp; cases hp
    simp only [ahead, hf, Option.map_some, Option.getD_some] at h ⊢
    exact ⟨j, b, hjk, by rwa [real_under] at h, rfl⟩

include hq hkl in
/-- **Where party `q` moves in no entry before `k`**, its move in the list is the simulation's where its move in
entry `k` passes, and else it is in entry `k` and the simulation's is after it; where the simulation's has no move,
the list's is after entry `k` or an abort. -/
theorem party_aside (hb : belowOf specs pp x k device q σ turn.observed = false) (rL rW : Nat → Option ByteArray)
    (hr : ∀ n, entryK specs pp x k device q σ turn hkl (fun _ => none) = .flip n → (rL n).isSome)
    (heq : passes (entryK specs pp x k device q σ turn hkl (fun _ => none)) = true → rL = rW) :
    listMove specs pp x device q σ turn rL = partyMove specs pp x k device q σ turn.observed rW (.wait none []) ∨
      (real (partyMove specs pp x k device q σ turn.observed rW (.wait none [])) = false ∧
        (real (listMove specs pp x device q σ turn rL) = true →
          High k (listMove specs pp x device q σ turn rL) ∨ aborts (listMove specs pp x device q σ turn rL) = true)) ∨
      ((real (listMove specs pp x device q σ turn rL) = true → inEntry k (listMove specs pp x device q σ turn rL) = true) ∧
        (real (partyMove specs pp x k device q σ turn.observed rW (.wait none [])) = true →
          High k (partyMove specs pp x k device q σ turn.observed rW (.wait none [])))) := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl rL
  by_cases hp : passes (entryK specs pp x k device q σ turn hkl (fun _ => none)) = true
  · have he := heq hp
    subst he
    have hek : entryK specs pp x k device q σ turn hkl rL = entryK specs pp x k device q σ turn hkl (fun _ => none) :=
      entryMoveOf_at_rand device q turn.observed σ rL _ k (passes_not_flip hp)
    have hsw := firstAt_swap_of specs pp x k device q turn.observed σ rL (entryK specs pp x k device q σ turn hkl rL)
      (.wait none []) (by rw [hek]; exact hp) rfl
    cases hf : firstAt (movesOf specs pp x k device q σ turn.observed rL (.wait none [])) with
    | some jb =>
      obtain ⟨j, b⟩ := jb
      left
      rw [hf] at hsw
      rw [LM.1 (b.under j) (by simp [ahead, hsw])]
      simp [partyMove, ahead, hf]
    | none =>
      right; left
      rw [hf] at hsw
      refine ⟨by simp [partyMove, ahead, hf, real], fun hrl => ?_⟩
      rcases LM.2.2 (by simp [ahead, hsw]) hrl with ⟨path, place, reason, ha⟩ | ⟨_, result, ho⟩
      · right; rw [ha]; rfl
      · left
        rw [ho]
        intro i rest hpos
        simp only [Move.position, List.nil_append, List.cons.injEq] at hpos
        rw [← hpos.1, ← entries_length specs pp x]
        exact hkl
  · simp only [Bool.not_eq_true] at hp
    right; right
    have hre : real (entryK specs pp x k device q σ turn hkl rL) = true := by
      by_cases hf : ∃ m, entryK specs pp x k device q σ turn hkl (fun _ => none) = .flip m
      · obtain ⟨m, hm⟩ := hf
        exact entryMoveOf_at_flip device q turn.observed σ rL _ k m hm (hr m hm)
      · push_neg at hf
        have := entryMoveOf_at_rand device q turn.observed σ rL _ k hf
        simp only [entryK] at hf hp ⊢
        rw [this]
        exact real_of_not_passes hp hf
    have hl : listMove specs pp x device q σ turn rL = (entryK specs pp x k device q σ turn hkl rL).under k := LM.1 _ (by
      simp only [ahead, firstAt_k_of specs pp x k device q turn.observed σ hb hkl rL _ (passes_of_real hre),
        Option.map_some])
    refine ⟨fun _ => by rw [hl]; exact inEntry_under k _ hre, fun hrw => ?_⟩
    unfold partyMove at hrw ⊢
    cases hf : firstAt (movesOf specs pp x k device q σ turn.observed rW (.wait none [])) with
    | none => simp [ahead, hf, real] at hrw
    | some jb =>
      obtain ⟨j, b⟩ := jb
      have hj := firstAt_high_of specs pp x k device q turn.observed σ hb rW _ rfl j b hf
      simp only [ahead, hf, Option.map_some, Option.getD_some]
      exact high_under k j b hj

end Party

end Core.Spec.ListWith
