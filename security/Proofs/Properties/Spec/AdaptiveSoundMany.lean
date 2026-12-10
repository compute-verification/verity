module

public import Proofs.Properties.Spec.AdaptiveSound

/-!
# An adaptive spec's soundness from its spec's, with any number of parties

Where the run has a party besides the prover and the verifier, the verifier relays the first message to every party,
and the run of `S` is at place 2. Until the relay the adaptive run is the two-party one's prefix; at the relay, either
the statement reads to nothing or an attester holds a stray message at place 1, and the run is never accepted, or the
run from there on is coupled to the list of `S` alone, against a list prover that replays the adaptive run.
-/

@[expose] public section

namespace Core.Spec

open Verity AllSim AllWith Properties.Spec.Loop
open scoped ENNReal

section Receivers

/-- An entry with no receivers: what a party's walk reads of an entry it holds. -/
abbrev nr (e : Entry) : Entry := { e with receivers := [] }

theorem nr_run (e : Entry) : (nr e).run = e.run ∧ (nr e).place = e.place := ⟨rfl, rfl⟩

theorem message_nr {L L' : Log} (h : L.map nr = L'.map nr) (p : Nat) :
    (L.message p).map nr = (L'.message p).map nr := by
  rw [← message_map L nr nr_run, ← message_map L' nr nr_run, h]

theorem without_nr {L L' : Log} (h : L.map nr = L'.map nr) (p : Nat) :
    (L.without p).map nr = (L'.without p).map nr := by
  rw [← without_map nr nr_run p L, ← without_map nr nr_run p L', h]

theorem inside_nr (L : Log) (k : Nat) : (L.inside k).map nr = Log.inside (L.map nr) k := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_map, Array.toList_filterMap, List.map_filterMap, List.filterMap_map]
  apply List.filterMap_congr
  intro e _
  obtain ⟨r, _, _, _, _, _⟩ := e
  rcases r with _ | ⟨a, r⟩
  · rfl
  · simp only [Function.comp]
    split <;> rfl

theorem outside_nr (L : Log) (k : Nat) : (L.outside k).map nr = Log.outside (L.map nr) k := by
  apply Array.ext'
  simp only [Log.outside, Array.toList_map, Array.toList_filter, List.filter_map]
  rfl

theorem find_nr (L : Log) (q : Entry → Bool) (hq : ∀ e, q (nr e) = q e) : (L.find? q).map nr = (L.map nr).find? q := by
  rw [Array.find?_map, show q ∘ nr = q from funext hq]

theorem step_nr {W : Type} (m : Message W) (p : Party) (d : Capabilities) (id : String) (parties : List Party)
    (g : p.Reads W) {L L' : Log} (hL : L.map nr = L'.map nr) (h : Held) :
    (∃ mv, m.step p d id parties g L h = .move mv ∧ m.step p d id parties g L' h = .move mv) ∨
    ∃ r M M' h', m.step p d id parties g L h = .on r M h' ∧ m.step p d id parties g L' h = .on r M' h' ∧
      M.map nr = M'.map nr := by
  have hm := message_nr hL h.size
  unfold Message.step
  dsimp only
  rcases h1 : L.message h.size with _ | e <;> rcases h2 : L'.message h.size with _ | e' <;>
    rw [h1, h2] at hm <;> simp only [Option.map_none, Option.map_some, reduceCtorEq, Option.some.injEq] at hm
  · exact .inl ⟨_, rfl, rfl⟩
  · have hs : e.sender = e'.sender := by simpa using congrArg Entry.sender hm
    have hb : e.bytes = e'.bytes := by simpa using congrArg Entry.bytes hm
    have ht : e.time = e'.time := by simpa using congrArg Entry.time hm
    simp only [hs, hb, ht]
    split_ifs <;> first | exact .inl ⟨_, rfl, rfl⟩ | exact .inr ⟨_, _, _, _, rfl, rfl, without_nr hL _⟩

theorem lastMove_nr {p : Party} (hp : p ≠ .verifier) (d : Capabilities) (id : String) (check : View Unit → Flock.V Unit)
    {L L' : Log} (hL : L.map nr = L'.map nr) (h : Held) : lastMove p d id check L h = lastMove p d id check L' h := by
  have hf : (L.find? (·.sender != p)).map nr = (L'.find? (·.sender != p)).map nr := by
    rw [find_nr L _ (fun _ => rfl), find_nr L' _ (fun _ => rfl), hL]
  have hpv : (p != .verifier) = true := by simpa using hp
  unfold lastMove
  dsimp only
  simp only [hpv, ite_true]
  rcases h1 : L.find? (·.sender != p) with _ | e <;> rcases h2 : L'.find? (·.sender != p) with _ | e' <;>
    rw [h1, h2] at hf <;> simp only [Option.map_none, Option.map_some, reduceCtorEq, Option.some.injEq] at hf
  · simp only [h1, h2]
  · have hr : e.run = e'.run := by simpa using congrArg Entry.run hf
    have hpl : e.place = e'.place := by simpa using congrArg Entry.place hf
    simp only [h1, h2, hr, hpl]

/-- **A party's walk but the verifier's reads no receivers** of the entries it holds. -/
theorem walk_nr (p : Party) (hp : p ≠ .verifier) (d : Capabilities) :
    ∀ {W : Type} (O : Order W) (id : String) (parties : List Party) (g : p.Reads W) (L L' : Log) (h : Held)
      (w : Option Waits), L.map nr = L'.map nr → O.walk p d id parties g L h w = O.walk p d id parties g L' h w := by
  intro W O
  induction O with
  | round m next ih =>
    intro id parties g L L' h w hL
    rw [walk_round_of, walk_round_of]
    split
    · exact ih none id parties g L L' (h.push none) w hL
    · rcases w with _ | ⟨wake, senders⟩
      · rcases step_nr m p d id parties g hL h with ⟨mv, h1, h2⟩ | ⟨r, M, M', h', h1, h2, hM⟩
        · simp only [h1, h2]
        · simp only [h1, h2]
          exact ih r id parties g M M' h' none hM
      · rfl
  | run inner input inside order next ihO ihN =>
    intro id parties g L L' h w hL
    rw [walk_run_of, walk_run_of]
    have hi : (if inside.contains p then
          order.walk p d inner inside (Party.Reads.map (input · h) p g) (L.inside h.size) #[] none
        else .done none) = (if inside.contains p then
          order.walk p d inner inside (Party.Reads.map (input · h) p g) (L'.inside h.size) #[] none
        else .done none) := by
      split
      · exact ihO _ _ _ _ _ _ _ (by rw [inside_nr, inside_nr, hL])
      · rfl
    rw [hi]
    have ho : (L.outside h.size).map nr = (L'.outside h.size).map nr := by rw [outside_nr, outside_nr, hL]
    split
    · exact ihN _ _ _ _ _ _ _ ho
    · exact ihN _ _ _ _ _ _ _ ho
    · rfl
  | last check =>
    intro id parties g L L' h w hL
    rw [walk_last_of, walk_last_of]
    rcases w with _ | ⟨wake, senders⟩
    · exact lastMove_nr hp d id check hL h
    · rfl

end Receivers

section Positions

variable (K : Nat) (hK : 0 < K)
include hK

omit hK in
theorem lpos_inner (u : List Nat) (hu : u ≠ []) : lpos K (K :: u) = false := by
  simp [lpos, hu]

omit hK in
theorem lpos_last : lpos K [K + 1] = false := by
  simp [lpos]

omit hK in
/-- **The positions `lpos` takes are closed downwards.** -/
theorem lpos_down {p p' : List Nat} (h : p < p' ∨ p = p') (hne : p ≠ []) (hp' : lpos K p' = true) : lpos K p = true := by
  rcases h with h | rfl
  · rcases p with _ | ⟨a, r⟩
    · exact absurd rfl hne
    rcases p' with _ | ⟨a', r'⟩
    · simp [lpos] at hp'
    rcases lpos_true K hp' with h' | ⟨rfl, rfl⟩
    · rcases List.cons_lt_cons_iff.mp h with h | ⟨rfl, -⟩
      · simp [lpos]; omega
      · simp [lpos, h']
    · rcases List.cons_lt_cons_iff.mp h with h | ⟨rfl, h⟩
      · simp [lpos, h]
      · simp at h
  · exact hp'

theorem pos_inner {p : List Nat} (hp : lpos K p = false) (hne : p ≠ []) (u : List Nat) :
    (p < K :: u ↔ swP K p < 0 :: u) ∧ (p = K :: u ↔ swP K p = 0 :: u) := by
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases swP_inner K hK hp with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs]
  · simp
  · refine ⟨?_, ?_⟩ <;> simp [List.cons_lt_cons_iff] <;> omega

theorem pos_last {p : List Nat} (hp : lpos K p = false) (hne : p ≠ []) : p < [K + 1] ↔ swP K p < [1] := by
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases swP_inner K hK hp with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs] <;> simp [List.cons_lt_cons_iff]
  omega

theorem pos_last_ge {p : List Nat} (hp : lpos K p = false) (hne : p ≠ []) (h : [K + 1] < p ∨ [K + 1] = p) :
    [1] < swP K p := by
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases swP_inner K hK hp with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs]
  · rcases h with h | h <;> simp [List.cons_lt_cons_iff] at h
  · rcases h with h | h <;> simp [List.cons_lt_cons_iff] at h ⊢ <;> omega

theorem pos_sw {p p' : List Nat} (hp : lpos K p = false) (hne : p ≠ []) (hp' : lpos K p' = false) (hne' : p' ≠ []) :
    (p < p' ↔ swP K p < swP K p') ∧ (p = p' ↔ swP K p = swP K p') := by
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases p' with _ | ⟨a', r'⟩
  · exact absurd rfl hne'
  rcases swP_inner K hK hp with ⟨h1, -, hs⟩ | ⟨h1, hs⟩ <;>
    rcases swP_inner K hK hp' with ⟨h2, -, hs'⟩ | ⟨h2, hs'⟩ <;> rw [hs, hs'] <;> subst_vars <;>
    refine ⟨?_, ?_⟩ <;> simp [List.cons_lt_cons_iff] <;> omega

end Positions

section Kinds

variable (K : Nat)

/-- A move of the adaptive run and the list's that no step goes on past without ending the run with no bit. -/
def Dead (q : Party) (a : Move) : Prop :=
  (∃ r pl w, a = .abort r pl w) ∨ (∃ r pl res, a = .output r pl res ∧ q ≠ .verifier)

/-- An honest party's moves in the two games: one move of the run of `S`, at place `K` and at place 0; its last move;
or an abort with its path swapped. -/
def HRel (a b : Move) : Prop :=
  (∃ i : Move, a = i.under K ∧ b = i.under 0) ∨ LastRel K a b ∨ ∃ r pl w, a = .abort r pl w ∧ b = .abort (sw K r) pl w

/-- A party's real moves in the two games, as their positions go: in the run of `S`; the last move; or a move at a
position past `lpos`, with its path swapped. -/
def Kind (a b : Move) : Prop :=
  (∃ i : Move, real i = true ∧ a = i.under K ∧ b = i.under 0) ∨ (∃ r r', a = .output [] (K + 1) r' ∧ b = .output [] 1 r) ∨
    (real a = true ∧ lpos K a.position = false ∧ b = swM K a)

/-- The moves a step that goes on or ends with bit 1 can make, with the list's beside them: the run of `S`'s, the
verifier's last, or the prover's past `lpos`. -/
def PK (q : Party) (a b : Move) : Prop :=
  (∃ i : Move, real i = true ∧ a = i.under K ∧ b = i.under 0) ∨
    (q = .verifier ∧ ∃ r r', a = .output [] (K + 1) r' ∧ b = .output [] 1 r ∧ (r' = .ok () → r = .ok ())) ∨
    (q = .prover ∧ real a = true ∧ lpos K a.position = false ∧ b = swM K a)

variable {K} (hK : 0 < K)
include hK

omit hK in
theorem PK.lpos {q : Party} {a b : Move} (h : PK K q a b) : lpos K a.position = false := by
  rcases h with ⟨i, hi, rfl, -⟩ | ⟨-, r, r', rfl, -⟩ | ⟨-, -, h, -⟩
  · rw [position_under i K hi]
    exact lpos_inner K _ (position_ne_nil i hi)
  · exact lpos_last K
  · exact h

omit hK in
theorem PK.real {q : Party} {a b : Move} (h : PK K q a b) : real a = true := by
  rcases h with ⟨i, hi, rfl, -⟩ | ⟨-, r, r', rfl, -⟩ | ⟨-, h, -⟩
  · rw [real_under]; exact hi
  · rfl
  · exact h

omit hK in
theorem gt_iff_of {x y x' y' : List Nat} (h1 : x < y ↔ x' < y') (h2 : x = y ↔ x' = y') : y < x ↔ y' < x' := by
  have key : ∀ {x y : List Nat}, y < x ↔ ¬ x < y ∧ x ≠ y := fun {x y} => by
    constructor
    · intro h
      exact ⟨fun h' => List.lt_asymm h h', fun he => List.lt_irrefl _ (he ▸ h)⟩
    · rintro ⟨h1, h2⟩
      rcases Std.lt_trichotomy x y with h | h | h
      · exact absurd h h1
      · exact absurd h h2
      · exact h
  rw [@key x y, @key x' y', h1, ne_eq, h2, ne_eq]

/-- **The order of a picked move against any other carries over to the list's**, where the picked one is `PK`. -/
theorem before_kind {q p : Party} {a b a' b' : Move} (hq : PK K q a b) (hp : Kind K a' b')
    (h : Before (q, a) (p, a')) : Before (q, b) (p, b') := by
  unfold Before at h ⊢
  simp only at h ⊢
  rcases hq with ⟨i, hi, rfl, rfl⟩ | ⟨rfl, r, r', rfl, rfl, -⟩ | ⟨rfl, ha, hl, rfl⟩
  · rw [position_under i K hi] at h
    rw [position_under i 0 hi]
    rcases hp with ⟨j, hj, rfl, rfl⟩ | ⟨s, s', rfl, rfl⟩ | ⟨ha', hl', rfl⟩
    · rw [position_under j K hj] at h
      rw [position_under j 0 hj]
      simpa [List.cons_lt_cons_iff] using h
    · left
      simp [Move.position, List.cons_lt_cons_iff]
    · rw [position_swM]
      obtain ⟨h1, h2⟩ := pos_inner K hK hl' (position_ne_nil a' ha') i.position
      rcases h with h | ⟨he, hah⟩
      · exact .inl ((gt_iff_of h1 h2).mp h)
      · exact .inr ⟨(h2.mp he.symm).symm, hah⟩
  · rcases hp with ⟨j, hj, rfl, rfl⟩ | ⟨s, s', rfl, rfl⟩ | ⟨ha', hl', rfl⟩
    · rw [position_under j K hj] at h
      rcases h with h | ⟨h, -⟩ <;> simp [Move.position, List.cons_lt_cons_iff] at h
    · rcases h with h | ⟨-, hah⟩
      · simp [Move.position] at h
      · exact .inr ⟨rfl, hah⟩
    · rw [position_swM]
      exact .inl (pos_last_ge K hK hl' (position_ne_nil a' ha') (h.imp (fun h => h) fun h => h.1))
  · have hne := position_ne_nil a ha
    rcases hp with ⟨j, hj, rfl, rfl⟩ | ⟨s, s', rfl, rfl⟩ | ⟨ha', hl', rfl⟩
    · rw [position_under j K hj] at h
      rw [position_under j 0 hj, position_swM]
      obtain ⟨h1, h2⟩ := pos_inner K hK hl hne j.position
      rcases h with h | ⟨he, hah⟩
      · exact .inl (h1.mp h)
      · exact .inr ⟨h2.mp he, hah⟩
    · rw [position_swM]
      rcases h with h | ⟨-, hah⟩
      · exact .inl ((pos_last K hK hl hne).mp h)
      · simp [Party.ahead] at hah
    · rw [position_swM, position_swM]
      obtain ⟨h1, h2⟩ := pos_sw K hK hl hne hl' (position_ne_nil a' ha')
      rcases h with h | ⟨he, hah⟩
      · exact .inl (h1.mp h)
      · exact .inr ⟨h2.mp he, hah⟩

end Kinds

section StepMany

variable (K : Nat) (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (runT runL : Run)
  (hc : runT.log.size + runT.waits = runL.log.size + runL.waits) (hbit : runT.bit = false)

include hbit in
theorem out_dead {fT : Bool} {LT : List (Party × Move)} {q : Party} {a : Move} (oL : Run ⊕ Run)
    (hT : pickOf fT LT = some (q, a)) (hd : Dead q a) : Out K runT runL (step send fT LT runT) oL := by
  unfold Out step
  rw [hT]
  rcases hd with ⟨r, pl, w, rfl⟩ | ⟨r, pl, res, rfl, hq⟩
  · exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
  · cases q with
    | verifier => exact absurd rfl hq
    | prover => exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩
    | attester n => exact ⟨fun RT h => (by cases h), fun RT h hb => (by cases h; simp [hbit] at hb)⟩

theorem mem_pairs {l : List Party} {g : Party → Move} {q : Party} {a : Move} :
    (q, a) ∈ l.map (fun p => (p, g p)) ↔ q ∈ l ∧ a = g q := by
  constructor
  · intro h
    obtain ⟨p, hp, he⟩ := List.mem_map.mp h
    cases he
    exact ⟨hp, rfl⟩
  · rintro ⟨hq, rfl⟩
    exact List.mem_map.mpr ⟨q, hq, rfl⟩

variable {K} (hK : 0 < K)
include hK hc hbit

/-- **A step of the adaptive run beside the list's, among any parties**: where each honest party's moves are related
(`HRel`), and the list prover's move is the adaptive one's with its path swapped, first where the adaptive one asks to be
or its move is `least`. -/
theorem step_many (l : List Party) (hP : .prover ∈ l) (gT gL : Party → Move) (f : Bool)
    (hpr : gL .prover = swM K (gT .prover)) (hrel : ∀ p ∈ l, p ≠ .prover → HRel K (gT p) (gL p)) :
    Out K runT runL (step send f (l.map fun p => (p, gT p)) runT)
      (step send (f || least K (gT .prover)) (l.map fun p => (p, gL p)) runL) := by
  have dT := distinct_map l gT
  have dL := distinct_map l gL
  have hreal : ∀ p ∈ l, real (gL p) = real (gT p) := by
    intro p hp
    by_cases hpp : p = .prover
    · subst hpp
      rw [hpr, real_swM]
    · rcases hrel p hp hpp with ⟨i, h1, h2⟩ | ⟨r, r', h1, h2, -⟩ | ⟨r, pl, w, h1, h2⟩
      · rw [h1, h2, real_under, real_under]
      · rw [h1, h2]; rfl
      · rw [h1, h2]; rfl
  have inT : ∀ {p}, p ∈ l → real (gT p) = true → (p, gT p) ∈ (l.map fun p => (p, gT p)).filter fun y => real y.2 :=
    fun hp hr => List.mem_filter.mpr ⟨mem_pairs.mpr ⟨hp, rfl⟩, hr⟩
  by_cases hfirst : (f && real (gT .prover)) = true
  · have hf : f = true := by simp only [Bool.and_eq_true] at hfirst; exact hfirst.1
    have hr : real (gT .prover) = true := by simp only [Bool.and_eq_true] at hfirst; exact hfirst.2
    have hT : pickOf f (l.map fun p => (p, gT p)) = some (.prover, gT .prover) := by
      rw [hf]; exact pickOf_prover dT (mem_pairs.mpr ⟨hP, rfl⟩) hr
    have hL : pickOf (f || least K (gT .prover)) (l.map fun p => (p, gL p)) = some (.prover, swM K (gT .prover)) := by
      rw [hf, Bool.true_or]
      exact pickOf_prover dL (mem_pairs.mpr ⟨hP, hpr.symm⟩) (by rw [real_swM]; exact hr)
    exact out_prover K send runT runL hc hbit hr hT hL
  have hT0 : pickOf f (l.map fun p => (p, gT p)) = firstMove (l.map fun p => (p, gT p)) :=
    pickOf_firstMove fun hf m hm => by
      obtain ⟨-, rfl⟩ := mem_pairs.mp hm
      simpa [hf] using hfirst
  have bT := firstMove_best dT
  by_cases hleast : least K (gT .prover) = true
  · have hpl : real (gT .prover) = true ∧ lpos K (gT .prover).position = true := by
      simpa [least] using hleast
    have hL : pickOf (f || least K (gT .prover)) (l.map fun p => (p, gL p)) = some (.prover, swM K (gT .prover)) := by
      rw [hleast, Bool.or_true]
      exact pickOf_prover dL (mem_pairs.mpr ⟨hP, hpr.symm⟩) (by rw [real_swM]; exact hpl.1)
    rcases hX : firstMove (l.map fun p => (p, gT p)) with _ | ⟨q, a⟩
    · rw [hX] at bT
      have := inT hP hpl.1
      simp only [Best] at bT
      rw [bT] at this
      cases this
    rw [hX] at bT
    have hpick := hT0.trans hX
    obtain ⟨hmem, hall⟩ := bT
    obtain ⟨hql, rfl⟩ := mem_pairs.mp (List.mem_filter.mp hmem).1
    have har : real (gT q) = true := by simpa using (List.mem_filter.mp hmem).2
    by_cases hqp : q = .prover
    · subst hqp
      exact out_prover K send runT runL hc hbit hpl.1 hpick hL
    rcases hall _ (inT hP hpl.1) with he | hb
    · exact absurd (congrArg Prod.fst he).symm hqp
    have hlp : lpos K (gT q).position = true :=
      lpos_down K (hb.imp (fun h => h) fun h => h.1) (position_ne_nil _ har) hpl.2
    rcases hrel q hql hqp with ⟨i, h1, h2⟩ | ⟨r, r', h1, h2, -⟩ | ⟨r, pl, w, h1, -⟩
    · rw [h1, real_under] at har
      rw [h1, position_under i K har, lpos_inner K _ (position_ne_nil i har)] at hlp
      cases hlp
    · by_cases hqv : q = .verifier
      · rw [h1] at hlp
        simp [Move.position, lpos] at hlp
      · exact out_dead K send runT runL hbit _ hpick (.inr ⟨[], K + 1, r', h1, hqv⟩)
    · exact out_dead K send runT runL hbit _ hpick (.inl ⟨r, pl, w, h1⟩)
  have hleast' : least K (gT .prover) = false := by simpa using hleast
  rw [hleast', Bool.or_false]
  have hL0 : pickOf f (l.map fun p => (p, gL p)) = firstMove (l.map fun p => (p, gL p)) :=
    pickOf_firstMove fun hf m hm => by
      obtain ⟨-, rfl⟩ := mem_pairs.mp hm
      rw [hpr, real_swM]
      simpa [hf] using hfirst
  rcases hX : firstMove (l.map fun p => (p, gT p)) with _ | ⟨q, a⟩
  · rw [hX] at bT
    simp only [Best] at bT
    have hnr : ∀ p ∈ l, real (gT p) = false := fun p hp => by
      cases h : real (gT p)
      · rfl
      · have := inT hp h
        rw [bT] at this
        cases this
    have heq : (l.map fun p => (p, gL p)) = l.map fun p => (p, gT p) := List.map_congr_left fun p hp => by
      congr 1
      by_cases hpp : p = .prover
      · subst hpp
        rw [hpr, swM_not_real K (hnr _ hP)]
      · have hn := hnr p hp
        rcases hrel p hp hpp with ⟨i, h1, h2⟩ | ⟨r, r', h1, h2, -⟩ | ⟨r, pl, w, h1, h2⟩
        · rw [h1, real_under] at hn
          rw [h1, h2, under_not_real hn, under_not_real hn]
        · rw [h1] at hn; cases hn
        · rw [h1] at hn; cases hn
    rw [heq]
    exact out_none K send runT runL hc hbit (hT0.trans hX) (hT0.trans hX)
  rw [hX] at bT
  have hpick := hT0.trans hX
  obtain ⟨hmem, hall⟩ := bT
  obtain ⟨hql, rfl⟩ := mem_pairs.mp (List.mem_filter.mp hmem).1
  have har : real (gT q) = true := by simpa using (List.mem_filter.mp hmem).2
  have hcl : Dead q (gT q) ∨ PK K q (gT q) (gL q) := by
    by_cases hqp : q = .prover
    · subst hqp
      have hnl : lpos K (gT .prover).position = false := by simpa [least, har] using hleast'
      rw [hpr]
      generalize gT .prover = m at har hnl
      rcases m with _ | ⟨r, pl, res⟩ | ⟨r, pl, w⟩ | _ | _ | _
      · exact .inr (.inr (.inr ⟨rfl, har, hnl, rfl⟩))
      · exact .inl (.inr ⟨r, pl, res, rfl, by simp⟩)
      · exact .inl (.inl ⟨r, pl, w, rfl⟩)
      all_goals simp [real] at har
    · rcases hrel q hql hqp with ⟨i, h1, h2⟩ | ⟨r, r', h1, h2, hok⟩ | ⟨r, pl, w, h1, -⟩
      · rw [h1, real_under] at har
        exact .inr (.inl ⟨i, har, h1, h2⟩)
      · by_cases hqv : q = .verifier
        · exact .inr (.inr (.inl ⟨hqv, r, r', h1, h2, hok⟩))
        · exact .inl (.inr ⟨[], K + 1, r', h1, hqv⟩)
      · exact .inl (.inl ⟨r, pl, w, h1⟩)
  rcases hcl with hd | hk
  · exact out_dead K send runT runL hbit _ hpick hd
  have hbL : Best ((l.map fun p => (p, gL p)).filter fun y => real y.2) (some (q, gL q)) := by
    refine ⟨List.mem_filter.mpr ⟨mem_pairs.mpr ⟨hql, rfl⟩, by simp [hreal q hql, har]⟩, fun y hy => ?_⟩
    obtain ⟨hy1, hy2⟩ := List.mem_filter.mp hy
    obtain ⟨p, b⟩ := y
    obtain ⟨hp, rfl⟩ := mem_pairs.mp hy1
    by_cases hpq : p = q
    · subst hpq
      exact .inl rfl
    right
    have hpr' : real (gT p) = true := by rw [← hreal p hp]; simpa using hy2
    rcases hall _ (inT hp hpr') with he | hb
    · exact absurd (congrArg Prod.fst he) hpq
    have hnl : lpos K (gT p).position = false := by
      cases h : lpos K (gT p).position
      · rfl
      · have := lpos_down K (hb.imp (fun h => h) fun h => h.1) (position_ne_nil _ har) h
        rw [hk.lpos] at this
        cases this
    have hkp : Kind K (gT p) (gL p) := by
      by_cases hpp : p = .prover
      · subst hpp
        exact .inr (.inr ⟨hpr', hnl, hpr⟩)
      · rcases hrel p hp hpp with ⟨i, h1, h2⟩ | ⟨r, r', h1, h2, -⟩ | ⟨r, pl, w, h1, h2⟩
        · rw [h1, real_under] at hpr'
          exact .inl ⟨i, hpr', h1, h2⟩
        · exact .inr (.inl ⟨r, r', h1, h2⟩)
        · exact .inr (.inr ⟨hpr', hnl, by rw [h1, h2]; rfl⟩)
    exact before_kind hK hk hkp hb
  have hL : pickOf f (l.map fun p => (p, gL p)) = some (q, gL q) := by
    rw [hL0]
    have b2 := firstMove_best dL
    rcases hY : firstMove (l.map fun p => (p, gL p)) with _ | r
    · rw [hY] at b2
      simp only [Best] at b2
      have := hbL.1
      rw [b2] at this
      cases this
    · rw [hY] at b2
      rw [best_unique b2 hbL]
  rcases hk with ⟨i, hi, h1, h2⟩ | ⟨rfl, r, r', h1, h2, hok⟩ | ⟨rfl, -, -, h2⟩
  · rw [h1] at hpick
    rw [h2] at hL
    exact out_inner K send runT runL hc hbit hi hpick hL
  · rw [h1] at hpick
    rw [h2] at hL
    exact out_last K send runT runL hc hbit hok hpick hL
  · rw [h2] at hL
    exact out_prover K send runT runL hc hbit har hpick hL

end StepMany

section Walks

variable {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement} {pp : S.Params}

theorem relay_read : (relay S most pp).read (adaptiveParties S) = true := by
  simp only [Message.read, Bool.and_eq_true, List.all_eq_true]
  refine ⟨fun p hp => ?_, by simp [Party.trustedBy]⟩
  by_cases hv : p = .verifier
  · subst hv; simp [Message.holds]
  · simp [Message.holds, List.mem_erase_of_ne hv, hp]

theorem said0_on (d : Capabilities) {L : Log} {e : Entry} (hm : L.message 0 = some e) (hs : e.sender = .prover)
    (hf : e.bytes.size ≤ most pp) :
    ∃ r, (said0 S most pp).step .verifier d id (adaptiveParties S) () L #[] =
      .on r (L.without 0) (#[].push (some ⟨e.bytes, e.time⟩)) :=
  ⟨if (said0 S most pp).read (adaptiveParties S) then some e.bytes else none,
    by simp [Message.step, hm, hs, hf, Message.fits]⟩

theorem relay_on (p : Party) (g : p.Reads (ByteArray × S.Input)) (d : Capabilities) {M : Log} {h' : Held}
    (hs : h'.size = 1) {e : Entry} (hm : M.message 1 = some e) (hv : e.sender = .verifier)
    (hf : e.bytes.size ≤ most pp) :
    (relay S most pp).step p d id (adaptiveParties S) g M h' =
      .on (some e.bytes) (M.without 1) (h'.push (some ⟨e.bytes, e.time⟩)) := by
  have hr := relay_read (S := S) (most := most) (pp := pp)
  simp only [Message.step, hs, hm, hv, bne_self_eq_false, Bool.false_eq_true, ite_false,
    Message.fits, hf, decide_true, Bool.not_true, Bool.and_false, hr, ite_true]
  split_ifs with h1 <;> simp_all

theorem relay_stray (p : Party) (g : p.Reads (ByteArray × S.Input)) (d : Capabilities) {M : Log} {h' : Held}
    (hs : h'.size = 1) {e : Entry} (hm : M.message 1 = some e) (hv : e.sender ≠ .verifier) :
    (relay S most pp).step p d id (adaptiveParties S) g M h' = .move (.abort [] 1 (senderRefusal 1)) := by
  have hv' : (e.sender != Party.verifier) = true := by simpa using hv
  simp only [Message.step, hs, hm, hv', ite_true]

theorem relay_send (d : Capabilities) {M : Log} {h' : Held} (hs : h'.size = 1) (hm : M.message 1 = none)
    (hf : (h'.bytes 0).size ≤ most pp) :
    (relay S most pp).step .verifier d id (adaptiveParties S) () M h' =
      .move (.send [] 1 ((adaptiveParties S).erase .verifier) (h'.bytes 0) id none false) := by
  simp only [Message.step, hs, hm, Message.fits]
  simp only [dite_true, Option.any_none, Bool.false_eq_true, ite_false, beq_self_eq_true, ite_true]
  simp only [Option.bind_none, Option.any_none, Bool.false_eq_true, ite_false]
  show Step.move (if ((none : Option String).isNone && !decide ((h'.bytes 0).size ≤ most pp)) = true then _ else _) = _
  simp [hf]

theorem relay_wait {n : String} (g : (Party.attester n).Reads (ByteArray × S.Input)) (d : Capabilities) {M : Log}
    {h' : Held} (hs : h'.size = 1) (hm : M.message 1 = none) :
    (relay S most pp).step (.attester n) d id (adaptiveParties S) g M h' = .move (.wait none [.verifier]) := by
  simp [Message.step, hs, hm]

theorem verifier_pre_many (hlen : ¬ (adaptiveParties S).length ≤ 2) {L : Log} (hL : ∀ e ∈ L, e.sender = .prover)
    (d : Capabilities) :
    build (S.adaptive id most read) pp .verifier () () L d = .wait none [.prover] ∨
      (∃ r pl why, build (S.adaptive id most read) pp .verifier () () L d = .abort r pl why) ∨
      ∃ e, L.message 0 = some e ∧ e.bytes.size ≤ most pp ∧ (L.without 0).message 1 = none ∧
        build (S.adaptive id most read) pp .verifier () () L d =
          .send [] 1 ((adaptiveParties S).erase .verifier) e.bytes id none false := by
  rcases said0_cases most pp (id := id) d L with hs | ⟨r, pl, why, hs⟩ | ⟨e, -, -, hm, hf, -, -⟩
  · exact .inl (adaptive_move hs)
  · exact .inr (.inl ⟨r, pl, why, adaptive_move hs⟩)
  · have he := hL e (Log.message_mem hm).1
    obtain ⟨r, hs⟩ := said0_on (id := id) d hm he hf
    have h3 := adaptive_three (read := read) hlen hs
    cases hm1 : (L.without 0).message 1 with
    | none =>
      rw [relay_send d (by simp) hm1 (by simpa [Held.bytes] using hf)] at h3
      exact .inr (.inr ⟨e, hm, hf, rfl, by simpa [Held.bytes] using h3⟩)
    | some e' =>
      have he' := hL e' (Log.mem_without (Log.message_mem hm1).1)
      rw [relay_stray .verifier () d (by simp) hm1 (by rw [he']; simp)] at h3
      exact .inr (.inl ⟨_, _, _, h3⟩)

theorem relay_holds {n : String} (hn : .attester n ∈ adaptiveParties S) :
    (relay S most pp).holds (.attester n) = true := by
  simp [Message.holds, List.mem_erase_of_ne (show Party.attester n ≠ .verifier by simp), hn]

theorem attester_wait (hlen : ¬ (adaptiveParties S).length ≤ 2) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (g : (Party.attester n).Reads (ByteArray × S.Input)) {H : Log} (d : Capabilities) (hm : H.message 1 = none) :
    build (S.adaptive id most read) pp (.attester n) () g H d = .wait none [.verifier] := by
  simp only [build, Spec.adaptive]
  rw [walk_round_of]
  have hna : (Party.attester n == Party.prover || [Party.verifier].contains (Party.attester n)) = false := by simp
  simp only [Message.holds, hna, Bool.not_false, ite_true]
  simp only [hlen, ite_false]
  rw [walk_round_of]
  simp only [relay_holds hn, Bool.not_true, Bool.false_eq_true, ite_false]
  rw [relay_wait g d (by simp) hm]

theorem attester_stray (hlen : ¬ (adaptiveParties S).length ≤ 2) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (g : (Party.attester n).Reads (ByteArray × S.Input)) {H : Log} (d : Capabilities) {e : Entry} (hm : H.message 1 = some e)
    (hv : e.sender ≠ .verifier) :
    build (S.adaptive id most read) pp (.attester n) () g H d = .abort [] 1 (senderRefusal 1) := by
  simp only [build, Spec.adaptive]
  rw [walk_round_of]
  have hna : (Party.attester n == Party.prover || [Party.verifier].contains (Party.attester n)) = false := by simp
  simp only [Message.holds, hna, Bool.not_false, ite_true]
  simp only [hlen, ite_false]
  rw [walk_round_of]
  simp only [relay_holds hn, Bool.not_true, Bool.false_eq_true, ite_false]
  rw [relay_stray (.attester n) g d (by simp) hm hv]

/-- A last move of a party but the verifier: its abort at the first message it holds from another, or done. -/
def attLast (p : Party) (L : Log) : Move :=
  match L.find? (·.sender != p) with
  | some stray => .abort stray.run stray.place (orderRefusal stray.place)
  | none => .done none

theorem lastMove_att {p : Party} (hp : p ≠ .verifier) (d : Capabilities) (id : String) (c : View Unit → Flock.V Unit)
    (L : Log) (h : Held) : lastMove p d id c L h = attLast p L := by
  have hpv : (p != .verifier) = true := by simpa using hp
  unfold lastMove attLast
  simp only [hpv, ite_true]
  rfl

/-- The inner walk of a party but the verifier and the prover in a run of `S` on `x`. -/
abbrev attInner (S : Spec) (pp : S.Params) (x : S.Statement) (n : String) (g : ByteArray) (d : Capabilities) (M : Log) :
    Move :=
  if S.parties.contains (.attester n) then (S.order pp x).walk (.attester n) d S.id S.parties g M #[] none
  else .done none

theorem attester_inner (hlen : ¬ (adaptiveParties S).length ≤ 2) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (g : (Party.attester n).Reads (ByteArray × S.Input)) {H : Log} (d : Capabilities) {e : Entry} (hm : H.message 1 = some e)
    (hv : e.sender = .verifier) (hf : e.bytes.size ≤ most pp) {x : S.Statement} (hr : read e.bytes = .ok x) :
    build (S.adaptive id most read) pp (.attester n) () g H d =
      match attInner S pp x n g d ((H.without 1).inside 2) with
      | .done _ => attLast (.attester n) ((H.without 1).outside 2)
      | .wait wake senders => .wait wake senders
      | move => move.under 2 := by
  simp only [build, Spec.adaptive]
  rw [walk_round_of]
  have hna : (Party.attester n == Party.prover || [Party.verifier].contains (Party.attester n)) = false := by simp
  simp only [Message.holds, hna, Bool.not_false, ite_true]
  simp only [hlen, ite_false]
  rw [walk_round_of]
  simp only [relay_holds hn, Bool.not_true, Bool.false_eq_true, ite_false]
  rw [relay_on (.attester n) g d (by simp) hm hv hf]
  simp only [hr, Spec.run]
  rw [walk_run_of]
  unfold attInner
  simp only [Party.Reads.map, Array.size_push, Array.size_empty, Nat.zero_add, Nat.reduceAdd]
  generalize (if S.parties.contains (Party.attester n) = true then Order.walk (Party.attester n) d (S.order pp x) S.id
    S.parties g ((H.without 1).inside 2) #[] none else Move.done none) = m
  cases m <;> simp only [walk_last_of, Waits.and, lastMove_att (show Party.attester n ≠ .verifier by simp)]

theorem all_attester_walk (S : Spec) (pp : S.Params) (x : S.Statement) {n : String}
    (g : (Party.attester n).Reads (Spec.all [S]).Input) (M : Log) (d : Capabilities) :
    build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) (.attester n) ((x, ()) : (Spec.all [S]).Statement) g M d =
      match attInner S pp x n g d (M.inside 0) with
      | .done _ => attLast (.attester n) (M.outside 0)
      | .wait wake senders => .wait wake senders
      | move => move.under 0 := by
  simp only [build, Spec.all, Specs.runs, Spec.run]
  refine (walk_run_of _ _ _ _ _ _ _ _ _ _ _ _ _).trans ?_
  unfold attInner
  simp only [Party.Reads.map, Array.size_empty]
  generalize (if S.parties.contains (Party.attester n) = true then Order.walk (Party.attester n) d (S.order pp x) S.id
    S.parties g (M.inside 0) #[] none else Move.done none) = m
  cases m <;> first
    | exact walk_last_of _ _ _ _ _ _ _ _ _
    | rfl

theorem attLast_nr {p : Party} (hp : p ≠ .verifier) {L L' : Log} (h : L.map nr = L'.map nr) :
    attLast p L = attLast p L' := by
  rw [← lastMove_att hp {} "" (fun _ => pure ()) L #[], ← lastMove_att hp {} "" (fun _ => pure ()) L' #[]]
  exact lastMove_nr hp _ _ _ h _

theorem attLast_sw (K : Nat) (p : Party) (L : Log) :
    HRel K (attLast p L) (attLast p (L.map (swE K))) := by
  unfold attLast
  rw [find_sw K L _ (fun _ => rfl)]
  cases L.find? (·.sender != p) with
  | none => exact .inl ⟨.done none, rfl, rfl⟩
  | some stray => exact .inr (.inr ⟨_, _, _, rfl, rfl⟩)

/-- **An attester's move in the run of `S` inside the adaptive run beside the list's**, where the list's attester holds
what the adaptive one has left after the relay, its paths swapped, but for receivers. -/
theorem attester_rel (hlen : ¬ (adaptiveParties S).length ≤ 2) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (g : ByteArray) {H M : Log} (d : Capabilities) {e : Entry} (hm : H.message 1 = some e)
    (hv : e.sender = .verifier) (hf : e.bytes.size ≤ most pp) {x : S.Statement} (hr : read e.bytes = .ok x)
    (hM : M.map nr = ((H.without 1).map (swE 2)).map nr) :
    HRel 2 (build (S.adaptive id most read) pp (.attester n) () g H d)
      (build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) (.attester n) ((x, ()) : (Spec.all [S]).Statement)
        g M d) := by
  rw [attester_inner hlen hn g d hm hv hf hr]
  erw [all_attester_walk S pp x (n := n) g M d]
  have hi : attInner S pp x n g d (M.inside 0) = attInner S pp x n g d ((H.without 1).inside 2) := by
    unfold attInner
    split
    · refine walk_nr _ (by simp) d _ _ _ _ _ _ _ _ ?_
      rw [inside_nr, inside_nr, hM, ← inside_nr, inside_sw]
      exact inside_nr _ _
    · rfl
  have ho : (M.outside 0).map nr = (((H.without 1).outside 2).map (swE 2)).map nr := by
    rw [outside_nr, hM, ← outside_nr, outside_sw]
  rw [hi]
  generalize attInner S pp x n g d ((H.without 1).inside 2) = m
  cases m with
  | done b =>
    rw [attLast_nr (by simp) ho]
    exact attLast_sw 2 _ _
  | wait w s => exact .inl ⟨.wait w s, rfl, rfl⟩
  | flip => exact .inl ⟨_, rfl, rfl⟩
  | send => exact .inl ⟨_, rfl, rfl⟩
  | output => exact .inl ⟨_, rfl, rfl⟩
  | abort => exact .inl ⟨_, rfl, rfl⟩

end Walks

section RelMany

variable (S : Spec) (most : S.Params → Nat) (pp : S.Params) (st₀ : State) (preL L : Log) (e₀ e₁ : Entry)

/-- **The adaptive run where the verifier has relayed its statement**, beside the list's replay `preL` of it: the
log is the prover's messages `L` and the relay `e₁` of the first message `e₀` the verifier holds; no party holds a
message of the prover's at place 1; and the replay holds what the adaptive run does, its paths swapped, but for `e₀` and
the relay where the verifier is, and for receivers where an attester is. -/
structure StartM : Prop where
  log : st₀.run.log = L.push e₁
  senders : ∀ e ∈ L, e.sender = .prover
  e₁run : e₁.run = []
  e₁place : e₁.place = 1
  e₁sender : e₁.sender = .verifier
  e₁rc : e₁.receivers = (adaptiveParties S).erase .verifier
  e₁bytes : e₁.bytes = e₀.bytes
  msg : (L.of .verifier).message 0 = some e₀
  fit : e₀.bytes.size ≤ most pp
  none1 : ((L.of .verifier).without 0).message 1 = none
  clean : ∀ n, .attester n ∈ adaptiveParties S → (L.of (.attester n)).message 1 = none
  psenders : ∀ e ∈ preL, e.sender = .prover
  kept : ∀ k ∈ st₀.run.kept, k.1 = .prover
  size : preL.size = count₀ st₀
  ofv : preL.of .verifier = ((L.of .verifier).without 0).map (swE 2)
  ofa : ∀ n, (preL.of (.attester n)).map nr = ((L.of (.attester n)).map (swE 2)).map nr
  inside : preL.inside 0 = st₀.run.log.inside 2

variable {S most pp st₀ preL L e₀ e₁}

theorem StartM.at1 (hst : StartM S most pp st₀ preL L e₀ e₁) : Log.At 1 e₁ = true := by
  simp [Log.At, hst.e₁run, hst.e₁place]

theorem StartM.ofV (hst : StartM S most pp st₀ preL L e₀ e₁) (sfx : Log) :
    Log.of (st₀.run.log ++ sfx) .verifier = (L.of .verifier).push e₁ ++ sfx.of .verifier := by
  rw [of_append, hst.log, of_push_to (by simp [hst.e₁sender])]

theorem StartM.ofA (hst : StartM S most pp st₀ preL L e₀ e₁) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (sfx : Log) : Log.of (st₀.run.log ++ sfx) (.attester n) = (L.of (.attester n)).push e₁ ++ sfx.of (.attester n) := by
  rw [of_append, hst.log, of_push_to (by simp [hst.e₁rc, List.mem_erase_of_ne (show Party.attester n ≠ .verifier by simp), hn])]

theorem StartM.v0 (hst : StartM S most pp st₀ preL L e₀ e₁) (sfx : Log) :
    (Log.of (st₀.run.log ++ sfx) .verifier).message 0 = some e₀ := by
  rw [hst.ofV, message_append_of _ (by rw [Log.message_push_of _ (by rw [hst.msg]; rfl), hst.msg]; rfl),
    Log.message_push_of _ (by rw [hst.msg]; rfl), hst.msg]

theorem StartM.v1 (hst : StartM S most pp st₀ preL L e₀ e₁) (sfx : Log) :
    ((Log.of (st₀.run.log ++ sfx) .verifier).without 0).message 1 = some e₁ := by
  have h0 : ((L.of .verifier).message 0).isSome := by rw [hst.msg]; rfl
  have h0' : (Log.message ((L.of .verifier).push e₁) 0).isSome := by rw [Log.message_push_of _ h0]; exact h0
  rw [hst.ofV, without_append_of h0', Log.without_push_of _ h0,
    message_append_of _ (by rw [Log.message_push_none _ hst.none1 hst.at1]; rfl), Log.message_push_none _ hst.none1 hst.at1]

theorem StartM.vw (hst : StartM S most pp st₀ preL L e₀ e₁) (sfx : Log) :
    ((Log.of (st₀.run.log ++ sfx) .verifier).without 0).without 1 = (L.of .verifier).without 0 ++ sfx.of .verifier := by
  have h0 : ((L.of .verifier).message 0).isSome := by rw [hst.msg]; rfl
  have h0' : (Log.message ((L.of .verifier).push e₁) 0).isSome := by rw [Log.message_push_of _ h0]; exact h0
  rw [hst.ofV, without_append_of h0', Log.without_push_of _ h0,
    without_append_of (by rw [Log.message_push_none _ hst.none1 hst.at1]; rfl), Log.without_push_none _ hst.none1 hst.at1]

theorem StartM.a1 (hst : StartM S most pp st₀ preL L e₀ e₁) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (sfx : Log) : (Log.of (st₀.run.log ++ sfx) (.attester n)).message 1 = some e₁ := by
  rw [hst.ofA hn, message_append_of _ (by rw [Log.message_push_none _ (hst.clean n hn) hst.at1]; rfl),
    Log.message_push_none _ (hst.clean n hn) hst.at1]

theorem StartM.aw (hst : StartM S most pp st₀ preL L e₀ e₁) {n : String} (hn : .attester n ∈ adaptiveParties S)
    (sfx : Log) : (Log.of (st₀.run.log ++ sfx) (.attester n)).without 1 = L.of (.attester n) ++ sfx.of (.attester n) := by
  rw [hst.ofA hn, without_append_of (by rw [Log.message_push_none _ (hst.clean n hn) hst.at1]; rfl),
    Log.without_push_none _ (hst.clean n hn) hst.at1]

variable {device : Party → Nat → Capabilities}

theorem RelM.msgV {σT σL : State} (hst : StartM S most pp st₀ preL L e₀ e₁) (h : Rel 2 device st₀ preL σT σL) :
    (holdsAt device σT .verifier).message 0 = some (stamp device σT.arrival .verifier e₀) ∧
      ((holdsAt device σT .verifier).without 0).message 1 = some (stamp device σT.arrival .verifier e₁) := by
  obtain ⟨sfx, h1, -, -⟩ := h.log
  rw [holdsAt_eq, h1, message_map _ _ (stamp_run _ _), hst.v0, without_map _ (stamp_run _ _),
    message_map _ _ (stamp_run _ _), hst.v1]
  exact ⟨rfl, rfl⟩

theorem RelM.holdsV {σT σL : State} (hst : StartM S most pp st₀ preL L e₀ e₁) (h : Rel 2 device st₀ preL σT σL) :
    holdsAt device σL .verifier = (((holdsAt device σT .verifier).without 0).without 1).map (swE 2) := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [holdsAt_eq, holdsAt_eq, h1, h2, without_map _ (stamp_run _ _), without_map _ (stamp_run _ _), hst.vw,
    of_append, hst.ofv, of_sw, h.arr, Array.map_append, Array.map_append, Array.map_append, Array.map_map,
    Array.map_map, Array.map_map, Array.map_map]
  rfl

theorem RelM.msgA {σT σL : State} (hst : StartM S most pp st₀ preL L e₀ e₁) (h : Rel 2 device st₀ preL σT σL)
    {n : String} (hn : .attester n ∈ adaptiveParties S) :
    (holdsAt device σT (.attester n)).message 1 = some (stamp device σT.arrival (.attester n) e₁) := by
  obtain ⟨sfx, h1, -, -⟩ := h.log
  rw [holdsAt_eq, h1, message_map _ _ (stamp_run _ _), hst.a1 hn]
  rfl

theorem RelM.holdsA {σT σL : State} (hst : StartM S most pp st₀ preL L e₀ e₁) (h : Rel 2 device st₀ preL σT σL)
    {n : String} (hn : .attester n ∈ adaptiveParties S) :
    (holdsAt device σL (.attester n)).map nr = (((holdsAt device σT (.attester n)).without 1).map (swE 2)).map nr := by
  obtain ⟨sfx, h1, h2, -⟩ := h.log
  rw [holdsAt_eq, holdsAt_eq, h1, h2, without_map _ (stamp_run _ _), hst.aw hn, of_append, of_sw, h.arr]
  have hofa := hst.ofa n
  rw [Array.map_map] at hofa
  simp only [Array.map_append, Array.map_map]
  congr 1
  rw [show nr ∘ stamp device σL.arrival (.attester n) = stamp device σL.arrival (.attester n) ∘ nr from rfl,
    ← Array.map_map, hofa, Array.map_map]
  rfl

theorem RelM.vrel {id : String} {read : ByteArray → Flock.V S.Statement} {x₀ : S.Statement} {σT σL : State}
    (hlen : ¬ (adaptiveParties S).length ≤ 2) (hst : StartM S most pp st₀ preL L e₀ e₁)
    (h : Rel 2 device st₀ preL σT σL) (hr : read e₀.bytes = .ok x₀) (r : Nat → Option ByteArray) :
    VRel 2 (build (S.adaptive id most read) pp .verifier () () (holdsAt device σT .verifier)
        (deviceAt device σT .verifier r))
      (build (Spec.all [S]) ((pp, ()) : (Spec.all [S]).Params) .verifier ((x₀, ()) : (Spec.all [S]).Statement) ()
        (holdsAt device σL .verifier) (deviceAt device σL .verifier r)) := by
  obtain ⟨hm0, hm1⟩ := RelM.msgV hst h
  have he₀ := hst.senders e₀ (Array.mem_filter.mp (Log.message_mem hst.msg).1).1
  obtain ⟨r', hs⟩ := said0_on (id := id) (deviceAt device σT .verifier r) hm0 he₀ hst.fit
  have hs1 := relay_on (S := S) (id := id) (most := most) (pp := pp) .verifier () (deviceAt device σT .verifier r)
    (h' := #[].push (some ⟨(stamp device σT.arrival .verifier e₀).bytes, (stamp device σT.arrival .verifier e₀).time⟩))
    (by simp) hm1 hst.e₁sender (by show e₁.bytes.size ≤ most pp; rw [hst.e₁bytes]; exact hst.fit)
  rw [adaptive_three_ok hlen hs hs1 (by show read e₁.bytes = _; rw [hst.e₁bytes]; exact hr), RelM.holdsV hst h,
    ← h.deviceV hst.size hst.kept (by simp) r]
  refine verifier_rel 2 S id pp x₀ _ _ _ (by simp) fun e he hrun => ?_
  obtain ⟨sfx, h1, -, hsfx⟩ := h.log
  rw [holdsAt_eq, h1, without_map _ (stamp_run _ _), without_map _ (stamp_run _ _), hst.vw] at he
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp he
  rcases Array.mem_append.mp he' with hm | hm
  · simp [stamp, hst.senders e' (Array.mem_filter.mp (Log.mem_without hm)).1]
  · simp [stamp, hsfx e' (Array.mem_filter.mp hm).1 hrun]

theorem HRel.flipSize {K : Nat} {a b : Move} (h : HRel K a b) : flipSize a = flipSize b := by
  rcases h with ⟨i, rfl, rfl⟩ | ⟨r, r', rfl, rfl, -⟩ | ⟨r, pl, w, rfl, rfl⟩
  · rw [flipSize_under, flipSize_under]
  · rfl
  · rfl

theorem VRel.hrel {K : Nat} {a b : Move} (h : VRel K a b) : HRel K a b := h.imp (fun h => h) .inl

end RelMany

section CoupledMany

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop)

variable {device : Party → Nat → Capabilities} {st₀ : State} {preL L : Log} {e₀ e₁ : Entry} {x₀ : S.Statement}

theorem RelM.hrel {σT σL : State} (hlen : ¬ (adaptiveParties S).length ≤ 2) (hst : StartM S most pp st₀ preL L e₀ e₁)
    (h : Rel 2 device st₀ preL σT σL) (hr : read e₀.bytes = .ok x₀) (P : Prover)
    (r : Party → Nat → Option ByteArray) :
    ∀ p ∈ adaptiveParties S, p ≠ .prover →
      HRel 2 (moveAt (algT id most read pp) device σT (P.turn device σT) (r p) p)
        (moveAt (algL pp x₀) device σL (mainTurn 2 (P.turn device σT)) (r p) p) := by
  intro p hp hpp
  cases p with
  | prover => exact absurd rfl hpp
  | verifier => exact (RelM.vrel hlen hst h hr (r .verifier)).hrel
  | attester n =>
    simp only [moveAt]
    rw [h.deviceV hst.size hst.kept (by simp) (r (.attester n))]
    exact attester_rel hlen hp _ _ (RelM.msgA hst h hp) hst.e₁sender
      (by show e₁.bytes.size ≤ most pp; rw [hst.e₁bytes]; exact hst.fit)
      (by show read e₁.bytes = _; rw [hst.e₁bytes]; exact hr) (RelM.holdsA hst h hp)

/-- **The adaptive run after the relay is accepted badly no more often than the list's**, from related states, against
the list prover that plays the adaptive prover `P`, among any parties. -/
theorem adaptive_le_allM (P : Prover) (t₀ : Nat) (hlen : ¬ (adaptiveParties S).length ≤ 2)
    (hst : StartM S most pp st₀ preL L e₀ e₁) (hr : read e₀.bytes = .ok x₀) :
    ∀ fuel σT σL, Rel 2 device st₀ preL σT σL →
      Game.prob (AdaptiveBad read G 2) (gameOf (adaptiveParties S) (algT id most read pp) device fuel σT)
          (playOf (adaptiveParties S) (algT id most read pp) device P fuel σT) ≤
        Game.prob (fun R => R.bit = true ∧ ¬ G x₀ (resultOf (R.log.inside 0)))
          (gameOf (adaptiveParties S) (algL pp x₀) device fuel σL)
          (playOf (adaptiveParties S) (algL pp x₀) device (allProver 2 device P st₀ t₀) fuel σL) := by
  have hP : Party.prover ∈ adaptiveParties S := by simp [adaptiveParties, List.mem_eraseDups]
  have e2 : ∀ σT σL r, Rel 2 device st₀ preL σT σL →
      stepOf (adaptiveParties S) (algL pp x₀) device (allProver 2 device P st₀ t₀) σL r =
        step (sendAt device σT (P.turn device σT)) ((P.turn device σT).first || least 2 (P.turn device σT).move)
          ((adaptiveParties S).map fun p => (p, moveAt (algL pp x₀) device σL (mainTurn 2 (P.turn device σT)) (r p) p))
          σL.run := by
    intro σT σL r h
    unfold stepOf
    rw [h.turn P t₀, sendAt_main (h.count hst.size)]
    rfl
  have key := fun σT σL (h : Rel 2 device st₀ preL σT σL) (r : Party → Nat → Option ByteArray) =>
    step_many (sendAt device σT (P.turn device σT)) σT.run σL.run (h.count hst.size) h.bitT (by norm_num)
      (adaptiveParties S) hP (fun p => moveAt (algT id most read pp) device σT (P.turn device σT) (r p) p)
      (fun p => moveAt (algL pp x₀) device σL (mainTurn 2 (P.turn device σT)) (r p) p) (P.turn device σT).first rfl
      (RelM.hrel id most read pp hlen hst h hr P r)
  have hmsg : (st₀.run.log.of .verifier).message 0 = some e₀ := by simpa using hst.v0 #[]
  refine prob_couple (adaptiveParties S) (algT id most read pp) (algL pp x₀) device P (allProver 2 device P st₀ t₀) _ _
    (Rel 2 device st₀ preL) (fun σT σL h hb => by simp [AdaptiveBad, h.bitT] at hb) ?_ ?_ ?_ ?_
  · intro σT σL h p hp
    by_cases hpp : p = .prover
    · subst hpp
      show flipSize (P.turn device σT).move = flipSize ((allProver 2 device P st₀ t₀).turn device σL).move
      rw [h.turn P t₀]
      exact (flipSize_swM _).symm
    · rw [h.turn P t₀]
      exact (RelM.hrel id most read pp hlen hst h hr P (fun _ _ => none) p hp hpp).flipSize
  · intro σT σL h
    rw [h.turn P t₀]
    rfl
  · intro σT σL h r RT hstep hbad
    obtain ⟨RL, hRL, hbit, eT, eL, hT, hL, heT, heL⟩ := (key σT σL h r).2 RT hstep hbad.1
    exact ⟨RL, (e2 σT σL r h).trans hRL, bad_of_bad read G hmsg hst.inside h hr hT hL heT heL hbit hbad⟩
  · intro σT σL h r RT hstep
    obtain ⟨RL, hRL, hn⟩ := (key σT σL h r).1 RT hstep
    refine ⟨RL, (e2 σT σL r h).trans hRL, fun c => ?_⟩
    rw [h.turn P t₀]
    exact h.next hst.psenders hst.size hn _ c

end CoupledMany

section Blocked

theorem pick_blocked {l : List Party} {g : Party → Move} {f : Bool} {m : Move}
    (h : pickOf f (l.map fun p => (p, g p)) = some (.verifier, m)) {a : Party} (ha : a ∈ l) (hr : real (g a) = true)
    (hav : a ≠ .verifier) : Before (.verifier, m) (a, g a) := by
  have hd := distinct_map l g
  have fromFirst : firstMove (l.map fun p => (p, g p)) = some (.verifier, m) → Before (.verifier, m) (a, g a) := by
    intro hf
    have hb := firstMove_best hd
    rw [hf] at hb
    rcases hb.2 (a, g a) (List.mem_filter.mpr ⟨mem_pairs.mpr ⟨ha, rfl⟩, hr⟩) with he | hb
    · exact absurd (congrArg Prod.fst he) hav
    · exact hb
  unfold pickOf at h
  cases f with
  | false => exact fromFirst (by simpa using h)
  | true =>
    simp only [ite_true] at h
    rcases hX : firstMove ((l.map fun p => (p, g p)).filter fun (p, _) => p == .prover) with _ | x
    · rw [hX] at h
      exact fromFirst (by simpa using h)
    · rw [hX] at h
      simp only [Option.some_or, Option.some.injEq] at h
      subst h
      have hb := firstMove_best (distinct_filter hd fun (p, _) => p == .prover)
      rw [hX] at hb
      have := (List.mem_filter.mp (List.mem_filter.mp hb.1).1).2
      simp at this

theorem lastMove_out_place {d : Capabilities} {id : String} {check : View Unit → Flock.V Unit} {M : Log} {h : Held}
    {path : Path} {p : Nat} {r : Flock.V Unit} (hm : lastMove .verifier d id check M h = .output path p r) :
    path = [] ∧ p = h.size := by
  unfold lastMove at hm
  simp only [bne_self_eq_false, Bool.false_eq_true, ite_false] at hm
  split at hm
  · cases hm
  · cases hm
    exact ⟨rfl, rfl⟩

theorem lastMove_throw {d : Capabilities} {id : String} {why : String} {M : Log} {h : Held} {p : Nat}
    (hm : lastMove .verifier d id (fun _ => throw why) M h = .output [] p (.ok ())) : False := by
  unfold lastMove at hm
  simp only [bne_self_eq_false, Bool.false_eq_true, ite_false] at hm
  split at hm
  · cases hm
  · simp only [Move.output.injEq, true_and] at hm
    split at hm <;> simp [throw, throwThe, MonadExceptOf.throw] at hm

variable {S : Spec} {id : String} {most : S.Params → Nat} {read : ByteArray → Flock.V S.Statement} {pp : S.Params}

/-- **The adaptive verifier past the relay accepts only at its last round**, at place 3, and only where its first
message reads to a statement. -/
theorem verifier_relayed (hlen : ¬ (adaptiveParties S).length ≤ 2) {H : Log} {e₀ e₁ : Entry} (d : Capabilities)
    (hm0 : H.message 0 = some e₀) (hm1 : (H.without 0).message 1 = some e₁) (hs0 : e₀.sender = .prover)
    (hf : e₀.bytes.size ≤ most pp) (hs1 : e₁.sender = .verifier) (hb : e₁.bytes = e₀.bytes) {p : Nat}
    (hout : build (S.adaptive id most read) pp .verifier () () H d = .output [] p (.ok ())) :
    p = 3 ∧ ∃ x, read e₀.bytes = .ok x := by
  obtain ⟨r, hs⟩ := said0_on (id := id) d hm0 hs0 hf
  have hr1 := relay_on (S := S) (id := id) (most := most) (pp := pp) .verifier () d
    (h' := #[].push (some ⟨e₀.bytes, e₀.time⟩)) (by simp) hm1 hs1 (by rw [hb]; exact hf)
  have h3 := adaptive_three (read := read) hlen hs
  rw [hr1] at h3
  rcases h3 with ⟨b, x, hbx, hx, hbuild⟩ | ⟨why, hbuild⟩
  · cases hbx
    rw [hb] at hx
    refine ⟨?_, x, hx⟩
    rw [hbuild, adaptive_one_walk 2 S id pp x _ _ d (by simp)] at hout
    revert hout
    generalize innerOf d S.id S.parties (S.order pp x) (((H.without 0).without 1).inside 2) = m
    cases m with
    | done bit =>
      intro hout
      have := (lastMove_out_place hout).2
      simpa using this
    | wait => intro hout; cases hout
    | flip => intro hout; cases hout
    | send => intro hout; cases hout
    | output r pl res => intro hout; simp [Move.under] at hout
    | abort => intro hout; cases hout
  · rw [hbuild] at hout
    exact (lastMove_throw hout).elim

end Blocked

section PreMany

/-- An honest party's move before the relay: a wait, an abort, or the verifier's relay. -/
def PreMove (rc : List Party) (id : String) (p : Party) (m : Move) : Prop :=
  (∃ w s, m = .wait w s) ∨ (∃ r pl why, m = .abort r pl why) ∨ (p = .verifier ∧ ∃ b, m = .send [] 1 rc b id none false)

theorem step_pre_many {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {f : Bool}
    {l : List Party} {g : Party → Move} {rc : List Party} {id : String} {run R : Run}
    (hg : ∀ p ∈ l, p ≠ .prover → PreMove rc id p (g p)) (hsend : ∀ b, send .verifier id none b = .ok b)
    (h : step send f (l.map fun p => (p, g p)) run = .inr R) :
    PushOrWait run R ∨ ∃ b, .verifier ∈ l ∧ g .verifier = .send [] 1 rc b id none false ∧
      R.log = run.log.push ⟨[], 1, .verifier, rc, b, run.log.size + run.waits⟩ ∧ R.waits = run.waits ∧
      R.kept = run.kept ∧ R.bit = run.bit := by
  unfold step at h
  rcases hp : pickOf f (l.map fun p => (p, g p)) with _ | ⟨q, m⟩
  · rw [hp] at h
    exact .inl (step_wait_cases (send := send) h)
  rw [hp] at h
  obtain ⟨hql, rfl⟩ := mem_pairs.mp (pickOf_mem hp)
  have hreal := pickOf_real hp
  by_cases hqp : q = .prover
  · subst hqp
    left
    generalize g .prover = pm at h hreal
    cases pm with
    | send path place receivers bytes spec program kept =>
      simp only at h
      cases hs : send .prover spec program bytes with
      | ok sent =>
        rw [hs] at h
        cases h
        refine .inl ⟨_, if kept then [(.prover, spec, sent)] else [], rfl, rfl, rfl, rfl, kept_cons _ _ _, ?_, rfl⟩
        cases kept <;> simp
      | error => rw [hs] at h; cases h
    | output => cases h
    | abort => cases h
    | flip => simp [real] at hreal
    | wait => simp [real] at hreal
    | done => simp [real] at hreal
  rcases hg q hql hqp with ⟨w, s, hw⟩ | ⟨r, pl, why, ha⟩ | ⟨rfl, b, hb⟩
  · rw [hw] at hreal; simp [real] at hreal
  · rw [ha] at h
    cases q <;> cases h
  · rw [hb] at h
    simp only [hsend] at h
    cases h
    exact .inr ⟨b, hql, hb, rfl, rfl, by simp, rfl⟩

theorem step_pre_inl_many {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {f : Bool}
    {l : List Party} {g : Party → Move} {rc : List Party} {id : String} {run R : Run}
    (hg : ∀ p ∈ l, p ≠ .prover → PreMove rc id p (g p)) (h : step send f (l.map fun p => (p, g p)) run = .inl R) :
    R.bit = run.bit := by
  rcases step_inl_log h with hb | ⟨place, result, hp, -, -⟩
  · exact hb
  obtain ⟨hql, hm⟩ := mem_pairs.mp (pickOf_mem hp)
  rcases hg .verifier hql (by simp) with ⟨w, s, hw⟩ | ⟨r, pl, why, ha⟩ | ⟨-, b, hb⟩
  · rw [hw] at hm; cases hm
  · rw [ha] at hm; cases hm
  · rw [hb] at hm; cases hm

/-- What the list's replay of the adaptive run's log holds of each attester's, but for receivers. -/
def OfA (st : State) : Prop :=
  ∀ n t, ((replay 2 st.run.log (st.run.log.size + st.run.waits) t).of (.attester n)).map nr =
    ((st.run.log.of (.attester n)).map (swE 2)).map nr

theorem ofa_empty : OfA ({} : State) := by
  intro n t
  simp [replay, Log.of]

theorem rcM_att {e : Entry} (hs : e.sender = .prover) (t : Nat) (n : String) :
    (rcM t e).contains (.attester n) = e.receivers.contains (.attester n) := by
  unfold rcM
  split_ifs with h1 h2
  · exact absurd hs h1
  · simp [List.mem_filter]
  · rfl

theorem OfA.next (device : Party → Nat → Capabilities) {st : State} {R : Run} (hpre : Pre 2 st) (h : OfA st)
    (hp : PushOrWait st.run R) (turn : Turn) (c : ByteArray) : OfA (nextOf device st turn R c) := by
  intro n t
  have hR : (nextOf device st turn R c).run = R := rfl
  rw [hR]
  rcases hp with ⟨e, -, hL, hs, ht, hw, -⟩ | ⟨hL, hw, -⟩
  · have hc : R.log.size + R.waits = st.run.log.size + st.run.waits + 1 := by rw [hL, hw]; simp; omega
    rw [hc, hL, replay_push 2 hpre.times e ht, of_push, of_push]
    have hsa : (Party.prover == Party.attester n) = false := rfl
    simp only [hs, hsa, Bool.false_or, rcM_att hs]
    split
    · simp only [Array.map_push]
      rw [h n t]
      congr 1
      simp [nr, hs, ht]
    · exact h n t
  · have hc : R.log.size + R.waits = st.run.log.size + st.run.waits + 1 := by rw [hL, hw]; omega
    rw [hc, hL, replay_wait 2 hpre.times, of_push_not (by rfl)]
    exact h n t

end PreMany

section Relayed

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop) (δ : ℝ≥0∞) (device : Party → Nat → Capabilities)

theorem v0_of {L : Log} {e₀ e₁ : Entry} (hs1 : e₁.sender = .verifier) (hmsg : (L.of .verifier).message 0 = some e₀)
    (sfx : Log) : (Log.of (L.push e₁ ++ sfx) .verifier).message 0 = some e₀ := by
  rw [of_append, of_push_to (by simp [hs1]), message_append_of _ (by rw [Log.message_push_of _ (by rw [hmsg]; rfl), hmsg]; rfl),
    Log.message_push_of _ (by rw [hmsg]; rfl), hmsg]

theorem v1_of {L : Log} {e₀ e₁ : Entry} (hs1 : e₁.sender = .verifier) (hat : Log.At 1 e₁ = true)
    (hmsg : (L.of .verifier).message 0 = some e₀) (hn : ((L.of .verifier).without 0).message 1 = none) (sfx : Log) :
    ((Log.of (L.push e₁ ++ sfx) .verifier).without 0).message 1 = some e₁ := by
  have h0 : ((L.of .verifier).message 0).isSome := by rw [hmsg]; rfl
  have h0' : (Log.message ((L.of .verifier).push e₁) 0).isSome := by rw [Log.message_push_of _ h0]; exact h0
  rw [of_append, of_push_to (by simp [hs1]), without_append_of h0', Log.without_push_of _ h0,
    message_append_of _ (by rw [Log.message_push_none _ hn hat]; rfl), Log.message_push_none _ hn hat]

theorem holdsAt_senders {st : State} (hs : ∀ e ∈ st.run.log, e.sender = .prover) (q : Party) :
    ∀ e ∈ holdsAt device st q, e.sender = .prover := by
  intro e he
  rw [holdsAt_eq] at he
  obtain ⟨e', he', rfl⟩ := Array.mem_map.mp he
  exact hs e' (Array.mem_filter.mp he').1

/-- **Before the relay, each honest party waits, refuses, or relays.** -/
theorem pre_moves (hlen : ¬ (adaptiveParties S).length ≤ 2) {st : State} (hI : Pre 2 st) (P : Prover)
    (r : Party → Nat → Option ByteArray) :
    ∀ p ∈ adaptiveParties S, p ≠ .prover → PreMove ((adaptiveParties S).erase .verifier) id p
      (moveAt (algT id most read pp) device st (P.turn device st) (r p) p) := by
  intro p hp hpp
  cases p with
  | prover => exact absurd rfl hpp
  | verifier =>
    rcases verifier_pre_many (read := read) (id := id) (most := most) (pp := pp) hlen
        (holdsAt_senders device hI.senders .verifier) (deviceAt device st .verifier (r .verifier))
      with h | ⟨r', pl, why, h⟩ | ⟨e, -, -, -, h⟩
    · exact .inl ⟨_, _, h⟩
    · exact .inr (.inl ⟨_, _, _, h⟩)
    · exact .inr (.inr ⟨rfl, _, h⟩)
  | attester n =>
    show PreMove _ id _ (build (S.adaptive id most read) pp (.attester n) () ((P.turn device st).observed n)
      (holdsAt device st (.attester n)) (deviceAt device st (.attester n) (r (.attester n))))
    cases hm : (holdsAt device st (.attester n)).message 1 with
    | none => exact .inl ⟨_, _, attester_wait hlen hp _ _ hm⟩
    | some e =>
      have he := holdsAt_senders device hI.senders _ e (Log.message_mem hm).1
      exact .inr (.inl ⟨_, _, _, attester_stray hlen hp _ _ hm (by rw [he]; simp)⟩)

/-- **The adaptive run where the verifier has just relayed its statement**: its log is the prover's messages `L` and
the relay `e₁` of the first message `e₀` the verifier holds, and the list's replay of `L` holds what the adaptive run
does, its paths swapped, but for `e₀` where the verifier is and for receivers where an attester is. -/
structure Relayed (st : State) (L : Log) (e₀ e₁ : Entry) : Prop where
  log : st.run.log = L.push e₁
  senders : ∀ e ∈ L, e.sender = .prover
  e₁run : e₁.run = []
  e₁place : e₁.place = 1
  e₁sender : e₁.sender = .verifier
  e₁rc : e₁.receivers = (adaptiveParties S).erase .verifier
  e₁bytes : e₁.bytes = e₀.bytes
  e₁time : e₁.time = L.size + st.run.waits
  msg : (L.of .verifier).message 0 = some e₀
  fit : e₀.bytes.size ≤ most pp
  none1 : ((L.of .verifier).without 0).message 1 = none
  bit : st.run.bit = false
  kept : ∀ k ∈ st.run.kept, k.1 = .prover
  times : ∀ e ∈ L, e.time < L.size + st.run.waits
  arr : ∀ t, L.size + st.run.waits + 1 ≤ t → st.arrival t = fun _ => 0
  ofv : (replay 2 L (L.size + st.run.waits) e₀.time).of .verifier = ((L.of .verifier).without 0).map (swE 2)
  ofa : ∀ n, ((replay 2 L (L.size + st.run.waits) e₀.time).of (.attester n)).map nr =
    ((L.of (.attester n)).map (swE 2)).map nr
  inside : (replay 2 L (L.size + st.run.waits) e₀.time).inside 0 = L.inside 2

theorem relay_next (hlen : ¬ (adaptiveParties S).length ≤ 2) {st : State} {R : Run} (hI : Pre 2 st) (hA : OfA st)
    (P : Prover) (r : Party → Nat → Option ByteArray) {b : ByteArray}
    (hg : moveAt (algT id most read pp) device st (P.turn device st) (r .verifier) .verifier =
      .send [] 1 ((adaptiveParties S).erase .verifier) b id none false)
    (hL : R.log = st.run.log.push ⟨[], 1, .verifier, (adaptiveParties S).erase .verifier, b,
      st.run.log.size + st.run.waits⟩) (hw : R.waits = st.run.waits) (hk : R.kept = st.run.kept)
    (hb : R.bit = st.run.bit) (turn : Turn) (c : ByteArray) :
    ∃ e₀, Relayed most pp (nextOf device st turn R c) st.run.log e₀
      ⟨[], 1, .verifier, (adaptiveParties S).erase .verifier, b, st.run.log.size + st.run.waits⟩ := by
  rcases verifier_pre_many (read := read) (id := id) (most := most) (pp := pp) hlen
      (holdsAt_senders device hI.senders .verifier) (deviceAt device st .verifier (r .verifier))
    with h | ⟨r', pl, why, h⟩ | ⟨e, hm, hf, hn, h⟩ <;>
    change build (S.adaptive id most read) pp .verifier () () (holdsAt device st .verifier)
      (deviceAt device st .verifier (r .verifier)) = _ at hg
  · rw [h] at hg; cases hg
  · rw [h] at hg; cases hg
  rw [h] at hg
  simp only [Move.send.injEq, true_and, and_true] at hg
  subst hg
  rw [holdsAt_eq, message_map _ _ (stamp_run _ _)] at hm
  rw [holdsAt_eq, without_map _ (stamp_run _ _), message_map _ _ (stamp_run _ _)] at hn
  cases hm0 : (st.run.log.of .verifier).message 0 with
  | none => rw [hm0] at hm; cases hm
  | some e₀ =>
    rw [hm0] at hm
    cases hm
    have hn' : ((st.run.log.of .verifier).without 0).message 1 = none := by
      cases h1 : ((st.run.log.of .verifier).without 0).message 1 with
      | none => rfl
      | some _ => rw [h1] at hn; cases hn
    have hR : (nextOf device st turn R c).run = R := rfl
    have hO := hI.ofv
    unfold OfV at hO
    rw [hm0] at hO
    refine ⟨e₀, ⟨hL, hI.senders, rfl, rfl, rfl, rfl, rfl, by rw [hR, hw], hm0, hf, hn', hb.trans hI.bit,
      (by rw [hR, hk]; exact hI.kept), fun e he => by rw [hR, hw]; exact hI.times e he, fun t ht => ?_,
      by rw [hR, hw]; exact hO,
      fun n => by rw [hR, hw]; exact hA n e₀.time, by rw [hR, hw]; exact hI.inside e₀.time⟩⟩
    rw [hR, hw] at ht
    funext q
    simp only [nextOf, show t ≠ st.run.log.size + st.run.waits by omega, ite_false]
    rw [hI.arr t (by omega)]

theorem startM_of {st : State} {L : Log} {e₀ e₁ : Entry} (hR : Relayed most pp st L e₀ e₁)
    (hcl : ∀ n, .attester n ∈ adaptiveParties S → (L.of (.attester n)).message 1 = none) :
    StartM S most pp st (replay 2 st.run.log (count₀ st) e₀.time) L e₀ e₁ := by
  have hc : count₀ st = L.size + st.run.waits + 1 := by simp [count₀, hR.log]; omega
  have hrep : replay 2 st.run.log (count₀ st) e₀.time = (replay 2 L (L.size + st.run.waits) e₀.time).push
      ⟨sw 2 e₁.run, e₁.place, .prover, rcM e₀.time e₁, e₁.bytes, L.size + st.run.waits⟩ := by
    rw [hc, hR.log]
    exact replay_push 2 hR.times e₁ hR.e₁time e₀.time
  have hrc : rcM e₀.time e₁ = [] := by simp [rcM, hR.e₁sender]
  refine ⟨hR.log, hR.senders, hR.e₁run, hR.e₁place, hR.e₁sender, hR.e₁rc, hR.e₁bytes, hR.msg, hR.fit, hR.none1, hcl,
    replay_senders 2 _ _ _, hR.kept, size_replay 2 _ _ _, ?_, fun n => ?_, ?_⟩
  · rw [hrep, of_push_not (by simp [hrc]), hR.ofv]
  · rw [hrep, of_push_not (by simp [hrc]), hR.ofa n]
  · rw [hrep, inside_push_nil _ _ (by simp [hR.e₁run, sw]), hR.inside, hR.log, inside_push_nil _ _ hR.e₁run]

end Relayed

section Many

variable {S : Spec} (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
  (G : S.Statement → Run → Prop) (δ : ℝ≥0∞) (device : Party → Nat → Capabilities)

/-- **Where the statement reads to nothing, or an attester holds a message of the prover's at place 1, the adaptive run
past the relay is never accepted**: the attester refuses at place 1 before the verifier's last round. -/
theorem relayed_zero (hlen : ¬ (adaptiveParties S).length ≤ 2) {st : State} {L : Log} {e₀ e₁ : Entry}
    (hR : Relayed most pp st L e₀ e₁)
    (hbad : ¬ ((∃ x, read e₀.bytes = .ok x) ∧
      ∀ n, .attester n ∈ adaptiveParties S → (L.of (.attester n)).message 1 = none)) (P : Prover) (fuel : Nat) :
    Game.prob (AdaptiveBad read G 2) (gameOf (adaptiveParties S) (algT id most read pp) device fuel st)
      (playOf (adaptiveParties S) (algT id most read pp) device P fuel st) ≤ 0 := by
  refine prob_gameOf_le_inv (adaptiveParties S) device (algT id most read pp) P
    (fun σ => (∃ sfx, σ.run.log = st.run.log ++ sfx) ∧ σ.run.bit = false) (fun _ => False) (AdaptiveBad read G 2) 0
    (fun _ _ _ h => h.elim) (fun σ hI _ hb => by simp [AdaptiveBad, hI.2] at hb) ?_ ?_ fuel st ⟨⟨#[], by simp⟩, hR.bit⟩
  · intro σ r R hI _ hstep hb
    obtain ⟨⟨sfx, hsfx⟩, hbit⟩ := hI
    rcases step_inl_log hstep with h | ⟨place, result, hp, hRb, -⟩
    · simp [AdaptiveBad, h, hbit] at hb
    have hok : result = .ok () := by
      have := hb.1
      rw [hRb] at this
      cases result with
      | ok u => rfl
      | error => simp [Except.isOk, Except.toBool] at this
    subst hok
    obtain ⟨-, hmv⟩ := mem_pairs.mp (pickOf_mem hp)
    have hm0 : (holdsAt device σ .verifier).message 0 = some (stamp device σ.arrival .verifier e₀) := by
      rw [holdsAt_eq, hsfx, hR.log, message_map _ _ (stamp_run _ _), v0_of hR.e₁sender hR.msg sfx]
      rfl
    have hm1 : ((holdsAt device σ .verifier).without 0).message 1 = some (stamp device σ.arrival .verifier e₁) := by
      rw [holdsAt_eq, hsfx, hR.log, without_map _ (stamp_run _ _), message_map _ _ (stamp_run _ _),
        v1_of hR.e₁sender (by simp [Log.At, hR.e₁run, hR.e₁place]) hR.msg hR.none1 sfx]
      rfl
    have he₀ := hR.senders e₀ (Array.mem_filter.mp (Log.message_mem hR.msg).1).1
    obtain ⟨h3, x, hx⟩ := verifier_relayed (id := id) (read := read) hlen (deviceAt device σ .verifier (r .verifier))
      hm0 hm1 he₀ hR.fit hR.e₁sender hR.e₁bytes hmv.symm
    have hex : ∃ n, .attester n ∈ adaptiveParties S ∧ (L.of (.attester n)).message 1 ≠ none := by
      by_contra hc
      exact hbad ⟨⟨x, hx⟩, fun n hn => by_contra fun h => hc ⟨n, hn, h⟩⟩
    obtain ⟨n, hn, hne⟩ := hex
    obtain ⟨e', he'⟩ := Option.ne_none_iff_exists'.mp hne
    have hs' := hR.senders e' (Array.mem_filter.mp (Log.message_mem he').1).1
    have hpush : (Log.of (L.push e₁) (.attester n)).message 1 = some e' := by
      rw [of_push]
      split
      · rw [Log.message_push_of _ (by rw [he']; rfl), he']
      · exact he'
    have hma : (holdsAt device σ (.attester n)).message 1 = some (stamp device σ.arrival (.attester n) e') := by
      rw [holdsAt_eq, hsfx, hR.log, message_map _ _ (stamp_run _ _), of_append,
        message_append_of _ (by rw [hpush]; rfl), hpush]
      rfl
    have hmove : moveAt (algT id most read pp) device σ (P.turn device σ) (r (.attester n)) (.attester n) =
        .abort [] 1 (senderRefusal 1) :=
      attester_stray hlen hn _ _ hma (by show e'.sender ≠ _; rw [hs']; simp)
    have hbef := pick_blocked hp hn (by rw [hmove]; rfl) (by simp)
    rw [hmove, h3] at hbef
    simp [Before, Move.position, List.cons_lt_cons_iff] at hbef
  · intro σ r R hI _ hstep c
    obtain ⟨⟨sfx, hsfx⟩, hbit⟩ := hI
    refine ⟨?_, (step_inr_bit hstep).trans hbit⟩
    rcases step_inr_log hstep with ⟨hl, -⟩ | ⟨q, mv, e, -, hl, -⟩
    · exact ⟨sfx, by show R.log = _; rw [hl, hsfx]⟩
    · exact ⟨sfx.push e, by show R.log = _; rw [hl, hsfx, Array.append_push]⟩

/-- **At the relay, the adaptive run is accepted badly with probability at most `δ`.** -/
theorem stop_le_many (hlen : ¬ (adaptiveParties S).length ≤ 2) (hprov : .prover ∈ S.parties)
    (hS : ∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) (P : Prover)
    (fuel : Nat) {st : State} {L : Log} {e₀ e₁ : Entry} (hR : Relayed most pp st L e₀ e₁) :
    Game.prob (AdaptiveBad read G 2) (gameOf (adaptiveParties S) (algT id most read pp) device fuel st)
      (playOf (adaptiveParties S) (algT id most read pp) device P fuel st) ≤ δ := by
  by_cases hgood : (∃ x, read e₀.bytes = .ok x) ∧
      ∀ n, .attester n ∈ adaptiveParties S → (L.of (.attester n)).message 1 = none
  · obtain ⟨⟨x₀, hr⟩, hcl⟩ := hgood
    have hst := startM_of most pp hR hcl
    have hc : count₀ st = L.size + st.run.waits + 1 := by simp [count₀, hR.log]; omega
    have hP : Party.prover ∈ adaptiveParties S := by simp [adaptiveParties, List.mem_eraseDups]
    refine (adaptive_le_allM id most read pp G P e₀.time hlen hst hr fuel st _
      (start_rel device 2 e₀.time hR.bit fun t ht => hR.arr t (by omega))).trans ?_
    rw [← pre_iter pp 2 device st e₀.time P x₀ (adaptiveParties S) hP _ (count₀ st) le_rfl fuel]
    have hL := (AllWith.allSoundWith [S] ((pp, ()) : (Spec.all [S]).Params)
      ((x₀, ()) : (Spec.all [S]).Statement) 0 (G x₀) δ).1 rfl hprov (fun device fuel => hS x₀ device fuel)
      ⟨fun h => absurd rfl h, trivial⟩ device (count₀ st + fuel)
    refine le_of_eq_of_le ?_ ((soundFor_iff _ _ _ _ _ _ _).mp hL (allProver 2 device P st e₀.time))
    refine (prob_same _ _ ?_ _ _ _ _).symm
    intro q
    simp only [Spec.all, adaptiveParties, List.mem_eraseDups, List.mem_cons, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.mem_append, List.not_mem_nil, or_false]
    constructor
    · rintro (rfl | hq)
      · exact .inr (.inr rfl)
      · exact .inl hq
    · rintro (hq | rfl | rfl)
      · exact .inr hq
      · exact .inr hprov
      · exact .inl rfl
  · exact (relayed_zero id most read pp G device hlen hR hgood P fuel).trans zero_le

end Many

/-- **An adaptive spec with any number of parties is sound for its spec's property of the run inside**: where `S`'s
parties and the prover and the verifier are more than two, `S`'s parties hold the prover, and `S` is sound at `δ` for
`G x` on every statement `x`, on every device family and fuel, the adaptive spec is sound at `δ` for: the verifier's
first message reads to a statement `x`, and `G x` holds of the run of `S` inside, at place 2. -/
def AdaptiveSoundMany : Prop :=
  ∀ (S : Spec) (id : String) (most : S.Params → Nat) (read : ByteArray → Flock.V S.Statement) (pp : S.Params)
    (G : S.Statement → Run → Prop) (δ : ℝ≥0∞),
    2 < (S.parties ++ [Party.prover, .verifier]).eraseDups.length → .prover ∈ S.parties →
    (∀ x device fuel, S.SoundFor pp x device fuel (fun run => G x (resultOf run.log)) δ) →
    ∀ device fuel, (S.adaptive id most read).SoundFor pp () device fuel
      (fun run => ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, read e.bytes = .ok x ∧
        G x (resultOf (run.log.inside 2))) δ

theorem adaptiveSoundMany : AdaptiveSoundMany := by
  intro S id most read pp G δ hlen hprov hS device fuel
  have hlen' : ¬ (adaptiveParties S).length ≤ 2 := by simp only [adaptiveParties]; omega
  refine (soundFor_iff _ _ _ _ _ _ _).mpr fun P => ?_
  refine prob_gameOf_le_inv (adaptiveParties S) device (algT id most read pp) P
    (fun st => (Pre 2 st ∧ OfA st) ∨ ∃ L e₀ e₁, Relayed most pp st L e₀ e₁)
    (fun st => ∃ L e₀ e₁, Relayed most pp st L e₀ e₁) (AdaptiveBad read G 2) δ
    (fun fuel st _ ⟨L, e₀, e₁, hR⟩ => stop_le_many id most read pp G δ device hlen' hprov hS P fuel hR)
    (fun st hI hns hb => ?_) (fun st r R hI hns hstep hb => ?_) (fun st r R hI hns hstep c => ?_) fuel {}
    (.inl ⟨pre_empty 2, ofa_empty⟩)
  · rcases hI with ⟨hpre, -⟩ | h
    · simp [AdaptiveBad, hpre.bit] at hb
    · exact hns h
  · rcases hI with ⟨hpre, -⟩ | h
    · have := step_pre_inl_many (pre_moves id most read pp device hlen' hpre P r) hstep
      simp [AdaptiveBad, this, hpre.bit] at hb
    · exact hns h
  · rcases hI with ⟨hpre, hA⟩ | h
    · rcases step_pre_many (pre_moves id most read pp device hlen' hpre P r) (fun b => rfl) hstep with
        hp | ⟨b, -, hg, hL, hw, hk, hb⟩
      · exact .inl ⟨hpre.next 2 device hp _ c, hA.next device hpre hp _ c⟩
      · obtain ⟨e₀, hR⟩ := relay_next id most read pp device hlen' hpre hA P r hg hL hw hk hb _ c
        exact .inr ⟨_, _, _, hR⟩
    · exact (hns h).elim

end Core.Spec
