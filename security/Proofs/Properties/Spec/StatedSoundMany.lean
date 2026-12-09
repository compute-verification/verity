module

public import Proofs.Properties.Spec.StatedSound

/-!
# A stated spec's soundness from its spec's, with any number of parties

Where the run has a party besides the prover and the verifier, the verifier relays the first message to every party,
and the run of `S` is at place 2. Until the relay the stated run is the two-party one's prefix; at the relay, either
the statement reads to nothing or an attester holds a stray message at place 1, and the run is never accepted, or the
run from there on is coupled to the list of `S` alone, against a list prover that replays the stated run.
-/

@[expose] public section

namespace Core.Spec

open Verity ListSim ListWith Properties.Spec.Loop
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

theorem step_nr {W : Type} (m : Message W) (p : Party) (d : Device) (id : String) (parties : List Party)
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

theorem lastMove_nr {p : Party} (hp : p ≠ .verifier) (d : Device) (id : String) (check : View Unit → Flock.V Unit)
    {L L' : Log} (hL : L.map nr = L'.map nr) (h : Held) : lastMove p d id check L h = lastMove p d id check L' h := by
  have hf : (L.find? (·.sender != p)).map nr = (L'.find? (·.sender != p)).map nr := by
    rw [find_nr L _ (fun _ => rfl), find_nr L' _ (fun _ => rfl), hL]
  have hpv : (p != .verifier) = true := by simpa using hp
  unfold lastMove
  dsimp only
  rw [if_pos hpv, if_pos hpv]
  rcases h1 : L.find? (·.sender != p) with _ | e <;> rcases h2 : L'.find? (·.sender != p) with _ | e' <;>
    rw [h1, h2] at hf <;> simp only [Option.map_none, Option.map_some, reduceCtorEq, Option.some.injEq] at hf
  · simp only [h1, h2]
  · have hr : e.run = e'.run := by simpa using congrArg Entry.run hf
    have hpl : e.place = e'.place := by simpa using congrArg Entry.place hf
    simp only [h1, h2, hr, hpl]

/-- **A party's walk but the verifier's reads no receivers** of the entries it holds. -/
theorem walk_nr (p : Party) (hp : p ≠ .verifier) (d : Device) :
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

theorem lpos_inner (u : List Nat) (hu : u ≠ []) : lpos K (K :: u) = false := by
  simp [lpos, hu]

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
  · simp [List.cons_lt_cons_iff]
  · refine ⟨?_, ?_⟩ <;> simp [List.cons_lt_cons_iff] <;> omega

theorem pos_last {p : List Nat} (hp : lpos K p = false) (hne : p ≠ []) : p < [K + 1] ↔ swP K p < [1] := by
  rcases p with _ | ⟨a, r⟩
  · exact absurd rfl hne
  rcases swP_inner K hK hp with ⟨rfl, -, hs⟩ | ⟨hlt, hs⟩ <;> rw [hs] <;> simp [List.cons_lt_cons_iff] <;> omega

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

/-- A move of the stated run and the list's that no step goes on past without ending the run with no bit. -/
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

theorem PK.lpos {q : Party} {a b : Move} (h : PK K q a b) : lpos K a.position = false := by
  rcases h with ⟨i, hi, rfl, -⟩ | ⟨-, r, r', rfl, -⟩ | ⟨-, -, h, -⟩
  · rw [position_under i K hi]
    exact lpos_inner K hK _ (position_ne_nil i hi)
  · exact lpos_last K hK
  · exact h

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

/-- **A step of the stated run beside the list's, among any parties**: where each honest party's moves are related
(`HRel`), and the list prover's move is the stated one's with its path swapped, first where the stated one asks to be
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
      rw [h1, position_under i K har, lpos_inner K hK _ (position_ne_nil i har)] at hlp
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
        rw [hk.lpos hK] at this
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

end Core.Spec
