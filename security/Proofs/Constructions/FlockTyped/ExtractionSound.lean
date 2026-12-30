import Proofs.Constructions.FlockTyped.SoundBounds
import Proofs.Constructions.FlockTyped.Counts.Reruns

/-! **(e) Extraction**, for any prover: a lost draw is one where the fresh run opens a level-0 position that none of the
reruns opens, and every opened position is below 2^d₀, so `fresh_alone_any` bounds the lost draws by a share
2^d₀/(e·reruns). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common
open Constructions.Common (seqs)

/-! ## Every opened position is below 2^d of the largest level -/

theorem strataOf_le (d : Nat) : ∀ fuel rem c, c ∈ strataOf d fuel rem → c ≤ d
  | 0, _, _, h => by simp [strataOf] at h
  | fuel + 1, rem, c, h => by
    unfold strataOf at h
    split_ifs at h with z
    · simp at h
    · rcases List.mem_cons.mp h with rfl | h
      · exact Nat.min_le_right _ _
      · exact strataOf_le d fuel _ c h

theorem positions_lt {E : Type} (low : E → Nat) (lv : Level) (coins : List E) :
    ∀ x ∈ positions low lv coins, x < 2 ^ lv.d := by
  intro x hx
  simp only [positions, List.mem_map] at hx
  obtain ⟨⟨⟨c, s⟩, coin⟩, mem, rfl⟩ := hx
  have slot := (List.of_mem_zip mem).1
  simp only [List.mem_flatMap, List.mem_map, List.mem_range] at slot
  obtain ⟨c', hc, s', hs, eq⟩ := slot
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
  have cd : c' ≤ lv.d := strataOf_le lv.d _ _ c' hc
  have split : 2 ^ lv.d = 2 ^ c' * 2 ^ (lv.d - c') := by rw [← Nat.pow_add]; congr 1; omega
  apply Nat.or_lt_two_pow
  · rw [Nat.shiftLeft_eq, split]
    exact Nat.mul_lt_mul_of_pos_right hs (Nat.two_pow_pos _)
  · exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.pow_le_pow_right (by omega) (by omega))

theorem foldl_third {σ α β γ : Type} (f : σ × β × List γ → α → σ × β × List γ) (P : γ → Prop)
    (step : ∀ acc a, (∀ g ∈ acc.2.2, P g) → ∀ g ∈ (f acc a).2.2, P g) :
    ∀ (l : List α) (init : σ × β × List γ), (∀ g ∈ init.2.2, P g) → ∀ g ∈ (l.foldl f init).2.2, P g
  | [], _, h => h
  | a :: l, init, h => foldl_third f P step l (f init a) (step init a h)

section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  (ω : Nat → E) (pack : Word → E) (low : E → Nat) {Digest : Type}

/-- Every level's positions in `checkFrom` are below 2^D, D at least every level's d in the schedule. -/
theorem checkFrom_positions (sch : List Level) (S : Constraints) (cap : List Digest) (b : Batched E A S)
    (r : OpeningResponse Digest A) (c : OpeningCoins E) (o : Openings Digest) (start : Carried E A) (D : Nat)
    (le : ∀ l, (sch.getD l ⟨0, 0, 0, 0⟩).d ≤ D) :
    ∀ L ∈ (checkFrom ω pack low sch S cap b r c o start).2.2, ∀ x ∈ L.2.2, x < 2 ^ D := by
  have lt : ∀ l coins, ∀ x ∈ positions low (sch.getD l ⟨0, 0, 0, 0⟩) coins, x < 2 ^ D := fun l coins x hx =>
    Nat.lt_of_lt_of_le (positions_lt low _ coins x hx) (Nat.pow_le_pow_right (by omega) (le l))
  intro L hL x hx
  simp only [checkFrom] at hL
  have mem := (List.of_mem_zip (List.of_mem_zip hL).2).2
  rcases List.mem_append.mp mem with inFold | last
  · refine foldl_third _ (fun ps => ∀ x ∈ ps, x < 2 ^ D) ?_ _ _ (by simp) _ inFold x hx
    intro acc a h g hg
    simp only [List.mem_append, List.mem_singleton] at hg
    rcases hg with hg | rfl
    · exact h g hg
    · exact lt _ _
  · rw [List.mem_singleton.mp last] at hx
    exact lt _ _ x hx

end check

/-- An entry's position is one of its level's. -/
theorem entries_pos {Digest : Type} (levels : List (Level × List Digest × List Nat)) (o : Openings Digest) :
    ∀ e ∈ entries levels o, ∃ L ∈ levels, e.pos ∈ L.2.2 := by
  intro e he
  simp only [entries, List.mem_flatMap, List.mem_map] at he
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hl, ⟨p, row, salt, path⟩, hp, rfl⟩ := he
  exact ⟨(lv, cap, pos), by obtain ⟨lt, eq⟩ := List.mem_zipIdx' hl; rw [eq]; exact List.getElem_mem _, (List.of_mem_zip hp).1⟩

/-- From m = 15 on, no level of the schedule has more positions than level 0. -/
theorem schedule_le (m : Nat) (from15 : 15 ≤ m) (l : Nat) :
    ((schedule m).getD l ⟨0, 0, 0, 0⟩).d ≤ ((schedule m).getD 0 ⟨0, 0, 0, 0⟩).d := by
  have three : 0 < levelsAt m := by unfold levelsAt; split_ifs <;> omega
  simp only [schedule, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range three, Option.map_some,
    Option.getD_some]
  rcases Nat.lt_or_ge l (levelsAt m) with lt | ge
  · rw [List.getElem?_range lt]
    simp only [Option.map_some, Option.getD_some, Level.d, levelAt, firstLanes]
    unfold levelsAt at lt
    split_ifs at lt ⊢ <;> omega
  · rw [List.getElem?_eq_none (by simpa using ge)]
    simp [Level.d]

section extraction
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- From m = 15 on, every entry of a transcript is at a position below 2^d₀. -/
theorem sessionEntries_pos (S : Constraints) (from15 : 15 ≤ S.m) (t : Transcript (E := E) (Digest := Digest) S) :
    ∀ e ∈ sessionEntries lagrange skip pinned packing ω low S t, e.pos < 2 ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d := by
  intro e he
  have rep : ∀ w, e ∈ repEntries lagrange skip pinned packing ω low S t w →
      e.pos < 2 ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d := by
    intro w hw
    unfold repEntries at hw
    split at hw
    · simp at hw
    · obtain ⟨L, hL, hp⟩ := entries_pos _ _ e hw
      exact checkFrom_positions ω packing.pack low _ S _ _ _ _ _ _ _ (schedule_le S.m from15) L hL e.pos hp
  rcases List.mem_append.mp he with h | h
  · exact rep 0 h
  · exact rep 1 h

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
/-- The draws are the sessions, each beside every seed. -/
theorem sessionDraws_pairs {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S))
    (seeds : List (List (SessionCoins E S))) :
    Soundness.sessionDraws points coins seeds = Transfer.pairs (sessions points coins) seeds := by
  have pairs_map : ∀ {X Y Z : Type} (f : X → Z) (xs : List X) (ys : List Y),
      (Transfer.pairs xs ys).map (fun w => (f w.1, w.2)) = Transfer.pairs (xs.map f) ys := by
    intro X Y Z f xs ys; induction xs <;> simp_all [Transfer.pairs]
  exact pairs_map (fun x : LinkPoints E S × RepetitionCoins E S × RepetitionCoins E S =>
    (⟨x.1, x.2.1, x.2.2⟩ : SessionCoins E S)) _ seeds

/-- A lost transcript opens a level-0 position that no rerun opens. -/
theorem lost_alone [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S))
    (t : Transcript (E := E) (Digest := Digest) S)
    (lost : Lost lagrange skip pinned packing ω node leaf saltBits low S ts t) :
    ∃ e ∈ sessionEntries lagrange skip pinned packing ω low S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧
      ∀ t' ∈ ts, ¬∃ e' ∈ sessionEntries lagrange skip pinned packing ω low S t', e'.level = 0 ∧
        e'.opens node leaf saltBits = true ∧ e'.pos = e.pos := by
  obtain ⟨e, he, l0, op, none⟩ := lost
  refine ⟨e, he, l0, op, fun t' ht' ⟨e', he', l0', op', pos'⟩ => ?_⟩
  simp only [fill, Option.map_eq_none_iff, List.find?_eq_none] at none
  exact absurd (none e' (List.mem_flatMap.mpr ⟨t', ht', List.mem_filter.mpr ⟨he', by simp [l0', op']⟩⟩))
    (by simp [pos'])

/-- **(e) Extraction**, for any prover, from m = 15 on and with at least one rerun. -/
theorem extraction [DecidableEq Digest] (S : Constraints) {Prover : Type}
    (run : Prover → Run (E := E) (Digest := Digest) S) (points : List (LinkPoints E S))
    (coins : List (RepetitionCoins E S)) (reruns : Nat) (some : 0 < reruns) (from15 : 15 ≤ S.m) :
    Extraction lagrange skip pinned packing ω node leaf saltBits low S run points coins reruns := by
  intro P
  rw [sessionDraws_pairs]
  have := fresh_alone_any (sessions points coins) reruns (2 ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d) some
    (fun q c => ∃ e ∈ sessionEntries lagrange skip pinned packing ω low S (c, run P c), e.level = 0 ∧
      e.opens node leaf saltBits = true ∧ e.pos = q)
    (fun d => Lost lagrange skip pinned packing ω node leaf saltBits low S (d.2.map fun c => (c, run P c))
      (d.1, run P d.1))
    (fun d _ lost => by
      obtain ⟨e, he, l0, op, alone⟩ := lost_alone lagrange skip pinned packing ω node leaf saltBits low S _ _ lost
      exact ⟨e.pos, sessionEntries_pos lagrange skip pinned packing ω low S from15 _ e he, ⟨e, he, l0, op, rfl⟩,
        fun c hc => alone _ (List.mem_map_of_mem hc)⟩)
  push_cast at this
  exact this

end extraction

end Constructions.FlockTyped
