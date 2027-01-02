module

public import Proofs.Constructions.FlockTyped.SoundBounds
public import Proofs.Constructions.Reruns
public import Proofs.Constructions.FlockTyped.OpeningAsk

/-! **Extraction**, for any prover: a lost draw is one where the fresh run opens a level-0 position that none of the
reruns opens, and every opened position is below 2^d₀, so `fresh_alone_any` bounds the lost draws by a share
2^d₀/(e·reruns). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common
open Constructions.Common (seqs)

/-! ## Every opened position is below 2^d of the largest level -/

/-- A malformed reply can shorten the fold list. Its final query still uses
the last scheduled level, so a bound on all scheduled widths suffices. -/
theorem checked_positions {Digest E : Type} (low : E → Nat) (sch : List Level)
    (root : List Digest) (caps : List (List Digest)) (c : OpeningCoins E)
    (D : Nat) (le : ∀ l, (sch.getD l noLevel).d ≤ D)
    {L : Level × List Digest × List Nat} (mem : L ∈ checkedLevels low sch root caps c) :
    ∀ x ∈ L.2.2, x < 2 ^ D := by
  obtain ⟨lv, cp, pos⟩ := L
  intro x hp
  have requested := (List.of_mem_zip (List.of_mem_zip mem).2).2
  have bound : ∀ l qs, x ∈ positions low (sch.getD l noLevel) qs → x < 2 ^ D :=
    fun l qs h => Nat.lt_of_lt_of_le (positions_lt low _ qs _ h) (Nat.pow_le_pow_right (by omega) (le l))
  rw [IOP.requests,List.map_append,List.map_map,List.map_singleton] at requested
  rcases List.mem_append.mp requested with fold | last
  · obtain ⟨z, _, rfl⟩ := List.mem_map.mp fold
    exact bound _ _ hp
  · rw [List.mem_singleton] at last
    rw [last] at hp
    exact bound _ _ hp

/-- From m = 15 on, no level of the schedule has more positions than level 0. -/
theorem schedule_le (m : Nat) (from15 : 15 ≤ m) (l : Nat) :
    ((schedule m).getD l noLevel).d ≤ ((schedule m).getD 0 noLevel).d := by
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
variable {E Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- From m = 15 on, every entry of a transcript is at a position below 2^d₀. -/
theorem sessionEntries_pos (S : Constraints) (from15 : 15 ≤ S.m) (t : RunTranscript (E := E) (Digest := Digest) S) :
    ∀ e ∈ sessionEntries low S t, e.pos < 2 ^ ((schedule S.m).getD 0 noLevel).d := by
  intro e he
  have rep : ∀ w, e ∈ repEntries low S t w →
      e.pos < 2 ^ ((schedule S.m).getD 0 noLevel).d := by
    intro w hw
    unfold repEntries at hw
    split at hw
    · simp at hw
    · obtain ⟨pos, hl, hp⟩ := mem_entries_pos hw
      exact checked_positions low _ _ _ _ _ (schedule_le S.m from15) (List.mem_of_getElem? hl) e.pos hp
  rcases List.mem_append.mp he with h | h
  · exact rep 0 h
  · exact rep 1 h

/-- A lost transcript opens a level-0 position that no rerun opens. -/
theorem lost_alone [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S))
    (t : RunTranscript (E := E) (Digest := Digest) S)
    (lost : Lost node leaf saltBits low S ts t) :
    ∃ e ∈ sessionEntries low S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧
      ∀ t' ∈ ts, ¬∃ e' ∈ sessionEntries low S t', e'.level = 0 ∧
        e'.opens node leaf saltBits = true ∧ e'.pos = e.pos := by
  obtain ⟨e, he, l0, op, none⟩ := lost
  refine ⟨e, he, l0, op, fun t' ht' ⟨e', he', l0', op', pos'⟩ => ?_⟩
  simp only [fill, Option.map_eq_none_iff, List.find?_eq_none] at none
  exact absurd (none e' (List.mem_flatMap.mpr ⟨t', ht', List.mem_filter.mpr ⟨he', by simp [l0', op']⟩⟩))
    (by simp [pos'])

/-- **Extraction**, for any prover, from m = 15 on and with at least one rerun. -/
theorem extraction [DecidableEq Digest] (S : Constraints) {Prover : Type}
    (run : Prover → Run (E := E) (Digest := Digest) S) (points : List (LinkPoints E S))
    (coins : List (RepetitionCoins E S)) (reruns : Nat) (some : 0 < reruns) (from15 : 15 ≤ S.m) :
    Extraction node leaf saltBits low S run points coins reruns := by
  intro P
  rw [seededDraws_pairs]
  have := fresh_alone_any (sessions points coins) reruns (2 ^ ((schedule S.m).getD 0 noLevel).d) some
    (fun q c => ∃ e ∈ sessionEntries low S (c, run P c), e.level = 0 ∧
      e.opens node leaf saltBits = true ∧ e.pos = q)
    (fun d => Lost node leaf saltBits low S (d.2.map fun c => (c, run P c))
      (d.1, run P d.1))
    (fun d _ lost => by
      obtain ⟨e, he, l0, op, alone⟩ := lost_alone node leaf saltBits low S _ _ lost
      exact ⟨e.pos, sessionEntries_pos low S from15 _ e he, ⟨e, he, l0, op, rfl⟩,
        fun c hc => alone _ (List.mem_map_of_mem hc)⟩)
  push_cast at this
  exact this

end extraction

end Constructions.FlockTyped
