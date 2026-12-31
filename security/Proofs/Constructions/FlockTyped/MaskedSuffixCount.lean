module

public import Proofs.Constructions.FlockTyped.OpeningCoinBlocks
public import Proofs.Constructions.FlockTyped.MaskedLevelBound
public import Proofs.Constructions.FlockTyped.MaskedHandover
public import Proofs.Constructions.FlockTyped.MaskedSuffixLaw
public import Proofs.Constructions.FlockTyped.MaskedTerminalTrials
import security.Proofs.Transfer.Finite

/-! From the blinded claim to the last query, on the live verifier. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type}

def laneCost (S : Constraints) (elements : List F) (L loss : ℕ → ℕ) (N l : ℕ) :=
  let n := (levelOf S.m l).lanes
  N * (loss l + L l * (n * (2 * (wides elements).length ^ (n - 1)))) /
    (seqs (wides elements) n).length

def sampleQueryCost (S : Constraints) (elements : List F) (rad L : ℕ → ℕ) (N l : ℕ) :=
  N * suffixBound elements S rad l (L (l + 1)) / (suffixDraws elements S l).length

/-- An integer count for N sessions. Lanes run through the last level.
Only earlier levels sample. The final query is charged once. -/
def maskedSuffixCost (S : Constraints) (elements : List F) (rad L loss : ℕ → ℕ) (N : ℕ) :=
  let R := lastIndex S.m
  (((List.range (R + 1)).tail).map (laneCost S elements L loss N)).sum +
    (((List.range R).tail).map (sampleQueryCost S elements rad L N)).sum +
    N * queriesBound S rad elements.length 1 R / elements.length ^ (slotCount S R + alphaCount S R + 1)

private theorem positive_range (l r : ℕ) : l ∈ (List.range r).tail ↔ 0 < l ∧ l < r := by
  cases r with
  | zero => simp
  | succ r =>
    rw [List.range_succ_eq_map, List.tail_cons, List.mem_map]
    simp only [List.mem_range]
    constructor
    · rintro ⟨j, hj, rfl⟩
      omega
    · rintro ⟨pos, lt⟩
      exact ⟨l - 1, by omega, by omega⟩

private theorem sample_query_pos (elements : List F) (many : 0 < elements.length) (n k : ℕ) :
    0 < (Transfer.pairs (sampleDraws elements n) (draws elements k)).length := by
  rw [Transfer.pairs_length, sampleDraws,
    length_flatMap_const _ _ _ fun _ => length_flatMap_const _ _ _ fun _ =>
      length_flatMap_const _ _ _ fun _ => List.length_map _]
  simp only [length_draws]
  positivity

variable [Field F] [Extension F] [CharP F 2] [IsDomain (Wide F)] [DecidableEq F]
  [DecidableEq Digest] [Inhabited Digest]
  (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ) (rad L loss : ℕ → ℕ)
  {Op : Nat → Type} {Blind : Type} {w : Nat}
  (D : CircuitDescription Op) (commit : Commitment Blind w)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
  (σ : Strategy) (d : MaskedSessionResponse Digest F (constraints s))
  (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
  (elements : List F) (many : 0 < elements.length) (nodup : elements.Nodup)
  (later : Bool × Fin (levelsAt (constraints s).m - 1) →
    MaskedSessionCoins F (constraints s) → List (Entry Digest))
  (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
  (large : 22 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
  (lists : ListSize packing ω (constraints s) rad L)
  (fold : LanesFold packing ω (constraints s) rad
    (fun j => seqs (wides elements) (levelOf (constraints s).m j).lanes) loss)
  (uniform : ∀ l, 0 < l → l ≤ lastIndex (constraints s).m →
    ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)

include shape many nodup fixed large small lists fold uniform in
/-- In either repetition, count accepted sessions with agreeing rows
but no nearby explanation at level one. -/
theorem masked_suffix_count (second : Bool) (root : List (Entry Digest)) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
        point low s m c = true ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun P _ => P 1) second c m (maskedPools root later c second)) ≤
      maskedSuffixCost S elements rad L loss cs.length := by
  intro S cs run
  let R := lastIndex S.m
  let event := fun (test : (ℕ → Prop) → (ℕ → Prop) → Prop) c => ∃ m, run c = some m ∧
    SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad test second
      c m (maskedPools root later c second)
  let lane := fun l => event (fun P A => P l ∧ ¬ A l)
  let step := fun l => event (fun P A => A l ∧ ¬ P (l + 1))
  let finalQuery := fun c => ∃ m, run c = some m ∧
    SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second c m
      (maskedPools root later c second)
  have laneBound := hits.union cs (List.range (R + 1)).tail lane (laneCost S elements L loss cs.length)
  have stepBound := hits.union cs (List.range R).tail step (sampleQueryCost S elements rad L cs.length)
  have pos : 0 < R := by
    have := levelsAt_ge S.m
    simp only [R, lastIndex, length_schedule]
    omega
  refine (hits.split cs (b := fun c => (∃ l ∈ (List.range (R + 1)).tail, lane l c) ∨
      (∃ l ∈ (List.range R).tail, step l c)) (c := finalQuery) ?_).trans
    (Nat.add_le_add ((hits.split cs (fun _ h => h)).trans (Nat.add_le_add (laneBound ?_) (stepBound ?_))) ?_)
  · rintro c ⟨m, parsed, ok, bad⟩
    rcases maskedFlock_suffix D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s m c second ok rad (maskedPools root later c second) bad.2.1 bad.2.2 with
      ⟨l, pl, hl, e⟩ | ⟨l, pl, hl, e⟩ | last
    · exact .inl (.inl ⟨l, (positive_range _ _).mpr ⟨pl, Nat.lt_succ_of_le hl⟩,
        m, parsed, bad.1, bad.2.1, e⟩)
    · exact .inl (.inr ⟨l, (positive_range _ _).mpr ⟨pl, hl⟩, m, parsed, bad.1, bad.2.1, e⟩)
    · exact .inr ⟨m, parsed, last⟩
  · intro l hl
    obtain ⟨pl, lt⟩ := (positive_range _ _).mp hl
    apply (Nat.le_div_iff_mul_le (by rw [length_seqs, wides, List.length_map, Transfer.pairs_length]; positivity)).mpr
    exact masked_lane_bound coin bits digest width lagrange skip pinned packing ω padding node leaf
      saltBits low rad L D commit constraints s σ d shape elements second root later fixed large small lists
      l pl (Nat.le_of_lt_succ lt) (nodup_wides elements nodup) loss fold
  · intro l hl
    obtain ⟨pl, lt⟩ := (positive_range _ _).mp hl
    exact (Nat.le_div_iff_mul_le (sample_query_pos elements many ((levelOf S.m l).cols + 1)
      (slotCount S l + alphaCount S l + 1))).mpr
      (masked_suffix_bound coin bits digest width lagrange skip pinned packing ω padding node leaf
        saltBits low rad L D commit constraints s σ d shape elements second root later fixed large small lists
        l pl lt nodup (uniform l pl lt.le))
  · exact (Nat.le_div_iff_mul_le (pow_pos many _)).mpr
      (masked_terminal_bound coin bits digest width lagrange skip pinned packing ω padding node leaf
        saltBits low rad σ elements nodup D commit constraints s d shape large small (uniform R pos le_rfl)
        second root later fixed)


/-- The first block uses the masked query count. Subsequent levels
use the ordinary schedule. -/
def maskedHandoverCost (S : Constraints) (elements : List F) (rad L loss : ℕ → ℕ) (N : ℕ) :=
  N * handoverBound elements S.m (rad 0) (L 1) / (handoverDraws elements S.m).length +
    maskedSuffixCost S elements rad L loss N

include shape many nodup fixed large small lists fold in
/-- Count one repetition for any fixed pool of root entries. No
independence between the two repetitions is needed. -/
theorem masked_handover_count
    (flat : ∀ l ≤ lastIndex (constraints s).m, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (second : Bool) (root : List (Entry Digest)) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
        point low s m c = true ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun _ A => A 0) second c m (maskedPools root later c second)) ≤
      maskedHandoverCost S elements rad L loss cs.length := by
  intro S cs run
  let error := fun test c => ∃ m, run c = some m ∧
    SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad test second
      c m (maskedPools root later c second)
  have first : ∀ t ≤ (hiddenLevel0 S.m).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length := by
    have eq : (hiddenLevel0 S.m).d = (levelOf S.m 0).d := by
      have := levelsAt_ge S.m
      rw [hiddenLevel0, hiddenSchedule_zero, levelOf, schedule_getD _ _ (by omega)]
      rfl
    rw [eq]
    exact flat 0 (Nat.zero_le _)
  have next := masked_suffix_count coin bits digest width lagrange skip pinned packing
    ω padding node leaf tauLeaf saltBits point low rad L loss D commit constraints s σ d shape
    elements many nodup later fixed large small lists fold (fun l _ => flat l) second root
  have initial := masked_handover_bound coin bits digest width lagrange skip pinned packing
    ω padding node leaf saltBits low rad L D commit constraints s σ d shape elements second root
    later fixed large small lists nodup first
  have positive : 0 < (handoverDraws elements S.m).length := sample_query_pos elements many _ _
  refine (hits.split cs (b := error (fun P A => A 0 ∧ ¬ P 1)) ?_).trans
    (Nat.add_le_add ((Nat.le_div_iff_mul_le positive).mpr initial) next)
  rintro c ⟨m, parsed, ok, bad⟩
  by_cases h : SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
      (fun P _ => P 1) second c m (maskedPools root later c second)
  · exact .inr ⟨m, parsed, ok, h⟩
  · exact .inl ⟨m, parsed, bad.1, bad.2.1, bad.2.2, fun pre => h ⟨bad.1, bad.2.1, pre⟩⟩

include shape many nodup fixed large small lists fold in
/-- Both repetitions and the same seed of root reruns as the row
recovery theorem. The two repetitions may fail on correlated events. -/
theorem masked_handover_trials
    (flat : ∀ l ≤ lastIndex (constraints s).m, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) (n : ℕ) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let root := fun seed : List (MaskedSessionCoins F S) =>
      seed.flatMap fun c => maskedEntries low c (run c)
    let trials := Transfer.pairs cs (seqs cs n)
    hits trials (fun t => ∃ second m, run t.1 = some m ∧
      maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
        point low s m t.1 = true ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
        (fun _ A => A 0) second t.1 m (maskedPools (root t.2) later t.1 second)) * cs.length ≤
      trials.length * (2 * maskedHandoverCost S elements rad L loss cs.length) := by
  intro S cs run root trials
  refine hits_both_seeds cs (seqs cs n) (fun second seed c => ∃ m, run c = some m ∧
    maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s m c = true ∧
    SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
      (fun _ A => A 0) second c m (maskedPools (root seed) later c second)) _ _ ?_
  intro second seed
  rw [Nat.mul_comm (hits _ _)]
  apply Nat.mul_le_mul_left
  exact masked_handover_count coin bits digest width lagrange skip pinned packing ω padding
    node leaf tauLeaf saltBits point low rad L loss D commit constraints s σ d shape elements many
    nodup later fixed large small lists fold flat second (root seed)

end Constructions.FlockTyped
