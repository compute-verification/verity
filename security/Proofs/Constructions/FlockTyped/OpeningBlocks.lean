module

public import Proofs.Constructions.FlockTyped.Counts.Partition
public import Proofs.Constructions.FlockTyped.OpeningCapDraws
public import Proofs.Constructions.FlockTyped.OpeningQueryDraws
public import Proofs.Constructions.FlockTyped.OpeningSuffixState

/-! Group the actual opening draws by one lane or sample and query block. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} (elements : List F)

private theorem two_samples (n : ℕ) :
    seqs ((seqs elements n).flatMap fun z => elements.map fun β => (z, β)) 2 =
      sampleDraws elements n := by
  have one {A : Type} (xs : List A) : seqs xs 1 = xs.map (fun a => [a]) := by
    change (xs.flatMap fun a => [[a]]) = _
    induction xs <;> simp_all
  rw [seqs_succ, one, seqs_draws]
  simp only [sampleDraws, List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map, Function.comp_def]

variable [OfNat F 0] (S : Constraints) (l : ℕ)

/-- One block per choice of all other draws. The last level has lanes
but no subsequent fold. -/
theorem opening_lane_blocks (pos : 0 < l) (hl : l ≤ lastIndex S.m) :
    InBlocks (everyOpening elements (hiddenSchedule S.m) S)
      (seqs (wides elements) (levelOf S.m l).lanes) fun f =>
        (∀ t, laneCoins S (f t) l = t) ∧
        ∀ t u, (f t).point = (f u).point ∧ (f t).batch = (f u).batch ∧
          (f t).folds.take l = (f u).folds.take l := by
  have valid : l ≤ levelsAt S.m - 1 := by simpa only [lastIndex, length_schedule] using hl
  have n := levelsAt_ge S.m
  by_cases mid : l < lastIndex S.m
  · have lt : l < (hiddenSchedule S.m).length - 1 := by
      simpa only [hiddenSchedule_length, lastIndex, length_schedule] using mid
    rw [opening_at_cap elements _ S l lt]
    unfold beforeCap
    simp only [List.flatMap_assoc, List.flatMap_map, hidden_level_eq S.m l pos (by omega)]
    iterate 3 refine InBlocks.flatMap fun _ _ => ?_
    rename_i p _ b _ fs hfs
    have len : fs.length = l := by simpa using length_of_mem_vectors hfs
    refine InBlocks.swap (g := fun rs y => joinAtCap (p, b, fs, rs) y) ?_
    rintro ⟨sm, q, rest, rs, z⟩ _
    rw [← len] at mid
    simp only [laneCoins, mid, ↓reduceIte, foldCoinsAt, joinAtCap, ← len, List.take_left,
      List.getD_eq_getElem?_getD, List.getElem?_append, lt_self_iff_false, Nat.sub_self,
      List.getElem?_cons_zero, Option.getD_some, implies_true, and_self]
  · have eq : l = levelsAt S.m - 1 := by simp only [lastIndex, length_schedule] at mid; omega
    have lanes : (levelOf S.m l).lanes = 4 := by
      rw [levelOf, schedule_getD _ _ (by omega), eq]
      exact lanesAt_last _
    rw [lanes]
    unfold everyOpening
    iterate 3 refine InBlocks.flatMap fun _ _ => ?_
    refine InBlocks.swap ?_
    intro q _
    simp [laneCoins, mid]

/-- After fixing the current cap, vary exactly its two samples and its
queries. The lists have the multiplicities used by the algebraic count. -/
theorem opening_sample_blocks (sch : List Level) (lt : l < sch.length - 1)
    (n Q K : ℕ) (dim : n = (sch.getD (l + 1) noLevel).cols + 4)
    (queries : Q = (sch.getD l noLevel).queries)
    (alphas : K = Nat.log2 ((sch.getD l noLevel).queries - 1) + 1) :
    InBlocks (everyOpening elements sch S)
      (Transfer.pairs (sampleDraws elements n) (draws elements (Q + K + 1))) fun f =>
      (∀ t, (foldCoinsAt (f t) l).samples = t.1 ∧ (foldCoinsAt (f t) l).query = toQueryCoins Q K t.2) ∧
      ∀ t u, openingPrefix l (f t) = openingPrefix l (f u) := by
  rw [opening_at_cap elements _ S l lt]
  refine InBlocks.flatMap fun x hx => ?_
  let rest := (vectors (((List.range (sch.length - 1)).drop (l + 1)).map (foldChoices elements sch))).flatMap
    fun fs => (seqs (wides elements) 4).flatMap fun rs =>
      (everyQuery elements (sch.getD (sch.length - 1) noLevel)).map fun last => (fs, rs, last)
  let fill := fun (t : List (List F × F) × (Fin (Q + K + 1) → F))
    (y : List (FoldCoins F) × List (Wide F) × QueryCoins F) =>
      joinAtCap x (t.1, toQueryCoins Q K t.2, y)
  have split : (afterCap elements sch l).map (joinAtCap x) =
      (Transfer.pairs (sampleDraws elements n) (draws elements (Q + K + 1))).flatMap fun t => rest.map (fill t) := by
    unfold afterCap
    dsimp only
    rw [two_samples, ← dim, everyQuery_draws elements _ Q K queries alphas]
    simp only [Transfer.pairs, List.flatMap_assoc, List.flatMap_map, List.map_flatMap,
      List.map_map, Function.comp_def, rest, fill]
  rw [split]
  refine InBlocks.swap (g := fill) fun y _ => ⟨?_, ?_⟩
  · intro t
    simp only [beforeCap, List.mem_flatMap, List.mem_map] at hx
    obtain ⟨p, _, b, _, fs, hfs, rs, _, rfl⟩ := hx
    have len : fs.length = l := by simpa using length_of_mem_vectors hfs
    simp only [fill, joinAtCap, foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_append,
      len, lt_self_iff_false, ↓reduceIte, Nat.sub_self, List.getElem?_cons_zero, Option.getD_some, and_self]
  · intro t u
    simp only [fill, joined_cap_prefix elements _ S l x hx]

theorem opening_suffix_blocks (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (pos : 0 < l) (hl : l < lastIndex S.m) :
    InBlocks (everyOpening elements (hiddenSchedule S.m) S) (suffixDraws elements S l) fun f =>
      (∀ t, (foldCoinsAt (f t) l).samples = t.1 ∧
        (foldCoinsAt (f t) l).query = toQueryCoins (slotCount S l) (alphaCount S l) t.2) ∧
      ∀ t u, openingPrefix l (f t) = openingPrefix l (f u) := by
  have valid : l < levelsAt S.m - 1 := by simpa only [lastIndex, length_schedule] using hl
  have lt : l < (hiddenSchedule S.m).length - 1 := by rw [hiddenSchedule_length]; exact valid
  refine opening_sample_blocks elements S l _ lt _ _ _ ?_ ?_ ?_
  · rw [hidden_level_eq S.m (l + 1) (by omega) (by omega)]
    exact (next_columns S.m l h1 h2 hl).1
  · rw [hidden_level_eq S.m l pos (by omega)]
    exact Deployed.slots_length _
  · rw [hidden_level_eq S.m l pos (by omega)]

end Constructions.FlockTyped
