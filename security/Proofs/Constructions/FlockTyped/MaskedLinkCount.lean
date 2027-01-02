module
public import Proofs.Constructions.FlockTyped.MaskedStrategy

public import Proofs.Constructions.FlockTyped.LinkSound
public import Proofs.Constructions.FlockTyped.MaskedAllRows
public import Proofs.Constructions.FlockTyped.Counts.Partition
import security.Proofs.Finite

/-! The root precedes the link challenges in a masked session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-- Hold both repetitions fixed and vary just the link points. The
prover can stop selectively, but every parsed reply has the same root. -/
theorem masked_link_count {F Digest : Type} [Field F] [CharP F 2] [Extension F] {S : Constraints}
    (elements : List F) (nodup : elements.Nodup)
    (tables : List Digest → List (Table S)) (limit : ℕ) (small : ∀ root, (tables root).length ≤ limit)
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F S)
    (run : MaskedSessionCoins F S → Option (MaskedSessionResponse Digest F S))
    (read : ∀ c m, run c = some m → (maskedSessionPhase coin bits digest width S).sent d σ c = m) :
    let cs := everyMaskedSession elements S
    let points := draws (draws elements (24 + S.blocksLog)) 2
    let cost := ((24 + S.blocksLog) * elements.length ^ (23 + S.blocksLog)) ^ 2
    hits cs (fun c => ∃ m, run c = some m ∧ LinkAny S (tables m.root) (link S c.points)) *
      points.length ≤ cs.length * (limit * cost) := by
  intro cs points cost
  let reps := maskedDraws elements S
  have blocks : InBlocks cs points fun f => ∀ p, (f p).points = p ∧ (f p).Fit := by
    have eq : cs = points.flatMap fun p => (Transfer.pairs reps reps).map fun y =>
        (⟨p, y.1, y.2⟩ : MaskedSessionCoins F S) := by
      simp only [cs, points, reps, everyMaskedSession, Transfer.pairs, List.map_flatMap, List.map_map,
        Function.comp_def]
    rw [eq]
    refine InBlocks.swap ?_
    intro y hy p
    simp only [Transfer.pairs, List.mem_flatMap, List.mem_map] at hy
    obtain ⟨a, ha, b, hb, rfl⟩ := hy
    exact ⟨rfl, fit_maskedDraws ha, fit_maskedDraws hb⟩
  refine blocks.count _ _ ?_
  intro f fixed _
  let root := ((maskedSessionPhase coin bits digest width S).sent d σ (f 0)).root
  have each := link_sound elements nodup S
  have count := hits.union points (tables root)
    (fun z p => RegionsFail S z ∧ ∀ i, (link S p i).Holds z) (fun _ => cost) (by
      intro z _
      by_cases fail : RegionsFail S z
      · exact (hits.mono _ fun _ h => h.2).trans (each z fail)
      · exact (hits.zero _ fun _ _ h => fail h.1).le.trans (Nat.zero_le _))
  rw [List.map_const', List.sum_replicate, smul_eq_mul] at count
  refine (hits.mono _ ?_).trans (count.trans (Nat.mul_le_mul_right _ (small root)))
  rintro p ⟨m, parsed, bad⟩
  have same : m.root = root := by
    rw [← read _ _ parsed]
    exact masked_root_fixed coin bits digest width σ d _ _ (fixed p).2 (fixed 0).2
  rwa [same, (fixed p).1] at bad

end Constructions.FlockTyped
