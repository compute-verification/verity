module

public import Proofs.Constructions.FlockTyped.FrontCount
public import constructions.FlockTyped.PlainFront
public import constructions.FlockTyped.LincheckFold
import security.Proofs.Finite

/-! Count false front claims for any list fixed before the front challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] {S : Constraints}
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)

/-- Some candidate survives all three checks although at least one
product, pin or link claim fails on that candidate. -/
def FrontListError (links : Fin (2 * S.regions.length) → Claim F F S) (tables : List (Table S))
    (r : ZerocheckResponse F S × LincheckResponse F S × RingSwitchResponse F S)
    (c : RepetitionCoins F S) : Prop :=
  let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) r.1 r.2.1 r.2.2 c
  ∃ z ∈ tables, FalseIn S z links ∧ Hold f.2.1 ∧ f.2.2.Holds ∧ f.1.Holds packing.pack z

variable (elements : List F) (nodup : elements.Nodup)
    (hm : 13 ≤ S.m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (links : Fin (2 * S.regions.length) → Claim F F S)
    (tables : List (Table S))
    (moves : FrontMoves F S) (causal : moves.Causal)

include nodup hm none indep P facts causal

/-- Count a draw if *any* continuation could make a false candidate pass.
The list must be fixed before the first challenge. -/
theorem front_list_bound :
    hits (frontCoinDraws elements S) (fun t => ∃ oc, FrontListError lagrange skip pinned packing links tables
      (moves.response t) (frontCoins oc t)) ≤ tables.length * frontBound S elements.length := by
  let event := fun z t => FrontEvent lagrange skip pinned packing S z links
    (moves.response t) (frontChallenges t)
  have count := hits.union (frontCoinDraws elements S) tables event (fun _ => frontBound S elements.length)
    fun z _ => front_count elements nodup lagrange skip pinned packing S z links moves hm none indep
      d W O V P facts causal
  rw [List.map_const', List.sum_replicate, smul_eq_mul] at count
  refine (hits.mono _ ?_).trans count
  rintro t ⟨oc, z, mem, failed, held⟩
  exact ⟨z, mem, front_cover lagrange skip pinned packing facts S z links
    (moves.response t).1 (moves.response t).2.1 (moves.response t).2.2 (frontCoins oc t) failed held⟩

/-- Soundness of the verifier's arithmetic program up to the batched
claim, for any causal replies and arbitrary subsequent challenges.
Authentication and list recovery only have to supply the candidates. -/
theorem Plain.verifyFront_sound :
    hits (frontCoinDraws elements S) (fun t => ∃ oc,
      let (zr, lr, sr) := moves.response t
      let (batch, checks, product) := verifyFront lagrange skip pinned packing S (fun i => (links i).lift)
        zr lr sr (frontCoins oc t) (Linear.verifierRow S lagrange) (basisTable packing S)
      ∃ z ∈ tables, FalseIn S z links ∧ Hold checks ∧ product.1 = product.2 ∧ batch.Holds packing.pack z) ≤
        tables.length * frontBound S elements.length := by
  refine (hits.mono _ ?_).trans (front_list_bound lagrange skip pinned packing elements nodup hm none indep
    d W O V P facts links tables moves causal)
  rintro t ⟨oc, err⟩
  refine ⟨oc, ?_⟩
  have h := front_eq lagrange skip pinned packing S (fun i => (links i).lift)
    (moves.response t).1 (moves.response t).2.1 (moves.response t).2.2 (frontCoins oc t)
    (foldedRow lagrange S) (basisTable packing S)
  dsimp only at h
  simp only [Linear.verifierRow_eq, h] at err
  exact err

end Constructions.FlockTyped
