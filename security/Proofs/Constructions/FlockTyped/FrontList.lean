module

public import Proofs.Constructions.FlockTyped.FrontFamily
import security.Proofs.Finite

/-! Count false front claims for any list fixed before the front challenges. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {F : Type} [Field F] [CharP F 2] {S : Constraints}
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)

/-- Some candidate survives all three checks although at least one
product, pin or link claim fails on that candidate. -/
def FrontListError (links : Fin (2 * S.regions.length) → Claim F F S) (tables : List (Table S))
    (r : ZerocheckResponse F S × LincheckResponse F S × RingSwitchResponse F S)
    (c : RepetitionCoins F S) : Prop :=
  let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) r.1 r.2.1 r.2.2 c
  ∃ z ∈ tables, FalseIn S z links ∧ Hold f.2.1 ∧ f.2.2.Holds ∧ f.1.Holds packing.pack z

theorem front_list_bound (elements : List F) (nodup : elements.Nodup)
    (hm : 13 ≤ S.m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (links : Fin (2 * S.regions.length) → Claim F F S)
    (tables : List (Table S)) (oc : OpeningCoins F)
    (coin : Codec F) (bits : ℕ)
    (reply : FrontDraw F S → ZerocheckResponse F S × LincheckResponse F S × RingSwitchResponse F S)
    (order : ∀ t u, (frontPhase coin bits S).Follows
      (frontChallenges t) (frontChallenges u) (reply t) (reply u)) :
    hits (frontCoinDraws elements S) (fun t => FrontListError lagrange skip pinned packing links tables
      (reply t) (frontCoins oc t)) ≤ tables.length * frontBound S elements.length := by
  let moves := FrontMoves.ofReplies reply
  let op : OpeningResponse Unit F := ⟨0, (⟨0, 0⟩, ⟨0, 0⟩), [], [], []⟩
  let event := fun z t => FrontEvent lagrange skip pinned packing S z links
    (moves.response op t) (frontCoins oc t)
  have count := hits.union (frontCoinDraws elements S) tables event (fun _ => frontBound S elements.length)
    fun z _ => front_count elements nodup lagrange skip pinned packing S z links moves hm none indep
      d W O V P facts (FrontMoves.ofReplies_causal reply coin bits order) op oc
  rw [List.map_const', List.sum_replicate, smul_eq_mul] at count
  refine (hits.mono _ ?_).trans count
  intro t bad
  rw [FrontMoves.ofReplies_response reply coin bits order op t] at bad
  obtain ⟨z, mem, failed, held⟩ := bad
  exact ⟨z, mem, front_cover lagrange skip pinned packing facts S z links
    (moves.response op t) (frontCoins oc t) failed held⟩

end Constructions.FlockTyped
