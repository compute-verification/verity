module

public import Proofs.Constructions.FlockTyped.FrontList
public import Proofs.Constructions.FlockTyped.FrontFamily
public import Proofs.Constructions.FlockTyped.MaskedFrontDraws
public import Proofs.Constructions.FlockTyped.MaskedCausal
public import Proofs.Constructions.FlockTyped.MaskedAllRows
import security.Proofs.Finite

/-! The ordinary front bound for either repetition of a masked session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

variable {F Digest : Type} [Field F] [CharP F 2] {S : Constraints}
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (second : Bool) (pads : LinkPoints F S → MaskedCoins F S → Fin (padCount S) → F)
  (tables : List Digest → List (Table S))

/-- The candidate list is fixed by the root, the pad assignment by
the link points and the other repetition's challenges. -/
def SessionFrontError (c : MaskedSessionCoins F S) (m : MaskedSessionResponse Digest F S) : Prop :=
  let k := if second then c.second else c.first
  let u := if second then m.second else m.first
  let h := pads c.points (if second then c.first else c.second)
  let a := cover h u.covered
  FrontListError lagrange skip pinned packing (link S c.points) (tables m.root)
    (a.zerocheck, a.lincheck, a.ringSwitch) k.plain

/-- After removing the pads, every front message is still a function of
the preceding challenges. Charge one ordinary front bound per candidate. -/
theorem masked_front_count (elements : List F) (nodup : elements.Nodup)
    (hm : 13 ≤ S.m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → F) (W O V : Fin 64 → Polynomial F) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (limit : ℕ) (small : ∀ root, (tables root).length ≤ limit)
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (defaultReply : MaskedSessionResponse Digest F S)
    (run : MaskedSessionCoins F S → Option (MaskedSessionResponse Digest F S))
    (read : ∀ c m, run c = some m → (maskedSessionPhase coin bits digest width S).sent defaultReply σ c = m) :
    let cs := everyMaskedSession elements S
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionFrontError lagrange skip pinned packing second pads tables c m) *
      (frontCoinDraws elements S).length ≤ cs.length * (limit * frontBound S elements.length) := by
  intro cs
  let ts := frontCoinDraws elements S
  let bad := fun c => ∃ m, run c = some m ∧
    SessionFrontError lagrange skip pinned packing second pads tables c m
  suffices split : InBlocks cs ts (fun f => (∀ t ∈ ts, f t ∈ cs) →
      hits ts (fun t => bad (f t)) ≤ limit * frontBound S elements.length) from
    split.count bad _ fun _ few => few
  refine masked_repetition_blocks elements S (masked_front_blocks elements S) second ?_
  rintro f pts other ⟨oc, pair, inner, draws⟩ mem
  dsimp only at draws
  by_cases support : ∃ t, t ∈ ts
  case neg =>
    rw [hits.zero _ fun t ht _ => support ⟨t, ht⟩]
    exact Nat.zero_le _
  obtain ⟨base, hb⟩ := support
  let sent := fun t => (maskedSessionPhase coin bits digest width S).sent defaultReply σ (f t)
  let u := fun t => if second then (sent t).second else (sent t).first
  let h := pads (f base).points (if second then (f base).first else (f base).second)
  let reply := fun t =>
    let a := cover h (u t).covered
    (a.zerocheck, a.lincheck, a.ringSwitch)
  have fit (t) : (f t).Fit := by
    have fb := fit_maskedSession (mem base hb)
    have eq := other t base
    have same := draws t
    have prior := draws base
    cases second
    · have first := fb.1
      change (f base).first = _ at prior
      rw [prior] at first
      exact ⟨(congrArg MaskedCoins.Fit same).mpr first, (congrArg MaskedCoins.Fit eq).mpr fb.2⟩
    · have last := fb.2
      change (f base).second = _ at prior
      rw [prior] at last
      exact ⟨(congrArg MaskedCoins.Fit eq).mpr fb.1, (congrArg MaskedCoins.Fit same).mpr last⟩
  have order := fun t v => masked_sent_order coin bits digest width σ defaultReply
    (f t) (f v) (fit t) (fit v) (pts t v)
  have causal (t v) : (frontPhase coin bits S).Follows
      (frontChallenges t) (frontChallenges v) (reply t) (reply v) := by
    have follows : (maskedRepetitionPhase coin bits digest width S).Follows
        (if second then (f t).second else (f t).first)
        (if second then (f v).second else (f v).first) (u t) (u v) := by
      cases second
      · exact (order t v).2.1
      · exact (order t v).2.2 (other t v)
    rw [draws t, draws v] at follows
    simp only [maskedRepetitionPhase, Phase.Follows, true_implies] at follows
    exact front_map_follows coin bits (fun s x => x + h s.index) (u t).covered (u v).covered
      (c := frontChallenges t) (c' := frontChallenges v) follows.2.1
  refine (hits.mono _ ?_).trans ((front_list_bound lagrange skip pinned packing elements nodup hm
    none indep d W O V P facts (link S (f base).points) (tables (sent base).root)
    (FrontMoves.ofReplies reply) (FrontMoves.ofReplies_causal reply coin bits causal)).trans (Nat.mul_le_mul_right _ (small _)))
  rintro t ⟨m, parsed, err⟩
  rw [← read _ _ parsed] at err
  have root : (sent t).root = (sent base).root := (order t base).1
  change SessionFrontError _ _ _ _ _ _ _ _ (sent t) at err
  unfold SessionFrontError at err
  rw [pts t base, other t base, root, draws t] at err
  refine ⟨oc, ?_⟩
  rw [← FrontMoves.ofReplies_response reply coin bits causal t]
  exact err

end Constructions.FlockTyped
