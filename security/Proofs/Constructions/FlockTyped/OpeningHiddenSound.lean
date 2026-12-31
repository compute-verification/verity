module

public import Proofs.Constructions.FlockTyped.OpeningHiddenLaw
public import Proofs.Constructions.FlockTyped.Counts.Plane
public import Proofs.Constructions.FlockTyped.MaskedStrategy
import security.Proofs.Finite

/-! A false sum at level zero survives the hand-over on at most one
pair per element of the opening field. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- Even if the prover chooses the blinded claim and padding after
seeing both challenges, its two sums were already fixed. For a false
lane claim, at most one pair per field element can pass the hand-over
and give the correct sum of the blinded word. -/
theorem hits_handOver {F : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]
    (xs : List (Wide F)) (nd : xs.Nodup) (f : Front F) (u v : ℕ → Wide F)
    (claim e₀ e₁ : Wide F) (off : claim ≠ f.inner) :
    hits (Transfer.pairs xs xs) (fun p =>
      ∃ h : HandOver F F, h.e0 = e₀ ∧ h.e1 = e₁ ∧ Hold (handOver claim h p) ∧
        h.blinded = ({ f with word := fun y => f.word y + u y * p.1 + v y * p.2 } : Front F).inner)
      ≤ xs.length := by
  refine (hits.mono _ ?_).trans (hits_plane xs nd claim f.inner e₀ e₁
    ({ f with word := u } : Front F).inner ({ f with word := v } : Front F).inner off)
  rintro p ⟨h, rfl, rfl, eqs, truth⟩
  rw [← inner_word_add, ← truth]
  let lhs := claim + h.e0 * p.1 + h.e1 * p.2
  have a : lhs.c0 = 0 + h.blinded.c0 := eqs _ (.head _)
  have b : lhs.c1 = 0 + h.blinded.c1 := eqs _ (.tail _ (.head _))
  rw [zero_add] at a b
  exact congrArg₂ Wide.mk a b

/-- Vary the pair, holding the other opening challenges fixed. Removing
fixed pads preserves the order of the lane claim and the two sums. -/
theorem handOver_fixed {F Digest : Type} [Field F] [Extension F] {S : Constraints}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (c : OpeningCoins F) (p q : Wide F × Wide F) (m n : MaskedMessages Digest F F S)
    (sm : m.opening.Shaped S.m) (sn : n.opening.Shaped S.m)
    (order : (hiddenOpeningPhase coin bits digest width S.m).Follows ⟨c, p⟩ ⟨c, q⟩ m.opening n.opening)
    (h : Fin (padCount S) → F) (T : F) :
    let a := (cover h m).opening
    let b := (cover h n).opening
    laneClaim T a c = laneClaim T b c ∧ a.handOver.e0 = b.handOver.e0 ∧ a.handOver.e1 = b.handOver.e1 := by
  simp only [hiddenOpeningPhase, Phase.Follows, lanesPhase, Phase.rounds, true_implies, true_and, and_true] at order
  obtain ⟨value, first, lanes, pair, _⟩ := order
  obtain ⟨e₀, e₁⟩ := Prod.mk.inj pair
  have eq := congrArg List.ofFn (funext lanes)
  rw [(ofFn_getD_eq _ _ _).mpr sm.1, (ofFn_getD_eq _ _ _).mpr sn.1] at eq
  simp only [laneClaim, cover, MaskedMessages.over, HiddenResponse.over, value, first, eq, e₀, e₁, and_self]

/-- Compare every possible continuation with one reference response
at the same earlier challenges. This includes any choice of the inner
messages after the pair, with the pads fixed before it. -/
theorem hits_hidden_pair {F Digest : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]
    {S : Constraints} (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (xs : List (Wide F)) (nd : xs.Nodup) (f : Front F) (u v : ℕ → Wide F)
    (c : OpeningCoins F) (q : Wide F × Wide F) (n : MaskedMessages Digest F F S)
    (sn : n.opening.Shaped S.m) (h : Fin (padCount S) → F) (T : F) :
    hits (Transfer.pairs xs xs) (fun p =>
      ∃ m : MaskedMessages Digest F F S,
        let r := (cover h m).opening
        let claim := laneClaim T r c
        m.opening.Shaped S.m ∧
        (hiddenOpeningPhase coin bits digest width S.m).Follows ⟨c, p⟩ ⟨c, q⟩ m.opening n.opening ∧
        claim ≠ f.inner ∧ Hold (handOver claim r.handOver p) ∧
        r.handOver.blinded = ({ f with word := fun y => f.word y + u y * p.1 + v y * p.2 } : Front F).inner)
      ≤ xs.length := by
  let r := (cover h n).opening
  by_cases same : laneClaim T r c = f.inner
  · rw [hits.zero _ ?_]
    · exact Nat.zero_le _
    rintro p _ ⟨m, sm, order, off, _⟩
    exact off ((handOver_fixed coin bits digest width c p q m n sm sn order h T).1.trans same)
  refine (hits.mono _ ?_).trans (hits_handOver xs nd f u v _ r.handOver.e0 r.handOver.e1 same)
  rintro p ⟨m, sm, order, _, held, truth⟩
  obtain ⟨eq, e₀, e₁⟩ := handOver_fixed coin bits digest width c p q m n sm sn order h T
  exact ⟨(cover h m).opening.handOver, e₀, e₁, eq ▸ held, truth⟩

end Constructions.FlockTyped
