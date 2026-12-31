module

public import Proofs.Constructions.FlockTyped.OpeningSuffixOrder
public import Proofs.Constructions.FlockTyped.OpeningHiddenStep

/-! The actual claim of an ordinary intermediate fold. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- At a fixed lane prefix, the cap and lane messages are fixed and
the verifier's next claim uses the two causal answers of the sampling
bound. Later messages and all queried rows may still vary. -/
theorem suffix_level_order {X F Digest : Type} [Field F] [CharP F 2] [Extension F]
    (ref : X) (pack : Word → F) (low : F → ℕ) (lv : Level) (s : Carried F F)
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width m l n : ℕ)
    (c : X → FoldCoins F) (f : X → Fold Digest F)
    (z w : X → Fin n → F) (β γ : X → F)
    (fit : ∀ x, FoldFits m l (c x))
    (shape : ∀ x, lanesAt m l - 1 ≤ (f x).rounds.length ∧ (f x).samples.length = 2)
    (drawn : ∀ x, (c x).samples = [(List.ofFn (z x), β x), (List.ofFn (w x), γ x)])
    (same : ∀ x y, (c x).rounds = (c y).rounds)
    (order : ∀ x y, (foldPhase coin bits digest width m l).Follows (c x) (c y) (f x) (f y)) :
    let rs := (c ref).rounds
    let A := (lanes s.claim (f ref).rounds rs).1
    ∃ (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F), ∀ x,
      (f x).cap = (f ref).cap ∧ (f x).rounds = (f ref).rounds ∧
      ∀ o : Queried Digest, (level pack low l lv (f x) (c x) o s).1.claim.1 =
        sampledClaim A Y₀ Y₁ (c x).samples +
          Wide.lift (A := F) (enforced pack rs (c x).query.alpha o.rows) * (c x).query.batch := by
  intro rs A
  have cut := fun x y => (fold_cut coin bits digest width (order x y) (fit x) (fit y)
    (shape x) (shape y)).2 (same x y)
  let value := fun x i => ((f x).samples.getD i (0, s.claim.2)).1
  let prev := fun x => (z x, β x, w x)
  have first : Function.FactorsThrough (fun x => value x 0) z := by
    intro x y eq
    have h := (cut x y).2 0 (by decide) ([], 0) (0, s.claim.2)
    rw [drawn x, drawn y, eq] at h
    exact congrArg Prod.fst (h rfl rfl)
  have second : Function.FactorsThrough (fun x => value x 1) prev := by
    intro x y eq
    simp only [prev, Prod.mk.injEq] at eq
    have h := (cut x y).2 1 (by decide) ([], 0) (0, s.claim.2)
    rw [drawn x, drawn y, eq.1, eq.2.1, eq.2.2] at h
    exact congrArg Prod.fst (h rfl rfl)
  refine ⟨Function.extend z (fun x => value x 0) (fun _ => 0),
    fun p r q => Function.extend prev (fun x => value x 1) (fun _ => 0) (p, r, q), ?_⟩
  intro x
  refine ⟨fold_cap_order coin bits digest width m l _ _ _ _ (fit x).1 (same x ref) (order x ref),
    (cut x ref).1, ?_⟩
  intro o
  obtain ⟨a, b, sent⟩ := List.length_eq_two.mp (shape x).2
  rw [drawn x, sampledClaim_pair, first.extend_apply (fun _ => 0) x]
  have eq := second.extend_apply (fun _ => 0) x
  simp only [prev] at eq
  rw [eq]
  simp only [level, sent, drawn, List.zip_cons_cons, List.zip_nil_left, List.foldl_cons,
    List.foldl_nil, query, join, (cut x ref).1, same x ref, value, A, rs]
  rfl

end Constructions.FlockTyped
