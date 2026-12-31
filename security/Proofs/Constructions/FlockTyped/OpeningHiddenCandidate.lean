module

public import Proofs.Constructions.FlockTyped.OpeningHiddenDecode
public import Proofs.Constructions.FlockTyped.OpeningHiddenFold

/-! Read a padded candidate as an ordinary front and two masking words. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

variable {k cols t : ℕ}

/-- The extra lane in a padded candidate, at the verifier's field. -/
noncomputable def extraWord (padding : F128)
    (M : Fin (2 ^ k + 2) → Fin (2 ^ cols + t) → FlockLevel3.GF128) (i : Fin 2) (x : ℕ) : Wide F128 :=
  if hx : x < 2 ^ cols then
    Wide.ofE (read.symm (padMsgAt (fOf padding) (M (Fin.natAdd (2 ^ k) i)) ⟨x, hx⟩))
  else 0

theorem padFold_toK (W : Front F128) (padding : F128)
    (M : Fin (2 ^ k + 2) → Fin (2 ^ cols + t) → FlockLevel3.GF128)
    (coins : List (Wide F128)) (hk : coins.length = k) (pair : Wide F128 × Wide F128) (x : ℕ) (hx : x < 2 ^ cols) :
    let g := foldedAt W coins (tableOf (padWit (fOf padding) M))
    toK (g.word x + extraWord padding M 0 x * pair.1 + extraWord padding M 1 x * pair.2) =
      padFold execArith (fOf padding) (coins.map toK) ![toK pair.1, toK pair.2] M x := by
  intro g
  have first : toK (g.word x) = foldMsg execArith (coins.map toK) (padWit (fOf padding) M) x := by
    unfold g
    rw [folded_toK, foldMsg_eq execArith (coins.map toK) (by rw [List.length_map, hk])
      (padWit (fOf padding) M) ⟨x, hx⟩, hk, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun ℓ _ => ?_
    have val : fOf (tableOf (padWit (fOf padding) M) (ℓ.val + 2 ^ k * x)) = padWit (fOf padding) M ℓ ⟨x, hx⟩ := by
      rw [tableOf, flat_add_mul (padWit (fOf padding) M) ℓ ⟨x, hx⟩]
      exact read.apply_symm_apply _
    rw [val]
    rfl
  have ext (i : Fin 2) : toK (extraWord padding M i x) =
      execArith.embed (padMsgAt (fOf padding) (M (Fin.natAdd (2 ^ k) i)) ⟨x, hx⟩) := by
    rw [extraWord, dite_eq_left hx, toK_ofE]
    exact congrArg FlockLevel3.embed (read.apply_symm_apply _)
  rw [map_add, map_add, first, map_mul, map_mul, ext, ext, padFold, Fin.sum_univ_two,
    dite_eq_left hx, dite_eq_left hx, add_assoc, mul_comm _ (toK pair.1), mul_comm _ (toK pair.2)]
  rfl

/-- A decoded next table has exactly the blinded inner product used in
the first-fold count, even if the table differs outside the level. -/
theorem padFold_inner (W : Front F128) (padding : F128)
    (M : Fin (2 ^ k + 2) → Fin (2 ^ cols + t) → FlockLevel3.GF128)
    (coins : List (Wide F128)) (hk : coins.length = k) (pos : 0 < k)
    (size : W.size = 2 ^ k * 2 ^ cols) (pair : Wide F128 × Wide F128) (u : ℕ → F128)
    (decoded : ∀ x < 2 ^ cols, toK (unsplit u x) =
      padFold execArith (fOf padding) (coins.map toK) ![toK pair.1, toK pair.2] M x) :
    let g := halveAll coins (W.withTable (tableOf (padWit (fOf padding) M)))
    ((W.rounds true coins).1.withTable u).inner =
      ({ g with word := fun x => g.word x + extraWord padding M 0 x * pair.1 +
        extraWord padding M 1 x * pair.2 } : Front F128).inner := by
  intro g
  have ne : coins ≠ [] := by intro eq; simp [eq] at hk; omega
  have hs : (halveAll coins W).size = 2 ^ cols := by
    rw [halveAll_size, hk, size, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
  have gs : g.size = (halveAll coins W).size := by unfold g; rw [halveAll_size, halveAll_size]; rfl
  have gw : g.weight = (halveAll coins W).weight := by
    unfold g
    rw [← (rounds_halves coins _).1, ← (rounds_halves coins W).1, rounds_weight, rounds_weight]
    rfl
  have split : splitOf (unsplit u) = u := by
    funext x
    unfold splitOf unsplit
    split <;> simp only <;> congr 1 <;> omega
  rw [(rounds_halves coins W).2 ne, ← split]
  change ({ halveAll coins W with word := unsplit u } : Front F128).split.inner = _
  rw [split_inner, inner_eq, inner_eq]
  simp only [gs, gw, hs]
  refine Finset.sum_congr rfl fun x hx => ?_
  have eq := padFold_toK W padding M coins hk pair x (Finset.mem_range.mp hx)
  simp only [foldedAt, (rounds_halves coins _).1] at eq
  exact congrArg (· * (halveAll coins W).weight x)
    (toK_injective ((decoded x (Finset.mem_range.mp hx)).trans eq.symm))

end Constructions.FlockTyped.Deployed
