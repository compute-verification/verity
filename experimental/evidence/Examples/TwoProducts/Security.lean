import evidence.Examples.TwoProducts.ArithmeticProofs
import evidence.Examples.TwoProducts.Construction
import evidence.Examples.TwoProducts.ExchangeProofs
import evidence.Examples.TwoProducts.HashedProducts

/-! Count actual Core verdicts in the same one-query experiment as the
    generic hash theorem. No inference from an opening to a wire is needed. -/
set_option autoImplicit false
namespace Demo
open Rounds Verity Verity.Complexity Verity.IdealHash
open Verity.Example.TinyMul.Shared (eight products available)

variable {w : Nat}

theorem multiply_spec (x : Triple) :
    multiply x = fun j => x.1 && (if j then x.2.2 else x.2.1) := by
  funext j
  cases j <;> rfl

theorem correct (x c : Triple) : (challenged x c).1 = multiply x :=
  force_correct two (bits x) (bits c)

theorem hashed_spec (H : Triple → Row → Digest w) (x c : Triple) :
    hashed H x c = (multiply x, H c (challenged x c).2) :=
  Prod.ext (correct x c) rfl

theorem target_eq (x c : Triple) : (challenged x c).2 = products x c := by
  funext j
  cases j
  · exact perturbed 2 (bits x) (bits c) 0
  · exact perturbed 2 (bits x) (bits c) 1

theorem honest_run (H : Triple → Row → Digest w) (x c : Triple) :
    play (protocol H) x c (honest (hashed H)) = some [true] :=
  honest_accepts _ _ _

theorem verdict (H : Triple → Row → Digest w) (x c : Triple) (r : Option (Digest w)) :
    play (protocol H) x c (fun _ _ => r.map encode) = some [true] ↔
      r = some (hash H (products x) c) := by
  rw [protocol, audit, accept_iff, hashed_spec, target_eq]
  rfl

/-- The normalized decision agrees with the live verdict on encoded inputs. -/
theorem agreement (H : Triple → Row → Digest w) (x c : Triple) (d : Digest w) :
    (normalize (protocol H)).decide [pack x, pack c, encode d] = true ↔
      play (protocol H) x c (fun _ _ => some (encode d)) = some [true] := by
  rw [protocol, audit, normalized_iff]
  simpa using (accept_iff (hashed H) x c (some d)).symm

noncomputable def accepted (x : Triple) (query : Triple → Option Row)
    (reply : Triple → Option (Digest w) → Option (Digest w)) : Nat :=
  trials eight (products x) query reply fun H c r =>
    play (protocol H) x c (fun _ _ => r.map encode) = some [true]

theorem accepted_eq (x : Triple) (query : Triple → Option Row)
    (reply : Triple → Option (Digest w) → Option (Digest w)) :
    accepted x query reply = wins eight (products x) query reply := by
  unfold accepted wins
  congr 1
  funext H c r
  exact propext (verdict H x c r)

/-- Fix the other randomness. In 8 N² equally weighted trials the prover
    makes at most one query, from the same ordered source wires when used.
    Above 3/4 + 1/(4N), the pre-query trace admits the joint saving on a
    family of at least seven challenges. N is the number of possible digests. -/
theorem end_to_end {G : Type} {Op : Nat → Type} {eval : ∀ {j}, Op j → Bits j → Bool}
    {g k : Nat} (x : Triple) {τ : Triple → G → Bool} (wire : Bool → G)
    (ask : Triple → Bool) (reply : Triple → Option (Digest w) → Option (Digest w))
    (run : available ⟶[eval, (fun _ => True), g, k] τ) :
    let N := 2^w
    accepted x (request τ wire ask) reply ≤ N * (8 + 6 * (N - 1)) ∨
    ∃ E, 6 < hits eight E ∧ Matches E τ (products x) (fun _ => True) (· ∈ [false,true]) ∧
      ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 2 ≤ g + k ∧
        joint available (products x) ⟶[eval, E, u, b] τ := by
  rw [accepted_eq]
  exact Example.TinyMul.Shared.hashed (Nat.two_pow_pos w) x wire ask reply run

end Demo
