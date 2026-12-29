import evidence.Examples.TwoProducts.IdealHash
import evidence.Examples.TwoProducts.TinyMulBounds

/-! One digest of both products, over eight equiprobable challenges.
    The trace describes the computation through the query inputs. -/
set_option autoImplicit false
namespace Verity.Example.TinyMul.Shared
open Complexity IdealHash

/-- For n possible digests, divide by 8 n². The threshold is 3/4 + 1/(4n). -/
theorem hashed {Op : Nat → Type} {eval : ∀ {j}, Op j → Bits j → Bool}
    {G : Type} {g k n : Nat} (hn : 0 < n) (x : Triple)
    {τ : Triple → G → Bool} (wire : Bool → G) (ask : Triple → Bool)
    (reply : Triple → Option (Fin n) → Option (Fin n))
    (run : available ⟶[eval, (fun _ => True), g, k] τ) :
    wins eight (products x) (request τ wire ask) reply ≤ n * (8 + 6 * (n - 1)) ∨
    ∃ E, 6 < hits eight E ∧ Matches E τ (products x) (fun _ => True) (· ∈ [false,true]) ∧
      ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + 2 ≤ g + k ∧
        joint available (products x) ⟶[eval, E, u, b] τ := by
  apply transfer hn eight (products x) τ wire ask reply (· ∈ [false,true]) 6
  obtain ⟨msg, cost⟩ := run
  exact fun _ loc => two loc ⟨msg, cost.restrict (fun _ _ => trivial)⟩

end Verity.Example.TinyMul.Shared
