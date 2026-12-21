import security.Definitions.Protocols.PoUB
import security.Proofs.Causality
import verity.circuits.Query

namespace Verity.PoUB
open Security
variable {W Side Target : Type} {n b : Nat}
  {A : W → Side} {R : W → Bits n} {Z : W → Target}

theorem Requires.traffic (h : Requires A R Z b) : b ≤ n :=
  h.2 n (fun _ r => r) h.1

/-- Cached or locally computable answers give zero new information. -/
theorem Requires.cached (h : Requires A R Z b) (localOnly : A ⟶[∞,0] Z) : b = 0 :=
  Nat.eq_zero_of_le_zero (h.2 0 (fun _ _ => Fin.elim0)
    (fun _ _ eq => localOnly (congrArg Prod.fst eq)))

/-- The answer itself is a sufficient summary. A short receipt alone
    cannot force a larger information bound, however costly to compute. -/
theorem Requires.width {m : Nat} {z : W → Bits m} (h : Requires A R z b) : b ≤ m := by
  obtain ⟨f,eq⟩ := h.1.factor
  apply h.2 m (fun a r => f (a,r))
  intro u v same
  exact (eq u).trans ((congrArg Prod.snd same).trans (eq v).symm)

end Verity.PoUB
