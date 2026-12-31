module

public import Flock.Piop
public import constructions.FlockTyped.Opening
public import constructions.FlockTyped.Zerocheck

/-! The executable field parameters used by the deployed verifier, the plain
example and the proofs of their arithmetic laws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256)

instance inverse : Inv F128 := ⟨F128.inv⟩

/-- K = F[u]/(u² + u + x⁻¹), the deployed `F256`. -/
instance extension : Extension F128 := ⟨F256.xinv⟩

/-- The skip weights: the deployed `skipWeights`. -/
def lagrange (z : F128) (s : Fin 64) : F128 := (_root_.Flock.skipWeights z)[s.val]!

/-- **The deployed skip domain**: its 64 output nodes, and the two rows the verifier reads at z. -/
def skip : SkipDomain F128 where
  nodes i := _root_.Flock.nodesL[i.val]!
  vanishing z i := (_root_.Flock.combWeights z)[i.val]!
  other z i := (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z)[i.val]!

/-- The deployed seven fixed coordinates. -/
def pinned (i : Fin 7) : F128 := _root_.Flock.pinned[i.val]!

/-- The domain's q-th point, as the deployed `whats` reads it: q's low 64 bits. -/
def omega (q : Nat) : F128 := ⟨q.toUInt64, 0⟩

/-- The position a query coin reads: its low word. -/
def low (c : F128) : Nat := c.lo.toNat

end Constructions.FlockTyped.Deployed
