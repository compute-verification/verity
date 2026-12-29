/-! Flock's zerocheck, over the coins E and the sent numbers A of `Lincheck.lean`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A R : Type} [Add A] [HMul A E A] {n m : Nat}

/-- The zerocheck's point on address bits 6 to m - 1: seven fixed coordinates, then coins. -/
def outerPoint (pinned : Fin 7 → E) (coins : Fin (m - 13) → E) : Fin (m - 6) → E :=
  fun i => if h : i.val < 7 then pinned ⟨i.val, h⟩ else coins ⟨i.val - 7, by omega⟩

/-- The skip round: a·b + c vanishes on the 64 skip nodes, so its values and c's at 64 other nodes give a·b at z. -/
def skipRound (dot : (Fin 64 → E) → (Fin 64 → A) → A) (vanishing other : Fin 64 → E) (ab c : Fin 64 → A) : A :=
  dot vanishing (fun i => ab i + c i) + dot other c

/-- One round at coordinate x: g holds the round polynomial, without its equality factor, at 1 and at infinity.
Its value at 0 follows from the claim, and the next claim is its value at r. -/
def zerocheckRound [Add E] [Mul E] [OfNat E 1] [Inv E] (x : E) (claim : A) (g : A × A) (r : E) : A :=
  let g₀ := (claim + g.1 * x) * (1 + x)⁻¹
  g₀ * (1 + r) + g.1 * r + g.2 * (r * (1 + r))

def zerocheckRounds [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin n → E) (claim : A) (g : Fin n → A × A) (r : Fin n → E) : A :=
  Fin.foldl n (fun claim i => zerocheckRound (x i) claim (g i) (r i)) claim

/-- What the zerocheck leaves to check of the witness: a and b at the coins (z, ρ), c at (z, outer). -/
structure Evaluations (E A : Type) (k : Nat) where
  z : E
  ρ : Fin k → E
  outer : Fin k → E
  a : A
  b : A
  c : A

/-- The zerocheck on its messages ab, c, g, a, b and its coins `coins`, z, ρ. `product` multiplies the two last
messages, and `equal` refuses two different numbers or records that they must agree. -/
def zerocheck [Add E] [Mul E] [OfNat E 1] [Inv E] {M : Type → Type} [Functor M]
    (dot : (Fin 64 → E) → (Fin 64 → A) → A) (product : A → A → A) (equal : A → A → M R)
    (pinned : Fin 7 → E) (vanishing other : E → Fin 64 → E)
    (coins : Fin (m - 13) → E) (ab c : Fin 64 → A) (z : E) (g : Fin (m - 6) → A × A) (ρ : Fin (m - 6) → E) (a b : A) :
    M (Evaluations E A (m - 6) × R) :=
  let outer := outerPoint pinned coins
  let claim := zerocheckRounds outer (skipRound dot (vanishing z) (other z) ab c) g ρ
  (fun held => (⟨z, ρ, outer, a, b, dot (other z) c⟩, held)) <$> equal claim (product a b)

theorem zerocheckRounds_succ [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin (n + 1) → E) (claim : A) (g : Fin (n + 1) → A × A) (r : Fin (n + 1) → E) :
    zerocheckRounds x claim g r =
      zerocheckRounds (fun i => x i.succ) (zerocheckRound (x 0) claim (g 0) (r 0))
        (fun i => g i.succ) (fun i => r i.succ) :=
  Fin.foldl_succ ..

end Constructions.FlockTyped
