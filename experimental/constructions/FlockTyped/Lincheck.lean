/-! Flock's lincheck. E holds the coins and the public weights, A the numbers the prover sends: E itself in the
clear, affine forms in the pads when they are masked. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A R : Type} [Add A] [HMul A E A] [HAdd A E A] {n k : Nat}

/-- The two claims A·z = a and B·z = b, and that the pinned column is 1, as one claim. -/
def batch (a b : A) (α β : E) : A := a * α + b + β

/-- One round: q holds the round polynomial at 1 and at infinity, and the next claim is its value at r. -/
def lincheckRound [Mul E] (claim : A) (q : A × A) (r : E) : A :=
  let e₀ := claim + q.1
  let e₁ := e₀ + q.1 + q.2
  q.2 * (r * r) + e₁ * r + e₀

def lincheckRounds [Mul E] (claim : A) (q : Fin n → A × A) (r : Fin n → E) : A :=
  Fin.foldl n (fun claim i => lincheckRound claim (q i) (r i)) claim

/-- A claimed value of the witness: its weights on the first six address bits, and its point on the others. -/
structure Claim (E A : Type) (k : Nat) where
  value : A
  skip : Fin 64 → E
  point : Fin k → E

/-- The rounds bind the highest bit first, so their coins are reversed. The bits above them keep ρ. -/
def lincheckPoint (r : Fin n → E) (ρ : Fin k → E) : Fin k → E :=
  fun i => if h : i.val < n then r ⟨n - 1 - i.val, by omega⟩ else ρ i

/-- The lincheck on its messages q, u and its coins α, β, r, s. `circuit α β r` is the circuit's combined columns
folded at r, and `equal` refuses two different numbers or records that they must agree. -/
def lincheck [Mul E] {M : Type → Type} [Functor M]
    (dot : (Fin 64 → E) → (Fin 64 → A) → A) (equal : A → A → M R)
    (circuit : E → E → (Fin n → E) → Fin 64 → E) (skipWeights : E → Fin 64 → E)
    (a b : A) (ρ : Fin k → E) (α β : E) (q : Fin n → A × A) (r : Fin n → E) (u : Fin 64 → A) (s : E) :
    M (Claim E A k × R) :=
  let claim := lincheckRounds (batch a b α β) q r
  (fun held => (⟨dot (skipWeights s) u, skipWeights s, lincheckPoint r ρ⟩, held)) <$>
    equal (dot (circuit α β r) u) claim

omit [HAdd A E A] in
theorem lincheckRounds_succ [Mul E] (claim : A) (q : Fin (n + 1) → A × A) (r : Fin (n + 1) → E) :
    lincheckRounds claim q r =
      lincheckRounds (lincheckRound claim (q 0) (r 0)) (fun i => q i.succ) (fun i => r i.succ) :=
  Fin.foldl_succ ..

end Constructions.FlockTyped
