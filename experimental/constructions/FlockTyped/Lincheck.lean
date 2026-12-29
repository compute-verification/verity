/-! Flock's lincheck. A circuit table c and a witness table z, of 64·2^n entries each, have the claimed inner
product Σ c·z. Each round halves both tables at a coin, and the prover sends two numbers that move the claim
to the halves. After n rounds the claim is about 64 entries, and the prover sends the 64 entries of z.
Coins and the circuit are in E; the verifier holds what the prover sends in A, which is E in the clear and an affine
form in the pads when masked. No theorem here needs the field's laws. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A : Type} [Add E] [Mul E] [Zero E] [Add A] [HMul A E A] [Zero A] {n : Nat}

def sum (h : Nat) (f : Nat → E) : E := (List.range h).foldr (fun i s => f i + s) 0

/-- Fold the top bit of a table of 2h entries at the coin r. -/
def halve (h : Nat) (r : E) (v : Nat → E) : Nat → E := fun i => v i + r * (v (i + h) + v i)

/-- A table of 64·2^n entries, folded at n coins, the top bit first. -/
def fold : (n : Nat) → (Fin n → E) → (Nat → E) → Nat → E
  | 0, _, v => v
  | n + 1, r, v => fold n (fun i => r i.succ) (halve (64 * 2 ^ n) (r 0) v)

/-- A round's message on tables of 2h entries: the round polynomial at 1 and at infinity. -/
def message (h : Nat) (c z : Nat → E) : E × E :=
  (sum h fun i => c (i + h) * z (i + h), sum h fun i => (c i + c (i + h)) * (z i + z (i + h)))

def messages : (n : Nat) → (Fin n → E) → (Nat → E) → (Nat → E) → Fin n → E × E
  | 0, _, _, _ => Fin.elim0
  | n + 1, r, c, z => Fin.cases (message (64 * 2 ^ n) c z)
      (messages n (fun i => r i.succ) (halve (64 * 2 ^ n) (r 0) c) (halve (64 * 2 ^ n) (r 0) z))

/-- A row of 64 against the first 64 entries of a table. -/
def dot (u : Fin 64 → A) (v : Nat → E) : A := (List.finRange 64).foldr (fun s acc => u s * v s.val + acc) 0

/-- **The lincheck.** Its useful value is the folded claim and the folded witness; its response is the round
messages and the folded witness's 64 entries. -/
def lincheck (r : Fin n → E) (c z : Nat → E) : (E × (Nat → E)) × ((Fin n → E × E) × (Fin 64 → E)) :=
  let z' := fold n r z
  ((dot (fun s => z' s.val) (fold n r c), z'), (messages n r c z, fun s => z' s.val))

/-- The claim after a round with message q at the coin r. In characteristic 2, q(0) = claim + q(1). -/
def update (claim : A) (q : A × A) (r : E) : A :=
  let e₀ := claim + q.1
  let e₁ := e₀ + q.1 + q.2
  q.2 * (r * r) + e₁ * r + e₀

/-- The verifier: the claim through the rounds, then the check that the circuit table, folded at the same coins,
gives it with the sent entries. `equal` refuses or records. -/
def check {M : Type → Type} [Monad M] (equal : A → A → M Unit)
    (r : Fin n → E) (c : Nat → E) (claim : A) (response : (Fin n → A × A) × (Fin 64 → A)) : M A := do
  let final := Fin.foldl n (fun claim i => update claim (response.1 i) (r i)) claim
  equal (dot response.2 (fold n r c)) final
  pure final

end Constructions.FlockTyped
